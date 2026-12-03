"""Episode logging (HDF5) and the dataset builder (logged episodes -> training/evaluation npz).

The builder applies the sensor model and the measurement filters to the logged TRUE trajectories, exactly as the
frozen experiments did (experiments/meta_v05/gen_data_v05.build), so the training data from any simulator have
the same format and the same sensing pipeline. Required log fields (B episodes x N steps):
  X   (B,N,17) true state at t_k          U   (B,N,6) command at the first sub-step
  TG  (B,N,8)  wrench of U at t_k         TGI (B,N,8) wrench averaged over (t_k, t_k+1]
  NUD (B,N,8)  true [v_dot, w_dot, a_ddot] at t_k        refs: p, v, a, q, dq, ddq (B,N,ch)
  M55 (B,N,5,5) true row inertia (optional)              task/<name>: per-episode task parameters
"""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np

from ..config import RobotConfig
from ..filters import design, fir, kalman_acc, kf_gain
from ..rb import RigidBody
from .sim.scenario import task_pi

SEL = [0, 1, 2, 6, 7]
REF_NAMES = ["p", "v", "a", "q", "dq", "ddq"]


def quat_to_R_np(q):
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)


# ============================================================================ HDF5 log
def save_episodes(path: str, sim: Dict, tasks: Dict, meta: Dict) -> None:
    import h5py
    with h5py.File(path, "w") as f:
        for k in ("X", "U", "TG", "TGI", "NUD"):
            f.create_dataset(k, data=sim[k], compression="gzip")
        if sim.get("M55") is not None:
            f.create_dataset("M55", data=sim["M55"], compression="gzip")
        for n, r in zip(REF_NAMES, sim["refs"]):
            f.create_dataset(f"refs/{n}", data=r, compression="gzip")
        for k, v in tasks.items():
            f.create_dataset(f"task/{k}", data=np.asarray(v))
        for k, v in meta.items():
            f.attrs[k] = v


def load_episodes(path: str):
    import h5py
    with h5py.File(path, "r") as f:
        sim = {k: f[k][()] for k in ("X", "U", "TG", "TGI", "NUD")}
        sim["M55"] = f["M55"][()] if "M55" in f else None
        sim["refs"] = [f[f"refs/{n}"][()] for n in REF_NAMES]
        tasks = {k: f[f"task/{k}"][()] for k in f["task"]}
        meta = dict(f.attrs)
    return sim, tasks, meta


# ============================================================================ builder
def build(sim: Dict, tasks: Dict, Mb: np.ndarray, seed: int, cfg: RobotConfig) -> Dict:
    sn, dt = cfg.sensor, cfg.dt
    rng = np.random.default_rng(seed + 2000)
    X, TGI, TG, NUD = sim["X"], sim["TGI"], sim["TG"], sim["NUD"]
    Xm = X.copy()
    Xm[..., 0:3] += rng.normal(0, sn["mocap_pos_m"], Xm[..., 0:3].shape)
    Xm[..., 3:6] += rng.normal(0, sn["mocap_vel_m_s"], Xm[..., 3:6].shape)
    Xm[..., 10:13] += rng.normal(0, sn["gyro_rad_s"], Xm[..., 10:13].shape)
    Xm[..., 13:15] += rng.normal(0, sn["servo_pos_rad"], Xm[..., 13:15].shape)
    Xm[..., 15:17] += rng.normal(0, sn["servo_vel_rad_s"], Xm[..., 15:17].shape)
    gL, gJ, gtot, (A, C, K) = design(cfg)
    Ag, Cg, Kg = kf_gain(sn["gyro_rad_s"], sn["kf_jerk"], dt)
    nu = np.concatenate([X[..., 3:6], X[..., 10:13], X[..., 15:17]], -1)
    acc_int = np.concatenate([(nu[:, 1:] - nu[:, :-1]) / dt, np.zeros_like(nu[:, :1])], 1); acc_int[:, -1] = acc_int[:, -2]
    aE = fir(acc_int[..., 0:3] + rng.normal(0, sn["accel_m_s2"], acc_int[..., 0:3].shape), gL)
    p_dd = fir(aE, gJ)
    a_dd = fir(kalman_acc(Xm[..., 15:17], A, C, K), gL)
    w_d = fir(kalman_acc(Xm[..., 10:13], Ag, Cg, Kg), gL)
    L = int(sn["wdot_lag_steps"])
    w_d_lag = np.concatenate([np.repeat(w_d[:, :1], L, 1), w_d[:, :-L]], 1)
    acc_true = NUD[..., SEL]
    H_true = TG[..., SEL] - acc_true @ Mb.T
    acc_meas = np.concatenate([p_dd, a_dd], -1)
    H_meas = fir(TGI[..., SEL], gtot) - acc_meas @ Mb.T
    p, v, a, q, dq, ddq = sim["refs"]
    f32 = lambda z: np.asarray(z, dtype=np.float32)
    R = quat_to_R_np(Xm[..., 6:10])
    M55 = sim["M55"] if sim.get("M55") is not None else np.full(X.shape[:2] + (5, 5), np.nan)
    out = dict(R=R, v=Xm[..., 3:6], w=Xm[..., 10:13], a=Xm[..., 13:15], ad=Xm[..., 15:17],
               R_true=quat_to_R_np(X[..., 6:10]), v_true=X[..., 3:6], w_true=X[..., 10:13], a_true=X[..., 13:15],
               ad_true=X[..., 15:17],
               acc_true=acc_true, wdot_true=NUD[..., 3:6], acc_meas=acc_meas, wdot_meas=w_d, wdot_lag=w_d_lag,
               H_true=H_true, H_meas=H_meas, accd_F=fir(np.concatenate([a, ddq], -1), gtot), ad_des=dq, v_des=v,
               M55=M55, uprev=np.concatenate([sim["U"][:, :1], sim["U"][:, :-1]], 1))
    out = {k: f32(x) for k, x in out.items()}
    out["pi_true"] = task_pi(tasks, RigidBody(cfg)).astype(np.float32)
    for k_, v_ in tasks.items():
        out["task_" + k_] = np.asarray(v_)
    out["Mbar"] = Mb; out["gtot"] = gtot; out["dt"] = dt
    return out


def build_split(h5_paths: List[str], out_npz: str, cfg: RobotConfig, Mb: np.ndarray, seed: int) -> str:
    """Concatenate logged batches (same N) into one split npz."""
    sims, tasks_all = [], []
    for p in h5_paths:
        s, t, _ = load_episodes(p); sims.append(s); tasks_all.append(t)
    if len(sims) == 1:
        sim, tasks = sims[0], tasks_all[0]
    else:
        sim = {k: np.concatenate([s[k] for s in sims], 0) for k in ("X", "U", "TG", "TGI", "NUD")}
        sim["M55"] = None if any(s["M55"] is None for s in sims) else np.concatenate([s["M55"] for s in sims], 0)
        sim["refs"] = [np.concatenate([s["refs"][i] for s in sims], 0) for i in range(6)]
        tasks = {k: np.concatenate([t[k] for t in tasks_all], 0) for k in tasks_all[0]}
    os.makedirs(os.path.dirname(os.path.abspath(out_npz)), exist_ok=True)
    np.savez(out_npz, **build(sim, tasks, Mb, seed, cfg))
    return out_npz
