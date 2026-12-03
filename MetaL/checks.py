"""Convention check for a new simulator adapter: run first, before collecting any data.

On a nominal robot (URDF parameters, no payload, no wind, known drag and friction), the clean label must equal the
model with the true parameters:   H_true = tau_applied - Mbar chi_ddot  ==  Y_rb pi_URDF + Y_d k_true - Mbar chi_ddot.
Any frame, sign, unit or ordering mistake in the adapter shows up as a large residual on some rows. The check also
re-scores the same log under common mistakes (joint sign, world-frame gyro, xyzw quaternion) and reports which
reading fits best, which usually names the bug.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch

from .config import RobotConfig
from .dataset_collection.controllers import LeeCollector, _arm_id_rb
from .measurement import quat_to_rotmat
from .model import Yd
from .rb import RigidBody
from .dataset_collection.sim.adapter import SimAdapter
from .dataset_collection.sim.scenario import TrajectoryManager, WindModel, nominal_tasks, task_k

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]


@torch.no_grad()
def convention_check(adapter: SimAdapter, cfg: RobotConfig, B: int = 4, duration: float = 8.0, seed: int = 0,
                     tol: float = 0.03) -> Dict:
    tasks = nominal_tasks(B, cfg, payload=0.0)
    tasks["motor_tau"] = np.full(B, 0.02)
    g = torch.Generator().manual_seed(seed)
    tm = TrajectoryManager("multisine", B, duration, cfg.dt, g, cfg.arm_speed_max)
    adapter.reset(tasks, tm.initial_state(), thrust0=cfg.m_urdf * cfg.gravity)
    wind = WindModel(np.zeros((B, 3)), cfg.dt, g, ou_sigma=0.0)
    arm_id = adapter.arm_id() if hasattr(adapter, "arm_id") else _arm_id_rb(cfg)
    ctrl = LeeCollector(cfg, B, adapter.attitude_id(), arm_id)
    X, TG, NUD = [], [], []
    for k in range(tm.N):
        ref = tm.ref(k); x = adapter.state()
        u = ctrl(x, ref)
        out = adapter.step(u, ref[3], ref[4], wind.step())
        X.append(x.clone()); TG.append(out.get("tg8_applied", out["tg8"])); NUD.append(out["nud"])
    X = torch.stack(X, 1)[:, 50:]; TG = torch.stack(TG, 1)[:, 50:]; NUD = torch.stack(NUD, 1)[:, 50:]
    rbm = RigidBody(cfg)
    Mbar = torch.as_tensor(rbm.mbar(), dtype=D64)
    pi0 = torch.as_tensor(rbm.pi_nominal(), dtype=D64)
    k = task_k(tasks)

    def residual(X, TG, NUD):
        R = quat_to_rotmat(X[..., 6:10])
        acc = NUD[..., SEL]
        Y = rbm.regressor(R, X[..., 10:13], NUD[..., 3:6], X[..., 13:15], X[..., 15:17], acc[..., :3], acc[..., 3:])
        H_model = Y @ pi0 + (Yd(R, X[..., 3:6], X[..., 15:17], cfg.eps_fric) @ k[:, None, :, None]).squeeze(-1) - acc @ Mbar.T
        H_true = TG[..., SEL] - acc @ Mbar.T
        e = (H_true - H_model).reshape(-1, 5); s = H_true.reshape(-1, 5).std(0) + 1e-9
        return (e.pow(2).mean(0).sqrt() / s).numpy()

    readings = {"as logged": (X, TG, NUD)}
    Xf = X.clone(); Xf[..., 13:17] = -Xf[..., 13:17]; TGf = TG.clone(); TGf[..., 6:8] = -TGf[..., 6:8]; Nf = NUD.clone(); Nf[..., 6:8] = -Nf[..., 6:8]
    readings["joint signs flipped"] = (Xf, TGf, Nf)
    Xw = X.clone(); Rw = quat_to_rotmat(X[..., 6:10]); Xw[..., 10:13] = (Rw.transpose(-1, -2) @ X[..., 10:13].unsqueeze(-1)).squeeze(-1)
    readings["gyro was world-frame"] = (Xw, TG, NUD)
    Xq = X.clone(); Xq[..., 6:10] = torch.cat([X[..., 9:10], X[..., 6:9]], -1)
    readings["quaternion was xyzw"] = (Xq, TG, NUD)
    scores = {name: residual(*v) for name, v in readings.items()}
    best = min(scores, key=lambda n: float(scores[n].max()))
    kin = kinematic_consistency(X, NUD, cfg.dt)
    ok = bool(scores["as logged"].max() < tol) and all(v < 0.05 for v in kin.values())
    return dict(ok=ok, tol=tol, rows=["x", "y", "z", "a1", "a2"],
                residual_rel={n: s.round(4).tolist() for n, s in scores.items()}, best_reading=best,
                kinematics_rel=kin)


def kinematic_consistency(X, NUD, dt):
    """Each logged rate against the finite difference of the quantity it is the rate of (relative RMS error, the
    mid-point rate against the step difference; about 1e-4 to 2e-2 on a correct adapter).
    Catches frame mistakes the dynamics check is weak on, e.g. a world-frame gyro on gentle flights."""
    c = lambda a, b: float(((a - b).pow(2).mean() / (b.pow(2).mean() + 1e-12)).sqrt())
    mid = lambda Z: 0.5 * (Z[:, 1:] + Z[:, :-1])
    q = X[..., 6:10]; q = q / q.norm(dim=-1, keepdim=True)
    dq = (q[:, 1:] - q[:, :-1]) / dt; qm = mid(q)
    w, x_, y_, z_ = qm.unbind(-1)                                   # body rate from q_dot = 0.5 q (x) [0, w_b]
    Q = torch.stack([torch.stack([-x_, w, z_, -y_], -1), torch.stack([-y_, -z_, w, x_], -1),
                     torch.stack([-z_, y_, -x_, w], -1)], -2)       # (.., 3, 4): w_b = 2 Q dq
    wb_fd = 2 * (Q @ dq.unsqueeze(-1)).squeeze(-1)
    return {"v vs dp/dt": c(mid(X[..., 3:6]), (X[:, 1:, 0:3] - X[:, :-1, 0:3]) / dt),
            "w (body) vs quaternion": c(mid(X[..., 10:13]), wb_fd),
            "adot vs da/dt": c(mid(X[..., 15:17]), (X[:, 1:, 13:15] - X[:, :-1, 13:15]) / dt)}
    # (logged accelerations are instantaneous at t_k; the stiff servo loop makes them differ from the step
    #  average, so they are checked through the dynamics residual above, not by finite differences)
