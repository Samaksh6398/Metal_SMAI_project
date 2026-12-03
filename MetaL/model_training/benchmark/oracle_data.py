"""AM_oracle data for the benchmark (an ADDITION: nothing in MetaL/ is changed).

The analytical oracle (AM_oracle/src, experiments/meta_phase1/task_oracle.py) flown with pick-and-drop episodes in the
style of collect_pickdrop_v2.py, built with MetaL's own builder (sensor model + the deployed filters), and written in
the drone_30k_pickdrop shard format:

    <out>/train/train_NN.npz (+ train_NN_payload.npz), <out>/val/val_NN.npz, <out>/test_id/test_id_NN.npz,
    <out>/keep_episodes_tilt60_err2m.json

so train/train_model_v2.py, validation/, test/ and benchmark/run_benchmark.py read it unchanged.

    python MetaL/model_training/benchmark/oracle_data.py --oracle-root AM_oracle --config robots/oracle.json \
        --out datasets/oracle_pickdrop --train 3x200 --val 1x100 --test 1x150 --duration 30

Differences from collect_pickdrop_v2.py (the 30k / Aerial Gym collector), and why:
  * simulator: the oracle (RK4, 4 substeps of 2.5 ms, rotor lag per task), not Aerial Gym;
  * references: the oracle's multisine family (scenario.multisine_refs); the trajectory library is tuned to the Tarot
    arm range and the Aerial Gym Lee controller;
  * pick schedule scaled to 30 s episodes (pick 3-12 s in, carry 6-14 s, gap 3-6 s), picked mass 0-0.8 kg as in v2;
  * wind as in v2: steady +-3 N (x, y), +-1 N (z), OU gusts 0.3 N, 0.5 s. Other per-drone ranges: scenario.ID_RANGES.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from typing import Dict, Optional

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "..", ".."))            # model_training/ (MetaL importable)

from MetaL.config import RobotConfig  # noqa: E402
from MetaL.dataset_collection.builder import build  # noqa: E402
from MetaL.dataset_collection.controllers import LeeCollector  # noqa: E402
from MetaL.dataset_collection.make_keep_list import keep_episodes  # noqa: E402
from MetaL.dataset_collection.sim import scenario as S  # noqa: E402
from MetaL.dataset_collection.sim.adapter import SimAdapter  # noqa: E402
from MetaL.rb import RigidBody  # noqa: E402

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]
RANGES = dataclasses.replace(S.ID_RANGES, payload=(0.0, 0.0), wind_xy=3.0, wind_z=1.0)
OU_SIGMA, OU_TC = 0.30, 0.5
PICK_MASS = (0.0, 0.8)
PICK_AT, CARRY, GAP = (3.0, 12.0), (6.0, 14.0), (3.0, 6.0)
SPLIT_SEEDS = {"train": 9000, "val": 9100, "test_id": 9200}          # + shard index
NOISE_SEEDS = {"train": 3000, "val": 3100, "test_id": 3200}


def _oracle_tasks(tp: Dict) -> Dict:
    """The oracle takes one isotropic drag value per task; the package samples per-axis (n, 3) with equal axes for the
    oracle config. Pass the x-axis value (identical to y and z here)."""
    out = dict(tp)
    for k in ("linear_drag", "quadratic_drag"):
        v = np.asarray(tp[k])
        out[k] = v[:, 0] if v.ndim == 2 else v
    return out


class OracleAdapter(SimAdapter):
    """metal_deploy/metal/sim/oracle_adapter.py ported to the MetaL package layout (same operations)."""

    def __init__(self, cfg: RobotConfig, B: int, oracle_root: str):
        for p in (os.path.join(oracle_root, "src"), os.path.join(oracle_root, "experiments", "meta_phase1")):
            if p not in sys.path:
                sys.path.insert(0, p)
        from task_oracle import TaskBatchOracle, tau_gen_from_u
        self.TBO, self.tau_gen = TaskBatchOracle, tau_gen_from_u
        self.cfg, self.B = cfg, B
        self.kp = torch.tensor(cfg.servo_kp, dtype=D64); self.kd = torch.tensor(cfg.servo_kd, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)
        self.nom = self.TBO(_oracle_tasks(S.nominal_tasks(B, cfg)))
        self.pm_est = torch.full((B,), cfg.att_payload_guess, dtype=D64)

    def reset(self, tasks: Dict, x0: torch.Tensor, thrust0: Optional[float] = None) -> None:
        self.o = self.TBO(_oracle_tasks(tasks))
        self.pay = self.o.payload.clone()
        self.x = x0.clone()
        self.u_act = torch.zeros(self.B, 6, dtype=D64)
        self.u_act[:, 0] = self.cfg.m_urdf * self.cfg.gravity if thrust0 is None else thrust0
        h = self.cfg.dt / self.cfg.substeps
        self.alpha_s = torch.ones(self.B, 6, dtype=D64)
        self.alpha_s[:, :4] = (1.0 - torch.exp(-h / self.o.motor_tau)).expand(self.B, 4)

    def state(self) -> torch.Tensor:
        return self.x

    def set_payload(self, payload: torch.Tensor) -> None:
        self.pay = torch.as_tensor(payload, dtype=D64)

    def step(self, u_cmd, q_d, dq_d, ext_force):
        x = self.x; sub = self.cfg.substeps; h = self.cfg.dt / sub
        u_avg = torch.zeros(self.B, 6, dtype=D64); x_k = x.clone(); out = {}
        for s_ in range(sub):
            u_s = u_cmd.clone()
            u_s[:, 4:6] = torch.max(torch.min(u_cmd[:, 4:6] + self.kp * (q_d - x[:, 13:15]) + self.kd * (dq_d - x[:, 15:17]),
                                              self.u_max[4:]), self.u_min[4:])
            self.u_act = self.u_act + self.alpha_s * (u_s - self.u_act)
            u_avg += u_s / sub
            u_act, pay = self.u_act, self.pay
            f = lambda xs: self.o.compute_derivatives(xs, u_act, pay, ext_force, None)
            k1 = f(x)
            if s_ == 0:
                out["u_first"] = u_s.clone(); out["tg8"] = self.tau_gen(x, u_s)
                out["nud"] = torch.cat([k1[:, 3:6], k1[:, 10:13], k1[:, 15:17]], -1)
            k2 = f(x + 0.5 * h * k1); k3 = f(x + 0.5 * h * k2); k4 = f(x + h * k3)
            x = x + h / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
            x[:, 6:10] = x[:, 6:10] / x[:, 6:10].norm(dim=-1, keepdim=True)
        tgi8 = self.tau_gen(x_k, u_avg)
        out["tgi8"] = tgi8; out["tau5"] = tgi8[:, SEL]
        self.x = x
        return out

    def attitude_id(self):
        def f(x_att, alpha):
            Mn, hn = self.nom.compute_terms(x_att, self.pm_est)
            return (Mn[:, 3:6, 3:6] @ alpha.unsqueeze(-1)).squeeze(-1) + hn[:, 3:6]
        return f

    def arm_id(self):
        def f(x, ddq):
            Mn, hn = self.nom.compute_terms(x, self.pm_est)
            return (Mn[:, 6:8, 6:8] @ ddq.unsqueeze(-1)).squeeze(-1) + hn[:, 6:8]
        return f


def pick_schedule(n, duration, rng):
    """collect_pickdrop_v2.pick_schedule with the 30 s timing above: (n, 2) pick times, drop times, masses."""
    pt = np.full((n, 2), np.inf); dt_ = np.full((n, 2), np.inf); m = np.zeros((n, 2))
    for e in range(n):
        t = rng.uniform(*PICK_AT)
        for c in range(2 if rng.random() < 0.4 else 1):
            d = t + rng.uniform(*CARRY)
            if d > duration - 3.0:
                if c == 0:
                    d = duration - 3.0
                else:
                    break
            pt[e, c], dt_[e, c], m[e, c] = t, d, rng.uniform(*PICK_MASS)
            t = d + rng.uniform(*GAP)
            if t > duration - 6.0:
                break
    return pt, dt_, m


def payload_at(tk, pt, dt_, m):
    return torch.as_tensor((((pt <= tk) & (tk < dt_)) * m).sum(1), dtype=D64)


@torch.no_grad()
def collect(adapter: OracleAdapter, cfg: RobotConfig, tasks: Dict, seed: int, duration: float, sched):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    B = len(tasks["payload"])
    tm = S.TrajectoryManager("multisine", B, duration, cfg.dt, g)
    adapter.reset(tasks, tm.initial_state(), thrust0=cfg.m_urdf * cfg.gravity)
    wind = S.WindModel(tasks["wind"], cfg.dt, g, ou_sigma=OU_SIGMA, ou_tc=OU_TC)
    ctrl = LeeCollector(cfg, B, adapter.attitude_id(), adapter.arm_id())
    N = tm.N
    X = torch.empty(B, N, 17, dtype=D64); U = torch.empty(B, N, 6, dtype=D64)
    TG = torch.empty(B, N, 8, dtype=D64); TGI = torch.empty(B, N, 8, dtype=D64); NUD = torch.empty(B, N, 8, dtype=D64)
    PAY = torch.empty(B, N, dtype=torch.float32)
    for k in range(N):
        pay = payload_at(k * cfg.dt, *sched)
        adapter.set_payload(pay); PAY[:, k] = pay.float()
        ref = tm.ref(k)
        x = adapter.state(); X[:, k] = x
        u = ctrl(x, ref)
        out = adapter.step(u, ref[3], ref[4], wind.step())
        U[:, k] = out["u_first"]; TG[:, k] = out["tg8"]; TGI[:, k] = out["tgi8"]; NUD[:, k] = out["nud"]
        if not torch.isfinite(adapter.state()).all():
            bad = ~torch.isfinite(adapter.state()).all(-1)
            raise FloatingPointError(f"divergence at step {k} in {int(bad.sum())} episodes")
    track = (X[:, :, 0:3] - tm.refs[0].permute(0, 2, 1)).norm(dim=-1)
    sim = dict(X=X.numpy(), U=U.numpy(), TG=TG.numpy(), TGI=TGI.numpy(), NUD=NUD.numpy(), M55=None,
               refs=[r.permute(0, 2, 1).numpy() for r in tm.refs])
    return sim, PAY.numpy(), track.numpy()


def make_shard(split: str, idx: int, n: int, cfg: RobotConfig, out: str, oracle_root: str, duration: float) -> str:
    seed = SPLIT_SEEDS[split] + idx
    rng = np.random.default_rng(seed)
    tasks = S.sample_tasks(n, RANGES, rng, cfg)
    sched = pick_schedule(n, duration, rng)
    tasks["pick_t"], tasks["drop_t"], tasks["pick_mass"] = sched
    t0 = time.time()
    sim, pay, track = collect(OracleAdapter(cfg, n, oracle_root), cfg, tasks, seed, duration, sched)
    t_sim = time.time() - t0
    Mb = RigidBody(cfg).mbar()
    d = build(sim, tasks, Mb, NOISE_SEEDS[split] + idx, cfg)
    os.makedirs(os.path.join(out, split), exist_ok=True)
    path = os.path.join(out, split, f"{split}_{idx:02d}.npz")
    np.savez(path, **d)
    np.savez_compressed(path.replace(".npz", "_payload.npz"), payload_t=pay, track_err=track.astype(np.float32),
                        pick_t=sched[0], drop_t=sched[1], pick_mass=sched[2])
    cyc = np.isfinite(sched[0]).sum(1)
    print(f"{split}_{idx:02d}: {n} episodes x {duration:g} s, seed {seed}, picks/episode {cyc.min()}-{cyc.max()} "
          f"(mean {cyc.mean():.2f}), tracking error median {np.median(track):.3f} m max {track.max():.2f} m, "
          f"sim {t_sim:.0f}s total {time.time() - t0:.0f}s -> {path}", flush=True)
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--oracle-root", required=True, help="the AM_oracle folder (src/, experiments/meta_phase1/)")
    ap.add_argument("--config", default=None, help="robot config json (default: RobotConfig() = the oracle)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", default="3x200"); ap.add_argument("--val", default="1x100"); ap.add_argument("--test", default="1x150")
    ap.add_argument("--duration", type=float, default=30.0)
    a = ap.parse_args()
    cfg = RobotConfig.from_json(a.config) if a.config else RobotConfig()
    torch.set_num_threads(int(os.environ.get("NTHREADS", "2")))
    keep = {}
    for split, spec in (("train", a.train), ("val", a.val), ("test_id", a.test)):
        ns, n = (int(v) for v in spec.split("x"))
        keep[split] = {}
        for i in range(ns):
            p = os.path.join(a.out, split, f"{split}_{i:02d}.npz")
            if not os.path.exists(p):
                make_shard(split, i, n, cfg, a.out, os.path.abspath(a.oracle_root), a.duration)
            keep[split][os.path.basename(p)] = keep_episodes(p)
        k = sum(len(v) for v in keep[split].values())
        print(f"{split}: {ns} shards, {k} / {ns * n} episodes kept (tilt < 60 deg, drift < 2 m)", flush=True)
    json.dump(keep, open(os.path.join(a.out, "keep_episodes_tilt60_err2m.json"), "w"))
    json.dump(dict(simulator="AM_oracle analytical oracle", ranges=dataclasses.asdict(RANGES), ou_sigma=OU_SIGMA,
                   pick_mass=PICK_MASS, pick_at=PICK_AT, carry=CARRY, gap=GAP, duration=a.duration,
                   seeds=SPLIT_SEEDS, noise_seeds=NOISE_SEEDS, traj="multisine", controller="LeeCollector"),
              open(os.path.join(a.out, "collection_info.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
