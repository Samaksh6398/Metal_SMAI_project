"""Variation 2 collector: long episodes from the trajectory library, every episode with pick(s) and drop(s) mid-flight,
the arm always moving, wider wind. A new script: metal/ and MetaL/dataset_collection/collect_pickdrop_v1.py are not changed.

    python MetaL/dataset_collection/collect_pickdrop_v2.py --config robots/tarot/tarot_arm_hardware_2815g.json --split train --seed 8000 --n 1000 \
        --duration 60 --out datasets/.../logs/train_00.h5

Per episode: starts EMPTY, then 1 or 2 pick -> carry -> drop cycles. Picked mass uniform 0.0 .. 0.8 kg (one draw per
cycle), pick 4-20 s in, carried 8-25 s, a 4-10 s gap before a second pick if it fits. The payload is added / removed at
the gripper with the adapter's keep-state write (no teleport). The schedule is saved with the episode as task fields
pick_t, drop_t, pick_mass (n, 2; unused cycle = inf / 0); task 'payload' is the EMPTY start (0), so pi_true in the built
split is the empty drone. The labels are the simulator's measured forces, so they stay exact through the mass changes.

Wind: steady +-3 N in x / y, +-1 N in z, OU gusts 0.3 N (0.5 s). Other per-drone parameters: the package's ID ranges.
"""
import argparse
import dataclasses
import time

import numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))   # model_training/: _common
import _common  # noqa: F401  (Isaac Gym before torch)
import torch
from _common import load_cfg
from MetaL.dataset_collection.builder import save_episodes
from MetaL.dataset_collection.controllers import AerialGymLeeCollector, LeeCollector, _arm_id_rb
from MetaL.rb import RigidBody
from MetaL.dataset_collection.sim import get_adapter
from MetaL.dataset_collection.sim import scenario as S
from MetaL.dataset_collection.trajectory_library import library_refs

D64 = torch.float64
S.TRAJECTORIES["library"] = library_refs

RANGES = dataclasses.replace(S.ID_RANGES, payload=(0.0, 0.0), wind_xy=3.0, wind_z=1.0)
OU_SIGMA, OU_TC = 0.30, 0.5
PICK_MASS = (0.0, 0.8)
PICK_AT, CARRY, GAP = (4.0, 20.0), (8.0, 25.0), (4.0, 10.0)
CONTROLLER = "aerialgym_lee"                    # set by --controller


def pick_schedule(n, duration, rng):
    """(n, 2) pick times, drop times, masses; a cycle that does not fit is (inf, inf, 0)."""
    pt = np.full((n, 2), np.inf); dt_ = np.full((n, 2), np.inf); m = np.zeros((n, 2))
    for e in range(n):
        t = rng.uniform(*PICK_AT)
        for c in range(2 if rng.random() < 0.4 else 1):
            d = t + rng.uniform(*CARRY)
            if d > duration - 3.0:
                if c == 0:                      # the first cycle always happens: shorten the carry
                    d = duration - 3.0
                else:
                    break
            pt[e, c], dt_[e, c], m[e, c] = t, d, rng.uniform(*PICK_MASS)
            t = d + rng.uniform(*GAP)
            if t > duration - 8.0:
                break
    return pt, dt_, m


def payload_at(tk, pt, dt_, m):
    return torch.as_tensor((((pt <= tk) & (tk < dt_)) * m).sum(1), dtype=D64)


@torch.no_grad()
def collect_v2(adapter, cfg, tasks, seed, duration, sched):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    B = len(tasks["payload"])
    tm = S.TrajectoryManager("library", B, duration, cfg.dt, g, arm_speed_max=None)   # the library sets its own limits
    adapter.reset(tasks, tm.initial_state(), thrust0=cfg.m_urdf * cfg.gravity)
    wind = S.WindModel(tasks["wind"], cfg.dt, g, ou_sigma=OU_SIGMA, ou_tc=OU_TC)
    arm_id = adapter.arm_id() if hasattr(adapter, "arm_id") else _arm_id_rb(cfg)
    if CONTROLLER == "aerialgym_lee":           # Aerial Gym's Lee controller + trajectory feed-forward (MetaL/dataset_collection/controllers.py)
        ctrl = AerialGymLeeCollector(cfg, B, adapter.ag_controller, arm_id)
    else:                                      # the original collector (every dataset before 2026-11-22)
        ctrl = LeeCollector(cfg, B, adapter.attitude_id(), arm_id)
    N = tm.N
    X = torch.empty(B, N, 17, dtype=D64); U = torch.empty(B, N, 6, dtype=D64)
    TG = torch.empty(B, N, 8, dtype=D64); TGI = torch.empty(B, N, 8, dtype=D64); NUD = torch.empty(B, N, 8, dtype=D64)
    PAY = torch.empty(B, N, dtype=torch.float32)
    for k in range(N):
        pay = payload_at(k * cfg.dt, *sched)
        adapter.set_payload(pay)                # writes only the drones whose payload changed this step
        PAY[:, k] = pay.float()
        ref = tm.ref(k)
        x = adapter.state()
        X[:, k] = x
        u = ctrl(x, ref)
        out = adapter.step(u, ref[3], ref[4], wind.step())
        U[:, k] = out["u_first"]; TG[:, k] = out["tg8"]; TGI[:, k] = out["tgi8"]; NUD[:, k] = out["nud"]
        if not torch.isfinite(adapter.state()).all():
            raise FloatingPointError(f"divergence at step {k}")
    M55 = adapter.mass_matrix_rows(X)
    track = (X[:, :, 0:3] - tm.refs[0].permute(0, 2, 1)).norm(dim=-1)
    return dict(X=X.numpy(), U=U.numpy(), TG=TG.numpy(), TGI=TGI.numpy(), NUD=NUD.numpy(),
                M55=None if M55 is None else M55.numpy(), refs=[r.permute(0, 2, 1).numpy() for r in tm.refs]), \
        PAY.numpy(), track.numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="aerialgym"); ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--n", type=int, required=True); ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--controller", default="aerialgym_lee", choices=("lee", "aerialgym_lee"),
                    help="aerialgym_lee (default since 2026-11-23): Aerial Gym's x500arm Lee controller + feed-forward, attitude x5; "
                         "lee: the original LeeCollector (every dataset collected before 2026-11-23)")
    a = ap.parse_args()
    global CONTROLLER
    CONTROLLER = a.controller
    if "tarot_arm_hardware" not in a.config:
        raise SystemExit("collect_v2 uses the TAROT arm range: --config robots/tarot/tarot_arm_hardware*.json")
    cfg = load_cfg(a.config)
    rng = np.random.default_rng(a.seed)
    tasks = S.sample_tasks(a.n, RANGES, rng, cfg)
    sched = pick_schedule(a.n, a.duration, rng)
    tasks["pick_t"], tasks["drop_t"], tasks["pick_mass"] = sched
    t0 = time.time()
    sim, pay, track = collect_v2(get_adapter(a.adapter, cfg, a.n), cfg, tasks, a.seed, a.duration, sched)
    save_episodes(a.out, sim, tasks, dict(split=a.split, seed=a.seed, controller=a.controller, traj="library_v2", ranges="v2",
                                         adapter=a.adapter, duration=a.duration, wind=[3.0, 3.0, 1.0], ou_sigma=OU_SIGMA,
                                         pick_mass=list(PICK_MASS)))
    np.savez_compressed(a.out.replace(".h5", "_payload.npz"), payload_t=pay, track_err=track.astype(np.float32),
                        pick_t=sched[0], drop_t=sched[1], pick_mass=sched[2])
    cyc = np.isfinite(sched[0]).sum(1)
    print(f"{a.split}: {a.n} episodes x {a.duration:g} s, {a.controller}, library_v2, seed {a.seed}, picks/episode "
          f"{cyc.min()}-{cyc.max()} (mean {cyc.mean():.2f}), picked 0-0.8 kg, tracking error median "
          f"{np.median(track):.3f} m p99 {np.percentile(track, 99):.3f} m max {track.max():.2f} m -> {a.out} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
