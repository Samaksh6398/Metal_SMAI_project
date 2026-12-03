"""Collect one split of episodes into an HDF5 log.
python MetaL/dataset_collection/collect_pickdrop_v1.py --adapter aerialgym --split train --out datasets/logs/train.h5 [--config ...]
Split presets reproduce the frozen oracle splits (same seeds); pass --n/--seed/--traj/--controller/--ranges to override."""
import argparse, dataclasses, os, time
import numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))   # model_training/: _common
import _common  # noqa: F401
from _common import load_cfg
from MetaL.dataset_collection.builder import save_episodes
from MetaL.dataset_collection.controllers import collect
from MetaL.rb import RigidBody
from MetaL.dataset_collection.sim import get_adapter
from MetaL.dataset_collection.sim.scenario import ID_RANGES, OOD_PAYLOAD, sample_tasks

PRESETS = {  # name: (episodes, ranges, trajectory, seed, controller)
    "train": (128, "id", "multisine", 21, "lee"), "val": (16, "id", "multisine", 22, "lee"),
    "test_id": (32, "id", "multisine", 101, "lee"), "ood_payload": (32, "ood_payload", "multisine", 102, "lee"),
    "ood_traj": (24, "id", "figure8", 103, "lee"), "ood_ctrl": (24, "id", "multisine", 104, "asmc_h4"),
}
ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default="aerialgym"); ap.add_argument("--config"); ap.add_argument("--split", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--n", type=int); ap.add_argument("--seed", type=int)
ap.add_argument("--traj"); ap.add_argument("--controller"); ap.add_argument("--ranges"); ap.add_argument("--duration", type=float, default=30.0)
ap.add_argument("--batch", type=int, default=32, help="episodes simulated together")
ap.add_argument("--payload-max", type=float, help="upper end of the in-distribution payload range, kg (default: "
                "TaskRanges, 0.30). The ood_payload split keeps its own range.")
a = ap.parse_args()
cfg = load_cfg(a.config)
n, rg, traj, seed, ctrl = PRESETS.get(a.split, (None, "id", "multisine", None, "lee"))
n, seed = a.n or n, a.seed if a.seed is not None else seed
traj, ctrl, rg = a.traj or traj, a.controller or ctrl, a.ranges or rg
id_ranges = dataclasses.replace(ID_RANGES, payload=(ID_RANGES.payload[0], a.payload_max)) if a.payload_max else ID_RANGES
ranges = {"id": id_ranges, "ood_payload": OOD_PAYLOAD}[rg]
tasks = sample_tasks(n, ranges, np.random.default_rng(seed), cfg)
t0 = time.time()
sim = collect(get_adapter(a.adapter, cfg, n), cfg, tasks, traj, seed, duration=a.duration, controller=ctrl, Mbar=RigidBody(cfg).mbar())
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
save_episodes(a.out, sim, tasks, dict(split=a.split, seed=seed, controller=ctrl, traj=traj, ranges=rg, adapter=a.adapter,
                                       payload_range=list(ranges.payload),
                                       robot=cfg.name, duration=a.duration))
print(f"{a.split}: {n} episodes, {ctrl}, {traj}, seed {seed}, payload {ranges.payload[0]:g}-{ranges.payload[1]:g} kg "
      f"-> {a.out} ({time.time() - t0:.0f}s)")
