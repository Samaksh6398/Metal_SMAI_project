"""Closed-loop flight of the capacity-sweep models (MetaL/model_training/benchmark/capacity_sweep.py) in the OOD lab.

    python demo/eval_capacity_flight.py --seeds 100 101 102 --tag dev          choose on these (dev seeds)
    python demo/eval_capacity_flight.py --seeds 0 1 2 3 4 5 6 7 8 9 --tag reported --runs <main-group runs>

Each model replaces the deployed Meta-L in the lab (both Meta-L drones: Meta-L, and Meta-L + pi-hat attitude); the
other drones fly as always (nominal is the reference). Same protocol as eval_safety_clip.py: the six conditions, 15 s,
RMSE of position from t = 2 s, respawn off (a crash is a crash), safety clip off, and every flight starts like a fresh
Lab (sensor-noise generator rebuilt), so the flights of different models on one seed are paired.
Also logged: the identified total mass error of the pi-hat drone (mean |m_est - m_true| from t = 2 s) and the
lab's milliseconds per physics tick (bigger models cost real time; the GUI's budget is 10 ms).
Writes results/capacity_sweep/flight_<tag>.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                                  # the repo root
sys.path.insert(0, HERE)
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)
from eval_safety_clip import CONDITIONS  # noqa: E402  (the same six conditions)


def one(args):
    name, model_path, seed, seconds, results, metal_root = args
    for p in (HERE, os.path.abspath(metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    torch.set_num_threads(1)
    from MetaL.config import RobotConfig
    from MetaL.measurement import SensorModel
    from MetaL.model_rbc import load_any
    import lab as L
    from eval_pi_attitude import run
    if not hasattr(L, "_load_models_orig"):          # a pool worker runs many tasks: always wrap the ORIGINAL loader,
        L._load_models_orig = L.load_models          # never the previous task's wrapper (that made "deployed" fly the
    orig = L._load_models_orig                       # worker's previous sweep model; fixed 1 Dec 2026)

    def load(results_dir, cfg):
        m = orig(results_dir, cfg)
        if model_path:
            m["metal"] = load_any(model_path, cfg); m["metal"].eval()
        return m
    L.load_models = load
    lab = L.Lab(RobotConfig(), results, seed=seed); lab.set_mode("flight"); lab.flight.respawn = False
    lab.set_clip(False, marker=False)
    M = L.FLIGHT_METHODS; rows = []
    for cond, c in CONDITIONS.items():
        lab.set(unlimited=True, **c)
        lab.flight.sensor1 = SensorModel(lab.cfg, 1, np.random.default_rng(seed))
        t0 = time.perf_counter()
        r, cr, _ = run(lab, seconds, seed=seed)
        ms = 1000 * (time.perf_counter() - t0) / max(lab.flight.k, 1)
        lg = lab.flight.log; t = np.array(lg["t"]); sel = t >= 2.0
        me = np.abs(np.array(lg["mass_est_pi"], float) - np.array(lg["mass_true"], float))[sel]
        rows.append(dict(model=name, seed=seed, condition=cond, ms_per_tick=round(ms, 2),
                         mass_err_pi_kg=float(np.nanmean(me)) if len(me) and not cr[M.index("metal_pi")] else None,
                         **{f"rmse_{m}": (None if cr[i] else float(r[i])) for i, m in enumerate(M)
                            if m in ("nominal", "metal_v2", "metal_pi")}))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--results", default=os.path.join(os.path.dirname(HERE), "results", "oracle_demo"))
    ap.add_argument("--sweep", default=os.path.join(ROOT, "models", "capacity_sweep"))
    ap.add_argument("--runs", nargs="*", help="run names (default: every finished run)")
    ap.add_argument("--deployed", action="store_true", help="also fly the deployed model (results/oracle_demo)")
    ap.add_argument("--seeds", type=int, nargs="+", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "capacity_sweep"))
    a = ap.parse_args()
    runs = sorted(os.path.basename(d) for d in glob.glob(os.path.join(a.sweep, "*")) if os.path.exists(os.path.join(d, "model.pt")))
    if a.runs:
        runs = [r for r in runs if r in a.runs]
    models = [(r, os.path.join(a.sweep, r, "model.pt")) for r in runs] + ([("deployed", None)] if a.deployed else [])
    tasks = [(n, p, s, a.seconds, a.results, a.metal_root) for n, p in models for s in a.seeds]
    os.makedirs(a.out, exist_ok=True); path = os.path.join(a.out, f"flight_{a.tag}.json")
    rows = json.load(open(path))["rows"] if os.path.exists(path) else []
    done = {(r["model"], r["seed"]) for r in rows}
    tasks = [t for t in tasks if (t[0], t[2]) not in done]
    print(f"{len(tasks)} (model, seed) flights x {len(CONDITIONS)} conditions, {a.jobs} at a time", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        for part in ex.map(one, tasks):
            rows += part
            json.dump(dict(conditions=CONDITIONS, seconds=a.seconds, seeds=a.seeds,
                           note="RMSE in cm from t = 2 s (None = crashed); safety clip off; respawn off", rows=rows),
                      open(path, "w"), indent=1)
            print(f"[{time.time() - t0:6.0f} s] {part[0]['model']} seed {part[0]['seed']}: " + " | ".join(
                f"{r['condition'][:10]} {r['rmse_metal_v2'] or float('nan'):.1f}/{r['rmse_metal_pi'] or float('nan'):.1f}"
                for r in part), flush=True)
    print("wrote", path)


if __name__ == "__main__":
    main()
