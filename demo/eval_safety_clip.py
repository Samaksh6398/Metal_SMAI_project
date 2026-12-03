"""Closed-loop evidence for the GUI's safety clip (lab.ClipFF) on the flight baselines (Ridge, MLP, MLP + refit).

    python demo/eval_safety_clip.py --out results/safety_clip          (about 7 min on 10 cores)

Every flight drone, clip off and on, six conditions x seeds 0..9, 15 s each; same protocol as eval_pi_attitude.run
(seed s > 0 draws new multisine phases; RMSE of position from t = 2 s; respawn off: a crash is a crash).
The clip bound k = lab.CLIP_SIGMA was chosen on dev seeds 100-102 (k = 2, 3, 5, 10 tried), not on these seeds.
Checks recorded with the numbers: the Meta-L drones fly bit-identically with the clip on and off (the clip only wraps
the baselines' feed-forward). For that, every flight starts like a fresh Lab (the sensor-noise generator is rebuilt;
eval_pi_attitude's sweep does not do this, so its consecutive runs continue one noise stream; its pairs are still
paired, because both Meta-L drones fly in the same run).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
from metal_root import default_metal_root  # noqa: E402  (MetaL/ in the repo root)
_ID = dict(family="multisine", speed=1.0, base_mass=2.2, payload=0.3, link_scale=1.0, models_know=False)
CONDITIONS = {
    "Default fig-8": dict(_ID, family="fig8_vertical", payload=0.0),
    "In distribution": _ID,
    "Heavy payload 1.2 kg": dict(_ID, payload=1.2),
    "Heavy drone 3.0 kg": dict(_ID, base_mass=3.0),
    "Fast 2x": dict(_ID, speed=2.0),
    "Everything OOD": dict(family="steps", speed=1.3, base_mass=2.6, payload=1.0, link_scale=1.8, models_know=False),
}


def one_seed(args):
    seed, seconds, results, metal_root = args
    for p in (HERE, os.path.abspath(metal_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import torch
    torch.set_num_threads(1)
    from MetaL.config import RobotConfig
    from MetaL.measurement import SensorModel
    import lab as L
    from eval_pi_attitude import run
    lab = L.Lab(RobotConfig(), results, seed=seed); lab.set_mode("flight"); lab.flight.respawn = False
    M = L.FLIGHT_METHODS; rows = []
    for name, c in CONDITIONS.items():
        logs = {}
        for clip in (False, True):
            lab.set(unlimited=True, **c); lab.set_clip(clip, marker=False)
            # every flight starts like a fresh Lab: run() re-seeds eng.rng, but the sensor keeps its own generator
            lab.flight.sensor1 = SensorModel(lab.cfg, 1, np.random.default_rng(seed))
            r, cr, _ = run(lab, seconds, seed=seed)
            f = lab.flight
            frac = {m: (ff.hits / max(ff.ticks, 1)) for m, ff in zip(M, f.ffs) if isinstance(ff, L.ClipFF)}
            logs[clip] = np.nan_to_num(np.array(f.log["err"]), nan=-1.0)
            rows.append(dict(condition=name, seed=seed, clip=clip,
                             **{f"rmse_{m}": (None if cr[i] else float(r[i])) for i, m in enumerate(M)},
                             **{f"clip_frac_{m}": v for m, v in frac.items()}))
        same = all(np.array_equal(logs[False][:, M.index(m)], logs[True][:, M.index(m)])
                   for m in M if m not in L.CLIP_METHODS)
        rows[-1]["unclipped_identical"] = rows[-2]["unclipped_identical"] = bool(same)
    return rows


def summarise(rows, M, clip_methods):
    out = {}
    for name in CONDITIONS:
        R = [r for r in rows if r["condition"] == name]
        s = {}
        for clip in (False, True):
            Rc = [r for r in R if r["clip"] == clip]
            d = {}
            for m in M:
                v = [r[f"rmse_{m}"] for r in Rc]
                ok = np.array([x for x in v if x is not None])
                d[m] = dict(crashes=int(sum(x is None for x in v)), n=len(v),
                            rmse_median=float(np.median(ok)) if len(ok) else None)
                if clip and m in clip_methods:
                    d[m]["clip_active_frac_median"] = float(np.median([r[f"clip_frac_{m}"] for r in Rc]))
                    pairs = [(r[f"rmse_{m}"], r["rmse_nominal"]) for r in Rc if r[f"rmse_{m}"] is not None and r["rmse_nominal"] is not None]
                    d[m]["worse_than_nominal_in"] = int(sum(a > b for a, b in pairs))
                    d[m]["ratio_to_nominal_median"] = float(np.median([a / b for a, b in pairs])) if pairs else None
            s["clip_on" if clip else "clip_off"] = d
        out[name] = s
    tot = {k: sum(out[c][k][m]["crashes"] for c in out for m in clip_methods) for k in ("clip_off", "clip_on")}
    n = sum(out[c]["clip_off"][m]["n"] for c in out for m in clip_methods)
    return out, dict(baseline_flights=n, baseline_crashes_clip_off=tot["clip_off"], baseline_crashes_clip_on=tot["clip_on"],
                     unclipped_drones_identical=all(r["unclipped_identical"] for r in rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metal-root", default=default_metal_root())
    ap.add_argument("--results", default=os.path.join(os.path.dirname(HERE), "results", "oracle_demo"))
    ap.add_argument("--out", default=os.path.join(os.path.dirname(HERE), "results", "safety_clip"))
    ap.add_argument("--seeds", type=int, default=10); ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--jobs", type=int, default=max(1, min(10, (os.cpu_count() or 2) - 2)))
    a = ap.parse_args()
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.abspath(a.metal_root))
    import lab as L
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn")) as ex:
        for part in ex.map(one_seed, [(s, a.seconds, a.results, a.metal_root) for s in range(a.seeds)]):
            rows += part
            print(f"[{time.time() - t0:5.0f} s] seed {part[0]['seed']} done", flush=True)
    rows.sort(key=lambda r: (list(CONDITIONS).index(r["condition"]), r["seed"], r["clip"]))
    stats, total = summarise(rows, L.FLIGHT_METHODS, L.CLIP_METHODS)
    os.makedirs(a.out, exist_ok=True)
    out = dict(methods=L.FLIGHT_METHODS, clipped=list(L.CLIP_METHODS), clip_sigma=L.CLIP_SIGMA, seconds=a.seconds,
               seeds=list(range(a.seeds)), conditions=CONDITIONS,
               note="RMSE in cm from t = 2 s while flying (None = crashed); k chosen on dev seeds 100-102",
               total=total, stats=stats, rows=rows)
    path = os.path.join(a.out, "safety_clip_eval.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(total))
    for c, s in stats.items():
        print(f"{c:22s} " + " | ".join(
            f"{m}: {s['clip_off'][m]['crashes']}->{s['clip_on'][m]['crashes']} crash, "
            f"{s['clip_on'][m]['rmse_median'] or float('nan'):.0f} cm (x{s['clip_on'][m]['ratio_to_nominal_median'] or float('nan'):.1f} nom)"
            for m in L.CLIP_METHODS) + f" | nominal {s['clip_off']['nominal']['rmse_median']:.1f} cm")
    print("wrote", path, f"({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
