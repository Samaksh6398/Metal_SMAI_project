"""Offline scores of the capacity sweep (capacity_sweep.py): training, validation and test error of every run, all on
fixed windows with the same procedure (1 s support -> 0.5 s query, the training loss: MSE / label std per row).

    train  200 fixed windows from the two training shards every run trained on (seed 5678, 100 per shard)
    val    the 200 validation windows every training run reports (seed 1234; checkpoint selection uses these)
    test   the benchmark's 200 test windows (seed 4321; = run_test.py / the leaderboard)

Per run (models/capacity_sweep/<run>/):
    curve  every saved checkpoint (every 500 steps): loss + RMSE per row on train, val, test
    final  the kept checkpoint (lowest val loss): per-window test loss (paired comparisons across configs), test at
           0.5 / 1 / 2 s support (the benchmark's seeds 4322 / 4321 / 4323), and the zero-shot base moments + identified
           total-mass error on val and test (zero_shot_moments.py, unchanged)
Writes <out>/<run>.json; runs already scored are skipped.

    python MetaL/model_training/benchmark/capacity_eval.py --jobs 14 [--runs name ...]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, ROOT)

TRAIN_SEED = 5678
_W = {}


def _init(data):
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from MetaL.model_training.benchmark.run_benchmark import TEST_SEED, VAL_SEED, fixed_windows_ids
    keep = json.load(open(os.path.join(data, "keep_episodes_tilt60_err2m.json")))
    tr = [os.path.join(data, "train", f"train_{i:02d}.npz") for i in (0, 1)]
    va = sorted(glob.glob(f"{data}/val/val_??.npz")); te = sorted(glob.glob(f"{data}/test_id/test_id_??.npz"))
    z0 = np.load(va[0]); Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32)
    gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32); dt = float(z0["dt"]); del z0
    _W["train"] = (fixed_windows_ids(tr, keep["train"], 100, TRAIN_SEED, 1.0, Mbar, gtot, dt), 1.0)
    _W["val"] = (fixed_windows_ids(va, keep["val"], 200, VAL_SEED, 1.0, Mbar, gtot, dt), 1.0)
    _W["test"] = (fixed_windows_ids(te, keep["test_id"], 200, TEST_SEED, 1.0, Mbar, gtot, dt), 1.0)
    _W["test_Ts0.5"] = (fixed_windows_ids(te, keep["test_id"], 200, TEST_SEED + 1, 0.5, Mbar, gtot, dt), 0.5)
    _W["test_Ts2.0"] = (fixed_windows_ids(te, keep["test_id"], 200, TEST_SEED + 2, 2.0, Mbar, gtot, dt), 2.0)


def per_window(m, key, chunk=100):
    """(per-window normalised loss (E,), RMSE per row (5,)) of model m on the window set `key`."""
    import torch
    from MetaL.model_training.benchmark.run_benchmark import TQ, subset
    from MetaL.model_training.shard_windows import window_loss
    (W, _ids), Ts = _W[key]
    L, S = [], []
    with torch.no_grad():
        for i in range(0, W.E, chunk):
            _, err = window_loss(m, subset(W, slice(i, min(i + chunk, W.E)), rbc=True), Ts, TQ, rbc=True)
            L.append(((err / m.Hs) ** 2).mean((1, 2))); S.append((err ** 2).mean(1))
    return torch.cat(L).numpy(), torch.cat(S).mean(0).sqrt().numpy()


def score_run(args):
    run_dir, out, data, viz_live = args
    import numpy as np
    import torch
    from MetaL.config import RobotConfig
    from MetaL.model_rbc import load_any
    t0 = time.time(); robot = RobotConfig(); name = os.path.basename(run_dir)
    ev = json.load(open(os.path.join(run_dir, "model_evals.json")))
    ck = sorted(glob.glob(os.path.join(run_dir, "model_step*.pt")), key=lambda p: int(re.findall(r"step(\d+)", p)[-1]))
    curve = []
    for p in ck:
        m = load_any(p, robot); row = dict(step=int(re.findall(r"step(\d+)", p)[-1]))
        for k in ("train", "val", "test"):
            l, r = per_window(m, k); row[f"{k}_loss"] = float(l.mean()); row[f"{k}_rmse"] = r.tolist()
        curve.append(row)
    best = os.path.join(run_dir, "model.pt"); m = load_any(best, robot)
    best_step = int(re.findall(r"step(\d+)", ev["best"])[-1])
    final = dict(best_step=best_step)
    for k in ("train", "val", "test", "test_Ts0.5", "test_Ts2.0"):
        l, r = per_window(m, k); final[f"{k}_loss"] = float(l.mean()); final[f"{k}_rmse"] = r.tolist()
        if k == "test":
            ids = _W["test"][0][1]
            final["test_window_loss"] = l.tolist()
            final["test_window_episode"] = (ids[:, 0] * 100000 + ids[:, 1]).tolist()     # cluster for bootstrap / Wilcoxon
    # the training script's own val score of the kept checkpoint must equal this one (same windows, same loss)
    v_train = min(e["val_loss"] for e in ev["evals"])
    final["val_parity_abs_diff"] = abs(v_train - final["val_loss"])
    zs = {}
    for split in ("val", "test_id"):
        zd = os.path.join(out, "zero_shot", name)
        r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, "zero_shot_moments.py"), "--data", data,
                            "--model", best, "--out", zd, "--viz-live", viz_live, "--split", split],
                           cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0:
            zs[split] = dict(error=r.stderr[-800:]); continue
        z = json.load(open(os.path.join(zd, f"zero_shot_moments_{split}.json")))
        zs[split] = dict(pi_hat_payload_rmse_Nm=z["all"]["pi_hat_payload"]["rmse_total_Nm"],
                         nominal_rmse_Nm=z["all"]["nominal"]["rmse_total_Nm"],
                         pi_hat_rmse_Nm=z["all"]["pi_hat"]["rmse_total_Nm"],
                         mass_error_kg=z["meta"]["pi_hat_total_mass_error_kg"])
    final["zero_shot"] = zs
    cfg = torch.load(best, weights_only=False, map_location="cpu")["cfg"]
    npar = sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.adv.parameters())
    res = dict(run=name, cfg={k: cfg[k] for k in ("dc", "enc_d", "enc_heads", "rb_h", "steps", "seed")}, params=npar,
               train_log=dict(evals=ev["evals"]), curve=curve, final=final, seconds=round(time.time() - t0, 1))
    json.dump(res, open(os.path.join(out, f"{name}.json"), "w"), indent=1)
    return name, final["val_loss"], final["test_loss"], res["seconds"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", default=os.path.join(ROOT, "models", "capacity_sweep"))
    ap.add_argument("--data", default=os.path.join(ROOT, "datasets", "oracle_pickdrop"))
    ap.add_argument("--viz-live", default=os.path.join(ROOT, "demo"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "capacity_sweep", "offline"))
    ap.add_argument("--runs", nargs="*"); ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--rescore", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs = [d for d in sorted(glob.glob(os.path.join(a.sweep, "*"))) if os.path.exists(os.path.join(d, "model.pt"))]
    if a.runs:
        runs = [d for d in runs if os.path.basename(d) in a.runs]
    if not a.rescore:
        runs = [d for d in runs if not os.path.exists(os.path.join(a.out, os.path.basename(d) + ".json"))]
    print(f"{len(runs)} runs to score", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.jobs, mp_context=mp.get_context("spawn"), initializer=_init, initargs=(a.data,)) as ex:
        for name, v, t, s in ex.map(score_run, [(d, a.out, a.data, a.viz_live) for d in runs]):
            print(f"[{time.time() - t0:5.0f} s] {name}: val {v:.4f} test {t:.4f} ({s:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
