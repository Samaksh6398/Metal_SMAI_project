"""Capacity sweep of Meta-L v2 (rbc), 30 Nov 2026: how do training, validation and test error, and closed-loop flight,
change with the encoder width, the rigid-body head width and the latent size?

Configs (width only: 2 layers x window 13, the 25-step receptive field, stay fixed; attention heads = width / 16):
    base                     encoder 32, head 64, latent 6 (the deployed v2, 29,705 trained parameters)
    enc16 enc64 enc128       encoder width (head 64, latent 6)
    head32 head128 head256   rigid-body head hidden width (encoder 32, latent 6)
    both4x                   encoder 128 + head 256
    dc12 dc24                latent size (encoder 32, head 64)
Training budget: steps = 4000 x clip(sqrt(P / P_base), 1, 2), to the nearest 1000 (P = trained parameters; 4000 =
the deployed run). First rule was 4000 x clip(P / P_base, 1, 4) (up to 16000 steps); changed at 15:20 on 30 Nov,
before any result beyond step 500, because 6 parallel jobs ran at 1.1 s/step at width 128 (13 h for the sweep).
Controls, so that size and training length can be told apart:
    same     every config whose budget is above 4000 also trained for 4000 steps
    steps    base trained for 8000 steps (the largest budget)
    data2x   base (and later the chosen config) on twice the training drones (datasets/oracle_pickdrop_1200)
Added at 22:20 on 30 Nov, after the dev results (every run's best checkpoint was its last step; base at 8000 steps beat
every larger config): --steps-budgets 8000 16000 (where does base stop improving?) and --data2x-steps 4000 8000 (does
more data help at either training length?).
Seeds 0, 1, 2. The checkpoint kept is the one with the lowest validation loss (train_model_v2.py always does this).

Run from the repo root (the folder that holds MetaL/ and _common.py); scripts/05_sweep.sh wraps this:
    python MetaL/model_training/benchmark/capacity_sweep.py list
    python MetaL/model_training/benchmark/capacity_sweep.py train --jobs 7 [--groups main same steps]   resumable
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))                 # the repo root (holds MetaL/)
sys.path.insert(0, ROOT)

CONFIGS = {
    "base": dict(),
    "enc16": dict(enc_d=16, enc_heads=1), "enc64": dict(enc_d=64, enc_heads=4), "enc128": dict(enc_d=128, enc_heads=8),
    "head32": dict(rb_h=32), "head128": dict(rb_h=128), "head256": dict(rb_h=256),
    "both4x": dict(enc_d=128, enc_heads=8, rb_h=256),
    "dc12": dict(dc=12), "dc24": dict(dc=24),
}
SEEDS = (0, 1, 2)
BASE_STEPS, MAX_RATIO = 4000, 2.0
GROUP_ORDER = ("main", "steps", "same", "data2x")         # the main sweep finishes first
DATA = os.path.join(ROOT, "datasets", "oracle_pickdrop")
DATA2X = os.path.join(ROOT, "datasets", "oracle_pickdrop_1200")
ROBOT = os.path.join(ROOT, "robots", "oracle.json")    # == RobotConfig() (checked)
OUT = os.environ.get("SWEEP_OUT", os.path.join(ROOT, "models", "capacity_sweep"))   # scripts/ point this at rerun/


def n_params(kw):
    """Trained parameters of a config (everything but the unused payload adversary)."""
    import torch
    from MetaL.config import RobotConfig
    from MetaL.model import Cfg, Norm
    from MetaL.model_rbc import MetaLRBC
    nrm = Norm(torch.zeros(27), torch.ones(27), torch.ones(5), torch.ones(8), 0.0, 1.0)
    m = MetaLRBC(Cfg(variant="rbc", **kw), nrm, torch.zeros(5, 5), RobotConfig())
    return sum(p.numel() for p in m.parameters()) - sum(p.numel() for p in m.adv.parameters())


def budget(name):
    r = min(max((n_params(CONFIGS[name]) / n_params({})) ** 0.5, 1.0), MAX_RATIO)
    return int(round(BASE_STEPS * r / 1000.0)) * 1000


def run_name(cfg, steps, seed, data2x=False):
    return f"{cfg}_st{steps}_s{seed}" + ("_d2x" if data2x else "")


def jobs(groups, data2x_cfgs=("base",), steps_budgets=(8000,), data2x_steps=None):
    out = []
    for g in sorted(groups, key=GROUP_ORDER.index):
        part = []
        for s in SEEDS:
            if g == "main":
                part += [(c, budget(c), s, False) for c in CONFIGS]
            elif g == "same":
                part += [(c, BASE_STEPS, s, False) for c in CONFIGS if budget(c) > BASE_STEPS]
            elif g == "steps":
                part += [("base", st, s, False) for st in steps_budgets]
            elif g == "data2x":
                part += [(c, st, s, True) for c in data2x_cfgs for st in (data2x_steps or [budget(c)])]
        out += sorted(part, key=lambda j: -j[1])                               # longest first within a group
    seen, uniq = set(), []
    for j in out:
        if j not in seen:
            seen.add(j); uniq.append(j)
    return uniq


def command(cfg, steps, seed, data2x):
    kw = dict(dc=6, enc_d=32, enc_heads=2, rb_h=64); kw.update(CONFIGS[cfg])
    d = os.path.join(OUT, run_name(cfg, steps, seed, data2x))
    args = [sys.executable, "-W", "ignore", os.path.join(ROOT, "MetaL", "model_training", "train", "train_model_v2.py"),
            "--config", ROBOT, "--data", DATA2X if data2x else DATA, "--steps", str(steps), "--eval-every", "500",
            "--lam-smooth", "0.01", "--seed", str(seed), "--out", os.path.join(d, "model.pt"),
            "--dc", str(kw["dc"]), "--enc-d", str(kw["enc_d"]), "--enc-heads", str(kw["enc_heads"]), "--rb-h", str(kw["rb_h"])]
    if data2x:
        args += ["--pool", "4"]                                                # all four shards in memory, like the 2-shard runs
    return d, args


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["list", "train"])
    ap.add_argument("--groups", nargs="+", default=["main", "same", "steps"], choices=["main", "same", "steps", "data2x"])
    ap.add_argument("--data2x-configs", nargs="+", default=["base"])
    ap.add_argument("--steps-budgets", type=int, nargs="+", default=[8000], help="steps group: base at these budgets")
    ap.add_argument("--data2x-steps", type=int, nargs="+", help="data2x group: these budgets (default: each config's)")
    ap.add_argument("--jobs", type=int, default=7); ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    J = jobs(a.groups, a.data2x_configs, a.steps_budgets, a.data2x_steps)
    if a.action == "list":
        for c in CONFIGS:
            print(f"{c:8s} params {n_params(CONFIGS[c]):7d}  budget {budget(c)} steps")
        print(f"{len(J)} runs, {sum(j[1] for j in J)} steps in all")
        for j in J:
            print("  ", run_name(*j), "(done)" if os.path.exists(os.path.join(OUT, run_name(*j), "model.pt")) else "")
        return
    env = dict(os.environ, NTHREADS=str(a.threads), PYTHONNOUSERSITE="1", PYTHONPATH="")
    todo = [j for j in J if not os.path.exists(os.path.join(OUT, run_name(*j), "model.pt"))]
    print(f"{len(todo)} of {len(J)} runs to train, {a.jobs} at a time", flush=True)
    running, t0, failed = [], time.time(), []
    while todo or running:
        while todo and len(running) < a.jobs:
            j = todo.pop(0); d, args = command(*j); os.makedirs(d, exist_ok=True)
            log = open(os.path.join(d, "train.log"), "w")
            running.append((j, subprocess.Popen(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log, time.time()))
            print(f"[{(time.time() - t0) / 60:6.1f} min] start {run_name(*j)}", flush=True)
        time.sleep(5)
        for r in list(running):
            j, p, log, ts = r
            if p.poll() is not None:
                running.remove(r); log.close()
                ok = p.returncode == 0 and os.path.exists(os.path.join(OUT, run_name(*j), "model.pt"))
                if not ok:
                    failed.append(run_name(*j))
                print(f"[{(time.time() - t0) / 60:6.1f} min] {'done' if ok else 'FAILED'} {run_name(*j)} "
                      f"({(time.time() - ts) / 60:.1f} min)", flush=True)
    print(f"all done in {(time.time() - t0) / 60:.0f} min; failed: {failed or 'none'}", flush=True)


if __name__ == "__main__":
    main()
