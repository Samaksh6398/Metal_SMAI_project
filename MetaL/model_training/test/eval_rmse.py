"""Held-out prediction RMSE in PHYSICAL units (N, N m) per model row, on exactly eval_losses.py's fixed windows (same
seeds, same support / query, same true label H_true). eval_losses.py reports the normalised meta-loss (MSE / label
variance); this reports what a slide needs: how many newtons off the 0.5 s query prediction is.

    python MetaL/model_training/test/eval_rmse.py --config robots/x500/x500arm_gz.json --data datasets/x500_gz_10k \
        --models model_versions/x500/gz_10k/models/model_main_s0_steps1500.pt --out model_versions/x500/gz_10k/rmse_heldout.json

Also reports, per split, the label's own std over the query samples (the RMSE of predicting its mean) and the
normalised loss (must reproduce eval_losses.py: the check that the windows and the checkpoint are the same). Held-out
splits only (train.npz of the 10k set needs ~47 GB to load).
"""
import argparse, json, os
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: F401  (Isaac Gym before torch, when present)
import numpy as np
import torch
from _common import load_cfg
from MetaL.model import BURN_C, Split, adapt, load_checkpoint, predict, stretch_terms

ap = argparse.ArgumentParser()
ap.add_argument("--config"); ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--data", default="datasets/drone_10k"); ap.add_argument("--windows", type=int, default=300)
ap.add_argument("--splits", nargs="+", default=["val", "test_id", "ood_payload", "ood_traj", "ood_ctrl"])
ap.add_argument("--out", required=True)
a = ap.parse_args()
cfg = load_cfg(a.config)
ROWS = ["Fx", "Fy", "Fz", "tau_a1", "tau_a2"]
SEEDS = {"train": 1000, "val": 1001, "test_id": 1002, "ood_payload": 1003, "ood_traj": 1004, "ood_ctrl": 1005}  # eval_losses.py: 1000 + split index


def windows(S, n, seed):                       # identical to eval_losses.py
    g = np.random.default_rng(seed)
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    out = []
    for i in range(n):
        ns = int((0.5, 1.0, 2.0)[i % 3] / S.dt)
        L = pre + ns + nq
        out.append((int(g.integers(0, S.E)), int(g.integers(100, S.T - L - 2)), ns))
    return out


@torch.no_grad()
def score(m, S, W, chunk=24):
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    err, lab = [], []
    for ns in sorted({w[2] for w in W}):
        Wn = [w for w in W if w[2] == ns]
        L = pre + ns + nq
        for i in range(0, len(Wn), chunk):
            e = torch.tensor([w[0] for w in Wn[i:i + chunk]]); t0 = torch.tensor([w[1] for w in Wn[i:i + chunk]])
            idx = t0[:, None] + torch.arange(L)[None]
            sup, qry = slice(pre, pre + ns), slice(pre + ns, L)
            T = stretch_terms(m, S, e, idx, S.gtot)
            th = adapt(m, T, sup)
            err.append((predict(m, T, th, qry) - T["H"][:, qry]).reshape(-1, 5))
            lab.append(T["H"][:, qry].reshape(-1, 5))
    err, lab = torch.cat(err).double(), torch.cat(lab).double()
    rmse = err.pow(2).mean(0).sqrt()
    nl = (err / m.Hs.double()).pow(2)
    return {"rmse": dict(zip(ROWS, rmse.tolist())),
            "rmse_force_norm_N": float(err[:, :3].pow(2).sum(1).mean().sqrt()),
            "label_std": dict(zip(ROWS, lab.std(0).tolist())),
            "norm_loss": {"all": float(nl.mean()), "force": float(nl[:, :3].mean()), "arm": float(nl[:, 3:].mean())},
            "n_windows": len(W), "n_samples": int(err.shape[0])}


res = {}
for s in a.splits:
    p = os.path.join(a.data, f"{s}.npz")
    if not os.path.exists(p):
        continue
    S = Split(p); W = windows(S, a.windows, SEEDS[s])
    for mp in a.models:
        m = load_checkpoint(mp, cfg)
        res.setdefault(os.path.basename(mp), {})[s] = r = score(m, S, W)
        print("%-34s %-12s RMSE Fx %.3f Fy %.3f Fz %.3f N  |F| %.3f N  tau %.4f %.4f N m   norm loss %.4f"
              % (os.path.basename(mp), s, *[r["rmse"][k] for k in ROWS[:3]], r["rmse_force_norm_N"],
                 r["rmse"]["tau_a1"], r["rmse"]["tau_a2"], r["norm_loss"]["all"]), flush=True)
    del S
json.dump(res, open(a.out, "w"), indent=1)
print("->", a.out)
