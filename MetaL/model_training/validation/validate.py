"""VALIDATION: the loss on the validation split, used to pick the checkpoint while training and to compare models.

Sharded datasets (datasets/drone_30k_pickdrop/val/val_NN.npz): fixed windows, VAL_SEED = 1234, --val-windows per shard
(default 200 -> 600 windows), Ts = 1.0 s support, Tq = 0.5 s query; normalised loss (as training) and RMSE per row in
N / N m. These are exactly the windows and the loss every training run has reported as "val loss" (moved out of
train_model_v1_sharded.py / train_model_v2.py on 2026-11-22, unchanged).
Single-file datasets (the 10k / x500 val.npz, train_with_valcurve.py): split_windows / split_val_loss (eval_losses.py's).

The training scripts call val_set() once and val_loss() every --eval-every steps. Standalone, to score checkpoints:
    python MetaL/model_training/validation/validate.py --config robots/tarot/tarot_arm_hardware_2815g.json \
        --data datasets/drone_30k_pickdrop --models model_versions/model_v2/models/model_v2_s0.pt [--rbc auto]
"""
import argparse
import glob
import json
import os
import os as _os
import sys as _sys

_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: E402,F401  (Isaac Gym before torch, when present)
import numpy as np  # noqa: E402
import torch  # noqa: E402

from MetaL.model import BURN_C, adapt, predict, stretch_terms  # noqa: E402
from MetaL.model_training.shard_windows import fixed_windows, score  # noqa: E402

VAL_SEED = 1234


def val_set(data, keep, n_per, Mbar, gtot, dt, shards=None):
    """The fixed validation windows of a sharded dataset (keep = the loaded keep json)."""
    va = shards if shards is not None else sorted(glob.glob(f"{data}/val/val_??.npz"))
    return fixed_windows(va, keep["val"], n_per, VAL_SEED, Mbar, gtot, dt)


def val_loss(m, W_val, rbc=False):
    """(normalised loss, RMSE per row) of model m on the validation windows."""
    return score(m, W_val, rbc=rbc)


# ---------------------------------------------------------------- single-file splits (train_with_valcurve.py)
def split_windows(S, n, seed):
    """eval_losses.py's sampler: n windows, support 0.5 / 1 / 2 s in turn, query 0.5 s."""
    g = np.random.default_rng(seed)
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    out = []
    for i in range(n):
        ns = int((0.5, 1.0, 2.0)[i % 3] / S.dt)
        out.append((int(g.integers(0, S.E)), int(g.integers(100, S.T - (pre + ns + nq) - 2)), ns))
    return out


@torch.no_grad()
def split_val_loss(m, S, W, chunk=24):
    """eval_losses.py's loss(), all five rows, on split_windows."""
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    tot = []
    for ns in sorted({w[2] for w in W}):
        Wn = [w for w in W if w[2] == ns]
        L = pre + ns + nq
        for i in range(0, len(Wn), chunk):
            e = torch.tensor([w[0] for w in Wn[i:i + chunk]]); t0 = torch.tensor([w[1] for w in Wn[i:i + chunk]])
            idx = t0[:, None] + torch.arange(L)[None]
            sup, qry = slice(pre, pre + ns), slice(pre + ns, L)
            T = stretch_terms(m, S, e, idx, S.gtot)
            th = adapt(m, T, sup)
            tot.append((((predict(m, T, th, qry) - T["H"][:, qry]) / m.Hs) ** 2).mean((1, 2)))
    return float(torch.cat(tot).mean())


def load_any(path, cfg_r):
    """A checkpoint of model v1 (MetaL) or v2+ (MetaLRBC) -> (model, rbc). MetaL.model_rbc.load_any does the loading."""
    from MetaL.model_rbc import MetaLRBC, load_any as _load
    m = _load(path, cfg_r)
    return m, isinstance(m, MetaLRBC)


def main():
    from _common import load_cfg
    ap = argparse.ArgumentParser(description="validation loss of checkpoints on a sharded dataset's val split")
    ap.add_argument("--config", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--val-windows", type=int, default=200, help="per val shard (training's default)")
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json")
    ap.add_argument("--out", help="write the scores as json")
    a = ap.parse_args()
    cfg_r = load_cfg(a.config)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    z0 = np.load(sorted(glob.glob(f"{a.data}/val/val_??.npz"))[0])
    Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32); gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32)
    dt = float(z0["dt"]); del z0
    W = val_set(a.data, keep, a.val_windows, Mbar, gtot, dt)
    print(f"val: {W.E} fixed windows (seed {VAL_SEED}, Ts 1.0 s, Tq 0.5 s)", flush=True)
    res = {}
    for p in a.models:
        m, rbc = load_any(p, cfg_r)
        l, r = val_loss(m, W, rbc=rbc)
        res[p] = dict(val_loss=l, rmse=r.tolist(), rbc=rbc)
        print(f"{os.path.basename(p)}: val loss {l:.4f}  RMSE [Fx Fy Fz N | Mx My N m] {np.round(r, 3)}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
