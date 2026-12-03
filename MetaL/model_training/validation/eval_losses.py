"""Train / validation / test loss of trained models, with EXACTLY the meta-training objective (MetaL.model.train):
a window from one flight -> fit theta on its support part (0.5, 1 or 2 s, IV-ridge from the learned prior) -> predict
the next 0.5 s (query) -> mean squared error per model row, divided by the row's label std (Hs). The training script
only logs the train loss; this scores the held-out splits the same way, on fixed seeded windows (identical for every
model), without gradients.

    python MetaL/model_training/validation/eval_losses.py --config robots/x500/x500arm.json --models model_versions/x500/base/models/*.pt [--windows 300]
writes model_versions/x500/base/losses.json and prints one table.

Columns: train = mean of the last 100 training steps (from the checkpoint's history, random windows);
train_fixed / val / test_id / ood_* = this script, fixed windows. ood_payload: heavier payloads than training;
ood_traj: figure-8 trajectories; ood_ctrl: data flown by a different controller.
"""
import argparse, glob, json, os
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
ap.add_argument("--out", default="model_versions/model_v1/trained_10k/losses_hardware_2815g.json")
a = ap.parse_args()
cfg = load_cfg(a.config)
SPLITS = ["train", "val", "test_id", "ood_payload", "ood_traj", "ood_ctrl"]
data = {s: Split(os.path.join(a.data, f"{s}.npz")) for s in SPLITS if os.path.exists(os.path.join(a.data, f"{s}.npz"))}


def windows(S, n, seed):
    """Fixed windows: (episode, start, support length) with the training sampler's ranges."""
    g = np.random.default_rng(seed)
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    out = []
    for i in range(n):
        ns = int((0.5, 1.0, 2.0)[i % 3] / S.dt)
        L = pre + ns + nq
        out.append((int(g.integers(0, S.E)), int(g.integers(100, S.T - L - 2)), ns))
    return out


@torch.no_grad()
def loss(m, S, W, chunk=24):
    pre, nq = BURN_C + 48, int(0.5 / S.dt)
    tot = {"all": [], "force": [], "arm": []}
    for ns in sorted({w[2] for w in W}):
        Wn = [w for w in W if w[2] == ns]
        L = pre + ns + nq
        for i in range(0, len(Wn), chunk):
            e = torch.tensor([w[0] for w in Wn[i:i + chunk]]); t0 = torch.tensor([w[1] for w in Wn[i:i + chunk]])
            idx = t0[:, None] + torch.arange(L)[None]
            sup, qry = slice(pre, pre + ns), slice(pre + ns, L)
            T = stretch_terms(m, S, e, idx, S.gtot)
            th = adapt(m, T, sup)
            se = ((predict(m, T, th, qry) - T["H"][:, qry]) / m.Hs) ** 2          # (B, nq, 5)
            tot["all"].append(se.mean((1, 2))); tot["force"].append(se[..., :3].mean((1, 2)))
            tot["arm"].append(se[..., 3:].mean((1, 2)))
    return {k: float(torch.cat(v).mean()) for k, v in tot.items()}


W = {s: windows(S, a.windows, 1000 + k) for k, (s, S) in enumerate(data.items())}
res = {}
paths = sorted(set(sum((glob.glob(p) for p in a.models), [])))
for p in paths:
    m = load_checkpoint(p, cfg)
    hist = torch.load(p, weights_only=False, map_location="cpu").get("hist", [])
    r = {"train": float(np.mean(hist[-100:])) if hist else float("nan")}
    for s, S in data.items():
        r["train_fixed" if s == "train" else s] = loss(m, S, W[s])
    res[os.path.basename(p)] = r
    print(os.path.basename(p), "done", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
json.dump(res, open(a.out, "w"), indent=1)

cols = ["train_fixed", "val", "test_id", "ood_payload", "ood_traj", "ood_ctrl"]
print("\nmeta-loss = query MSE / label variance, all 5 rows (force rows | arm rows)")
print("%-20s %8s " % ("model", "train") + " ".join("%22s" % c for c in cols))
for n, r in res.items():
    print("%-20s %8.4f " % (n, r["train"]) + " ".join(
        "%8.4f (%5.3f|%5.3f)" % (r[c]["all"], r[c]["force"], r[c]["arm"]) if c in r else "%22s" % "-" for c in cols))
mean = lambda c, k: np.mean([r[c][k] for r in res.values() if c in r])
print("%-20s %8.4f " % ("MEAN", np.mean([r["train"] for r in res.values()])) + " ".join(
    "%8.4f (%5.3f|%5.3f)" % (mean(c, "all"), mean(c, "force"), mean(c, "arm")) for c in cols))
