"""train.py + a VALIDATION CURVE: the same meta-training (MetaL.model.train, unchanged), with the validation meta-loss
scored at step 0 and at every one of train()'s log points (every 100 steps) through its log callback. Validation
uses eval_losses.py's objective on fixed windows (identical at every point). Nothing here draws from the training
generator and the model has no dropout, so the run is the plain train.py run -- the final weights are compared
against --reference to show it.

    python MetaL/model_training/train/train_with_valcurve.py --config robots/x500/x500arm_gz.json --data datasets/x500_gz_10k/train.npz \
        --val old16=datasets/x500_gz/val.npz new200=datasets/x500_gz_eval1000/val_200.npz \
        --out model_versions/x500/gz_10k/models/model_main_s0_steps1500_valcurve.pt \
        --curve model_versions/x500/gz_10k/train_logs/main_s0_steps1500_valcurve.csv \
        --reference model_versions/x500/gz_10k/models/model_main_s0_steps1500.pt
"""
import argparse, csv, time
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: F401  (Isaac Gym before torch, when present)
import numpy as np
import torch
from _common import load_cfg
from MetaL.model import Cfg, MetaL, Norm, Split, save_checkpoint, train
from MetaL.model_training.validation.validate import split_val_loss as val_loss, split_windows as windows

ap = argparse.ArgumentParser()
ap.add_argument("--config"); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--val", nargs="+", required=True, help="name=path.npz ...")
ap.add_argument("--curve", required=True); ap.add_argument("--reference")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--windows", type=int, default=300)
a = ap.parse_args()
cfg_r = load_cfg(a.config)


S = Split(a.data); norm = Norm.fit(S)
V = {}
for spec in a.val:
    name, path = spec.split("=", 1)
    Sv = Split(path); V[name] = (Sv, windows(Sv, a.windows, 1001))
cfg = Cfg(variant="main", steps=a.steps, seed=a.seed, n_tasks=S.E)
torch.manual_seed(a.seed)
m = MetaL(cfg, norm, S.Mbar, cfg_r)
rows = []


def point(step, train_mean):
    r = {"step": step, "train_meta_loss_mean100": train_mean}
    r.update({"val_%s" % n: val_loss(m, Sv, W) for n, (Sv, W) in V.items()})
    rows.append(r)
    print("  step %4d  train %s  %s" % (step, "  -   " if train_mean is None else "%.4f" % train_mean,
                                       "  ".join("val_%s %.4f" % (n, r["val_%s" % n]) for n in V)), flush=True)


def log(s):
    print(s, flush=True)
    if "] it " in s:
        point(int(s.split(" it ")[1].split()[0]), float(s.split(" loss ")[1].split()[0]))


point(0, None)
t0 = time.time(); hist = train(m, S, cfg, log=log)
save_checkpoint(m, a.out, hist)
with open(a.curve, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("done in %.0fs -> %s, %s" % (time.time() - t0, a.out, a.curve))
if a.reference:
    ref = torch.load(a.reference, map_location="cpu", weights_only=False)
    d = max(float((v.float() - ref["state"][k].float()).abs().max()) for k, v in m.state_dict().items())
    h = float(np.abs(np.asarray(hist) - np.asarray(ref["hist"])).max())
    print("vs the flown checkpoint %s: max |weight difference| %.3g, max |train-loss difference| %.3g"
          % (a.reference, d, h))
