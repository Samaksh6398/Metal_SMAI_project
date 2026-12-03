"""Meta-train (Fig. 3 of the architecture page). Initialization is seeded (the frozen oracle runs were not).
python MetaL/model_training/train/train_model_v1.py --data datasets/train.npz --variant main|noc --seed 0 --out model_versions/x500/base/model_main_s0.pt [--steps 1500]"""
import argparse, time
import torch
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "..", ".."))   # model_training/: _common
import _common  # noqa: F401
from _common import load_cfg
from MetaL.model import Cfg, MetaL, Norm, Split, save_checkpoint, train

ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--variant", default="main")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--out", required=True)
ap.add_argument("--config")
a = ap.parse_args()
cfg_r = load_cfg(a.config)
S = Split(a.data); norm = Norm.fit(S)
cfg = Cfg(variant=a.variant, steps=a.steps, seed=a.seed, n_tasks=S.E)
torch.manual_seed(a.seed)
m = MetaL(cfg, norm, S.Mbar, cfg_r)
t0 = time.time(); hist = train(m, S, cfg, log=lambda s: print(s, flush=True))
save_checkpoint(m, a.out, hist)
print(f"done {a.variant} seed {a.seed} in {time.time() - t0:.0f}s -> {a.out}")
