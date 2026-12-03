"""Logged episodes (HDF5) -> training / evaluation split (npz) with the sensor model and filters applied.
python MetaL/dataset_collection/build_dataset.py --h5 datasets/logs/train.h5 --out datasets/train.npz --seed 21 [--config ...]
The seed sets the sensor-noise draw (seed + 2000), as in the frozen splits."""
import argparse
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", ".."))   # model_training/: _common
import _common  # noqa: F401
from _common import load_cfg
from MetaL.dataset_collection.builder import build_split
from MetaL.rb import RigidBody

ap = argparse.ArgumentParser(); ap.add_argument("--h5", nargs="+", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--config")
a = ap.parse_args()
cfg = load_cfg(a.config)
print(build_split(a.h5, a.out, cfg, RigidBody(cfg).mbar(), a.seed))
