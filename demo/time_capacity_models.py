"""Capacity sweep: real-time cost of each model size, measured on a quiet machine.

    python demo/time_capacity_models.py --metal-root .         (run from the repo root, nothing else running)

ms per lab physics tick in flight mode (all seven drones) with each sweep model in the two Meta-L drones. One process,
torch 1 thread, models interleaved over two passes, 6 conditions x 5 s, seed 0. The GUI budget is 10 ms.
Writes results/capacity_sweep/ms_per_tick_quiet.json (read by capacity_report.py).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from eval_capacity_flight import one  # noqa: E402

SW = os.path.join(os.path.dirname(HERE), "models", "capacity_sweep")
MODELS = ["deployed", "base_st8000_s0", "enc64_st7000_s0", "enc128_st8000_s0", "head256_st7000_s0", "both4x_st8000_s0"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metal-root", required=True, help="folder that contains MetaL/")
    ap.add_argument("--seconds", type=float, default=5.0)
    a = ap.parse_args()
    res = os.path.join(os.path.dirname(HERE), "results")
    out = {}
    for p in range(2):
        for name in (MODELS if p == 0 else MODELS[::-1]):
            path = None if name == "deployed" else os.path.join(SW, name, "model.pt")
            rows = one((name, path, 0, a.seconds, os.path.join(res, "oracle_demo"), os.path.abspath(a.metal_root)))
            out.setdefault(name, []).extend(r["ms_per_tick"] for r in rows)
            print(p, name, [r["ms_per_tick"] for r in rows], flush=True)
    json.dump(dict(note=__doc__.split("\n\n")[2].strip(), ms_per_tick=out,
                   median={k: float(np.median(v)) for k, v in out.items()}),
              open(os.path.join(res, "capacity_sweep", "ms_per_tick_quiet.json"), "w"), indent=1)
    for k, v in out.items():
        print(f"{k:18} median {np.median(v):6.2f} ms/tick  (min {min(v):.2f}, max {max(v):.2f}, n {len(v)})")


if __name__ == "__main__":
    main()
