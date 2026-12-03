"""TEST: the held-out score of trained models on a sharded dataset's test split (datasets/drone_30k_pickdrop/test_id/).

Never used while training or choosing a checkpoint (that is validation/validate.py on the val split), so this is the
unbiased number for a finished model. Same windows and loss as validation, on the test_id shards: fixed windows,
TEST_SEED = 4321, --windows per shard (default 200 -> 600), Ts = 1.0 s support, Tq = 0.5 s query; normalised loss
(as training) and RMSE per row in N / N m. Model v1 and v2+ checkpoints are both accepted (detected from the file).

    python MetaL/model_training/test/run_test.py --config robots/tarot/tarot_arm_hardware_2815g.json \
        --data datasets/drone_30k_pickdrop --models model_versions/model_v1/trained_30k/models/model_main_s0_v2.pt \
        model_versions/model_v2/models/model_v2_s0.pt --out model_versions/test_scores.json
Models with a non-default encoder window need --enc-win (the testing/ v3 models, 26 / 51, were deleted 2026-11-25).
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

from MetaL.model_training.shard_windows import fixed_windows, score  # noqa: E402
from MetaL.model_training.validation.validate import load_any  # noqa: E402

TEST_SEED = 4321


def test_set(data, keep, n_per, Mbar, gtot, dt):
    te = sorted(glob.glob(f"{data}/test_id/test_id_??.npz"))
    return fixed_windows(te, keep["test_id"], n_per, TEST_SEED, Mbar, gtot, dt)


def main():
    from _common import load_cfg
    ap = argparse.ArgumentParser(description="held-out test loss of checkpoints on a sharded dataset's test_id split")
    ap.add_argument("--config", required=True); ap.add_argument("--data", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--windows", type=int, default=200, help="per test shard")
    ap.add_argument("--keep", default="keep_episodes_tilt60_err2m.json")
    ap.add_argument("--enc-win", type=int, default=0, help="encoder attention window, if not the default 13")
    ap.add_argument("--out", help="write the scores as json")
    a = ap.parse_args()
    if a.enc_win:                                              # the testing/ v3 models: wider encoder window
        import MetaL.model as M
        _init = M.Encoder.__init__
        M.Encoder.__init__ = lambda self, dz, d=32, nh=2, layers=2, win=a.enc_win, dc=6: _init(self, dz, d, nh, layers, win, dc)
        M.BURN_C = 2 * (a.enc_win - 1)
        import MetaL.model_training.shard_windows as SW
        SW.PRE = M.BURN_C + 48                                 # windows start after the longer encoder history
    cfg_r = load_cfg(a.config)
    keep = json.load(open(os.path.join(a.data, a.keep)))
    z0 = np.load(sorted(glob.glob(f"{a.data}/test_id/test_id_??.npz"))[0])
    Mbar = torch.as_tensor(z0["Mbar"], dtype=torch.float32); gtot = torch.as_tensor(z0["gtot"], dtype=torch.float32)
    dt = float(z0["dt"]); del z0
    W = test_set(a.data, keep, a.windows, Mbar, gtot, dt)
    print(f"test: {W.E} fixed windows from the test_id shards (seed {TEST_SEED}, Ts 1.0 s, Tq 0.5 s)", flush=True)
    res = {}
    for p in a.models:
        m, rbc = load_any(p, cfg_r)
        l, r = score(m, W, rbc=rbc)
        res[p] = dict(test_loss=l, rmse=r.tolist(), rbc=rbc)
        print(f"{os.path.basename(p)}: test loss {l:.4f}  RMSE [Fx Fy Fz N | Mx My N m] {np.round(r, 3)}", flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
