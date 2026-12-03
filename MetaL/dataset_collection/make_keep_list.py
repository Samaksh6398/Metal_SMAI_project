"""The KEEP list of a sharded dataset: per shard, the episodes training / validation / testing use. An episode is left
out if the drone ever tilted 60 deg or more, or drifted 2 m or more from its reference (the collector flew it badly).
Rule reconstructed 2026-11-23 and checked to reproduce datasets/drone_30k_pickdrop/keep_episodes_tilt60_err2m.json
exactly (val_00: 942 / 942, test_id_00: 932 / 932 episodes).

    python MetaL/dataset_collection/make_keep_list.py datasets/drone_30k_pickdrop  -> <data>/keep_episodes_tilt60_err2m.json
"""
import glob
import json
import os
import sys

import numpy as np

TILT_DEG, ERR_M = 60.0, 2.0


def keep_episodes(shard):
    z = np.load(shard); p = np.load(shard.replace(".npz", "_payload.npz"))
    R = z["R"].reshape(z["R"].shape[0], z["R"].shape[1], 3, 3)
    tilt = np.degrees(np.arccos(np.clip(R[..., 2, 2], -1, 1))).max(1)
    err = p["track_err"].max(1)
    return np.where((tilt < TILT_DEG) & (err < ERR_M))[0].tolist()


def main():
    data = sys.argv[1]
    out = {}
    for split in ("train", "val", "test_id"):
        shards = sorted(glob.glob(f"{data}/{split}/{split}_??.npz"))
        if shards:
            out[split] = {os.path.basename(s): keep_episodes(s) for s in shards}
            n = sum(len(v) for v in out[split].values())
            print(f"{split}: {len(shards)} shards, {n} kept episodes")
    path = os.path.join(data, "keep_episodes_tilt60_err2m.json")
    json.dump(out, open(path, "w"))
    print("->", path)


if __name__ == "__main__":
    main()
