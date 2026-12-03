#!/bin/bash
# model_v9 (Meta-L) VARIATION 2 dataset for the Tarot (2.815 kg). An ADDITION: the variation-1 pipeline
# (MetaL/dataset_collection/collection_run_files/drone_10k_collect.sh + MetaL/model_training/training_run_files/drone_10k_train.sh), its data (datasets/drone_10k) and its model are not touched.
#
#   MetaL/dataset_collection/collection_run_files/drone_30k_pickdrop.sh smoke          64 drones x 60 s into datasets/.../smoke/ (checks everything, ~2 min)
#   MetaL/dataset_collection/collection_run_files/drone_30k_pickdrop.sh data           all shards; resumable (a verified shard is skipped)
#   MetaL/dataset_collection/collection_run_files/drone_30k_pickdrop.sh summary        what is there, sizes, per-shard stats
#   DATA=datasets/<other> ... heldout      only val + test_id (6 shards, same seeds) into another folder
#
# What is in it (MetaL/dataset_collection/trajectory_library.py, MetaL/dataset_collection/collect_pickdrop_v2.py):
#   30,000 drones x 60 s: train 24 x 1,000 (seeds 8000-8023), val 3 x 1,000 (8100-8102), test 3 x 1,000 (8200-8202)
#   drone: 53 trajectory families chained (4-20 s segments), sizes 0.05-3 m, speeds 0.3-3x, horizontal / vertical / tilted,
#          4 velocity profiles; |v| <= 5 m/s, |a_xy| <= 6, |a_z| <= 4 m/s^2, z 0.5-2.7 m
#   arm:   10 families, always moving; shoulder -0.81 +- 0.48, elbow -0.09 +- 1.75 (package angles), <= 2 rad/s, <= 20 rad/s^2
#   every episode: starts empty, 1-2 pick -> carry -> drop cycles, picked mass 0.0-0.8 kg
#   wind: steady +-3 N xy, +-1 N z, gusts 0.3 N; other per-drone ranges as variation 1 (mass, inertia, drag, friction, motor lag)
#
# Storage: one built shard per 1,000 drones (<split>/<split>_NN.npz, ~2.6 GB each, ~78 GB total) + a small
# <split>_NN_payload.npz (payload timeline, pick/drop times, tracking error). The raw .h5 (~2.5 GB) is DELETED once its
# shard is built and verified (user's choice 2026-11-11, disk); it is regenerated exactly from the seed if ever needed.
# Training is NOT a stage here: the whole set does not fit in RAM (~680 GB); it needs a sharded/streaming trainer first.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # model_training/
export PATH=/home/dev/.conda/envs/aerialgym/bin:$PATH
export TAROT_VARIANT=2815g
CFG=robots/tarot/tarot_arm_hardware_2815g.json; DATA=${DATA:-data/drone_30k_pickdrop}   # DATA=... for another folder
DUR=60; N=1000
quiet() { grep -vE "libtinfo|[Ww]arp|Devices:|\"cpu\"|\"cuda|Kernel cache|cache/warp|Importing module|GYM_USD|INFO|np.float|Gymnasium|migration|CUDA Toolkit|WARNING|CRITICAL|Robot COM|Robot mass|robot_manager|UserWarning|torch.tensor|gymutil|allocation|^\s+\[|^\s+\]|tensor\(" || true; }

need() {   # GB free on disk / in RAM before a shard
  local disk mem; disk=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); mem=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  [ "$disk" -ge 8 ] || { echo "REFUSING: ${disk} GB free on disk, a shard needs ~8 GB while it is built" >&2; exit 2; }
  [ "$mem" -ge 24 ] || { echo "REFUSING: ${mem} GB RAM available, building a 1,000-drone shard peaks at ~18 GB" >&2; exit 2; }
}

verify() {   # shard.npz -> 0 if complete and the flight data finite
  python - "$1" "$2" <<'EOF' 2>/dev/null | grep -q OK
import sys, numpy as np
z = np.load(sys.argv[1]); n = int(sys.argv[2])
need = ("R", "v", "w", "acc_meas", "H_meas", "acc_true", "uprev", "task_pick_t", "task_pick_mass")
ok = all(k in z.files for k in need) and z["v"].shape[0] == n and z["v"].shape[1] == 6000
ok = ok and all(np.isfinite(z[k]).all() for k in ("R", "v", "w", "acc_meas", "H_meas", "acc_true", "uprev"))
print("OK" if ok else "BAD")
EOF
}

shard() {   # split index seed noise_seed n
  local d=$DATA/$1; local base=$d/${1}_$(printf %02d $2)
  mkdir -p $d
  if [ -f $base.npz ] && verify $base.npz $5; then echo "$(basename $base): done, verified"; return; fi
  need
  for try in 1 2 3; do       # Isaac Gym segfaults intermittently: retry
    python MetaL/dataset_collection/collect_pickdrop_v2.py --config $CFG --split $1 --seed $3 --n $5 --duration $DUR --out $base.h5 \
        > $base.collect.log 2>&1 && break
    echo "$(basename $base): collection failed, retry $try/2"; rm -f $base.h5
    [ $try -eq 3 ] && { tail -20 $base.collect.log; exit 1; }
  done
  grep -E "episodes x" $base.collect.log | sed 's/ -> .*(/ (/'
  python MetaL/dataset_collection/build_dataset.py --config $CFG --h5 $base.h5 --out $base.npz --seed $4 2>&1 | quiet | tail -1 >/dev/null
  if verify $base.npz $5; then rm -f $base.h5; echo "$(basename $base): built + verified ($(du -h $base.npz | cut -f1)), raw .h5 deleted"
  else echo "$(basename $base): BUILD FAILED VERIFICATION -- raw .h5 kept: $base.h5" >&2; exit 1; fi
}

stage_smoke() { shard smoke 0 9999 9999 64; }

stage_data() {
  for i in $(seq 0 23); do shard train $i $((8000 + i)) $((2100 + i)) $N; done
  for i in 0 1 2; do shard val $i $((8100 + i)) $((2200 + i)) $N; done
  for i in 0 1 2; do shard test_id $i $((8200 + i)) $((2300 + i)) $N; done
}

stage_heldout() {   # val + test_id only (6 shards, the same seeds as stage_data): re-collect the held-out sets
  for i in 0 1 2; do shard val $i $((8100 + i)) $((2200 + i)) $N; done
  for i in 0 1 2; do shard test_id $i $((8200 + i)) $((2300 + i)) $N; done
}

stage_summary() {
  for s in train val test_id; do
    n=$( (ls $DATA/$s/${s}_??.npz 2>/dev/null || true) | wc -l)
    echo "$s: $n shards, $( (du -ch $DATA/$s/${s}_??.npz 2>/dev/null || echo 0) | tail -1 | cut -f1)"
  done
  python - $DATA <<'EOF' 2>/dev/null
import glob, sys, numpy as np
for s in ("train", "val", "test_id"):
    f = sorted(glob.glob(f"{sys.argv[1]}/{s}/{s}_??_payload.npz"))
    if not f: continue
    P = [np.load(x) for x in f]; m = np.concatenate([p["pick_mass"][np.isfinite(p["pick_t"])] for p in P])
    tr = np.concatenate([p["track_err"].ravel() for p in P])
    print(f"  {s}: {sum(len(p['pick_t']) for p in P)} drones, {len(m)} picks, mass {m.min():.2f}-{m.max():.2f} kg, "
          f"tracking error median {np.median(tr):.3f} p99 {np.percentile(tr, 99):.3f} m")
EOF
  echo "disk free: $(df -h --output=avail . | tail -1)"
}

[ $# -eq 0 ] && { sed -n '2,25p' "$0"; exit 1; }
for st in "$@"; do
  declare -F "stage_$st" >/dev/null || { echo "unknown stage: $st" >&2; exit 1; }
  echo "=== $st  ($(date +%H:%M))"
  "stage_$st"
done
echo "=== done: $*"
