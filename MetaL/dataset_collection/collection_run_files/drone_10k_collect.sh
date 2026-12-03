#!/bin/bash
# model_v9 (Meta-L) for the REBUILT drone: 2.815 kg all-up, 2.532 kg without the arm (weighed 2026-11-07). A copy of
# the 3.30 kg pipeline (now old_files/2026-11_tarot_3300g_pipeline/) with new names ending in _hardware_2815g.
# Every file this writes is a name ending in _hardware (the Tarot).
#
# COLLECTION half of the model v1 (10k) pipeline; training + evaluation: MetaL/model_training/training_run_files/drone_10k_train.sh
#   MetaL/dataset_collection/collection_run_files/drone_10k_collect.sh all          config -> check -> data -> build
#   MetaL/dataset_collection/collection_run_files/drone_10k_collect.sh data build   any list of stages, in the order given
#
# Stages
#   config  robots/tarot/tarot_arm_hardware.urdf (make_tarot_urdf.py, from the USD) -> robots/tarot/tarot_arm_hardware.json
#   check   convention check (the label must equal the true-parameter model) -- PASS before anything else
#   data    10 chunks x 1,000 drones x 10 s (seeds 6000-6009, Lee collector, multisine, payload 0-0.3 kg) + val / test_id
#           (256 drones each, seeds 6100 / 6200), all with the TAROT arm range (robots/robot_setup/run_with_tarot_references.py)
#   build   the npz splits (sensor noise + the deployed filters)
#   The Tarot's arm range needs robots/robot_setup/run_with_tarot_references.py around collect / check (see its header); build and train
#   only read the data and the config.
#
# Memory: training on 10,000 x 10 s drones peaked at 47 GB (2026-10-30). The train stage refuses with less free.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # model_training/
export PATH=/home/dev/.conda/envs/aerialgym/bin:$PATH
export TAROT_VARIANT=2815g
CFG=robots/tarot/tarot_arm_hardware_2815g.json; DATA=datasets/drone_10k; RES=model_versions/model_v1/trained_10k
HW="python robots/robot_setup/run_with_tarot_references.py"
quiet() { grep -vE "libtinfo|[Ww]arp|Devices:|\"cpu\"|\"cuda|Kernel cache|cache/warp|Importing module|GYM_USD|INFO|np.float|Gymnasium|migration|CUDA Toolkit" || true; }

stage_config() { python robots/robot_setup/make_tarot_config.py 2>&1 | quiet | tail -2; }

stage_check() {
  $HW robots/robot_setup/check_conventions.py --adapter aerialgym --config $CFG 2>&1 | quiet | tail -1
}

collect() {   # split seed n out
  for try in 1 2 3; do       # Isaac Gym segfaults intermittently: retry a crashed collection
    if [ -f "$4" ] && [ $try -eq 1 ]; then echo "$(basename $4): already collected"; return; fi
    $HW MetaL/dataset_collection/collect_pickdrop_v1.py --adapter aerialgym --config $CFG --split "$1" --seed "$2" --n "$3" --duration 10 \
        --out "$4" > "${4%.h5}.collect.log" 2>&1 && { grep -E "episodes" "${4%.h5}.collect.log"; return; }
    echo "$(basename $4): collection failed, retry $try/2"; rm -f "$4"
    [ $try -eq 3 ] && { tail -20 "${4%.h5}.collect.log"; exit 1; }
  done
}

stage_data() {
  mkdir -p $DATA/logs
  for i in 0 1 2 3 4 5 6 7 8 9; do collect train $((6000 + i)) 1000 $DATA/logs/train_0$i.h5; done
  collect val 6100 256 $DATA/logs/val.h5
  collect test_id 6200 256 $DATA/logs/test_id.h5
}

stage_build() {
  python MetaL/dataset_collection/build_dataset.py --config $CFG --h5 $DATA/logs/train_0?.h5 --out $DATA/train.npz --seed 21 2>&1 | quiet | tail -1
  python MetaL/dataset_collection/build_dataset.py --config $CFG --h5 $DATA/logs/val.h5 --out $DATA/val.npz --seed 22 2>&1 | quiet | tail -1
  python MetaL/dataset_collection/build_dataset.py --config $CFG --h5 $DATA/logs/test_id.h5 --out $DATA/test_id.npz --seed 101 2>&1 | quiet | tail -1
}

[ $# -eq 0 ] && { sed -n '2,20p' "$0"; exit 1; }
STAGES=("$@"); [ "$1" = all ] && STAGES=(config check data build)
for st in "${STAGES[@]}"; do
  declare -F "stage_$st" >/dev/null || { echo "unknown stage: $st" >&2; exit 1; }
  echo "=== $st  ($(date +%H:%M))"
  "stage_$st"
done
echo "=== done: ${STAGES[*]}"
