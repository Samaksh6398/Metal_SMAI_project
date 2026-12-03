#!/bin/bash
# model_v9 (Meta-L) for the REBUILT drone: 2.815 kg all-up, 2.532 kg without the arm (weighed 2026-11-07). A copy of
# the 3.30 kg pipeline (now old_files/2026-11_tarot_3300g_pipeline/) with new names ending in _hardware_2815g.
# Every file this writes is a name ending in _hardware (the Tarot).
#
# TRAINING half of the model v1 (10k) pipeline (the data first: MetaL/dataset_collection/collection_run_files/drone_10k_collect.sh)
#   MetaL/model_training/training_run_files/drone_10k_train.sh all          train -> eval
#   MetaL/model_training/training_run_files/drone_10k_train.sh eval         any list of stages, in the order given
#
# Stages
#   train   main, seed 0, 1,500 steps (the deployed recipe: model_main_s0_steps1500) -> model_versions/model_v1/trained_10k/models/
#   eval    query losses on train / val / test_id
#   train and eval only read the data (datasets/drone_10k/*.npz) and the config.
#
# Memory: training on 10,000 x 10 s drones peaked at 47 GB (2026-10-30). The train stage refuses with less free.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # model_training/
export PATH=/home/dev/.conda/envs/aerialgym/bin:$PATH
export TAROT_VARIANT=2815g
CFG=robots/tarot/tarot_arm_hardware_2815g.json; DATA=datasets/drone_10k; RES=model_versions/model_v1/trained_10k
quiet() { grep -vE "libtinfo|[Ww]arp|Devices:|\"cpu\"|\"cuda|Kernel cache|cache/warp|Importing module|GYM_USD|INFO|np.float|Gymnasium|migration|CUDA Toolkit" || true; }

stage_train() {
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "${MIN_FREE_GB:-50}" ]; then
    echo "REFUSING to train: ${avail} GB free, training on 10k drones peaked at 47 GB (free memory first)" >&2; exit 2
  fi
  mkdir -p $RES/models $RES/train_logs
  python MetaL/model_training/train/train_model_v1.py --config $CFG --data $DATA/train.npz --variant main --seed 0 --steps 1500 \
      --out $RES/models/model_main_s0_steps1500_hardware_2815g.pt > $RES/train_logs/main_s0_steps1500_hardware_2815g.log 2>&1
  tail -1 $RES/train_logs/main_s0_steps1500_hardware_2815g.log
}

stage_eval() {
  mkdir -p $DATA/eval
  for s in train val test_id; do ln -sf ../$s.npz $DATA/eval/$s.npz; done
  python MetaL/model_training/validation/eval_losses.py --config $CFG --data $DATA/eval --models $RES/models/model_main_s0_steps1500_hardware_2815g.pt \
      --out $RES/losses_hardware_2815g.json 2>&1 | quiet | tail -6
}

[ $# -eq 0 ] && { sed -n '2,22p' "$0"; exit 1; }
STAGES=("$@"); [ "$1" = all ] && STAGES=(train eval)
for st in "${STAGES[@]}"; do
  declare -F "stage_$st" >/dev/null || { echo "unknown stage: $st" >&2; exit 1; }
  echo "=== $st  ($(date +%H:%M))"
  "stage_$st"
done
echo "=== done: ${STAGES[*]}"
