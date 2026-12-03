#!/bin/bash
# TRAINING, VALIDATION and TEST on the 30k pick-and-drop dataset (datasets/drone_30k_pickdrop; the data first:
# MetaL/dataset_collection/collection_run_files/drone_30k_pickdrop.sh data). The 10k (model v1 on the drone) run file is
# drone_10k_train.sh.
#
#   MetaL/model_training/training_run_files/drone_30k_train.sh all              train_v1 -> train_v2 -> validate -> test
#   MetaL/model_training/training_run_files/drone_30k_train.sh validate test    any list of stages, in the order given
#
# Stages
#   smoke     model v2, 20 steps on 1 shard, nothing saved: checks shapes, gradients, the validation path (~5 min, CPU)
#   train_v1  model v1 on the 30k data (train/train_model_v1_sharded.py) -> model_versions/model_v1/trained_30k/models/
#   train_v2  model v2 (train/train_model_v2.py, smoothness 0.01), scored against v1 on the same val windows
#             -> model_versions/model_v2/models/
#   validate  validation loss of both on the fixed val windows (validation/validate.py, seed 1234) -> <RES>/val_scores.json
#   test      held-out loss of both on the test_id shards (test/run_test.py, seed 4321) -> <RES>/test_scores.json
#   The settings are the ones the kept models were trained with: 15,000 steps, validation every 1,000 steps (the best
#   checkpoint on validation is kept), seed 0, pool 3 shards swapped every 250 steps, keep_episodes_tilt60_err2m.json.
#
# Safety: train_v1 / train_v2 REFUSE to overwrite an existing model (the ones the SITL / drone results were made with);
# OVERWRITE=1 to retrain in place, or V1_OUT=... / V2_OUT=... to write elsewhere.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # model_training/
export PATH=/home/dev/.conda/envs/aerialgym/bin:$PATH
CFG=robots/tarot/tarot_arm_hardware_2815g.json; DATA=datasets/drone_30k_pickdrop
V1_OUT=${V1_OUT:-model_versions/model_v1/trained_30k/models/model_main_s0_v2.pt}
V2_OUT=${V2_OUT:-model_versions/model_v2/models/model_v2_s0.pt}
RES=${RES:-model_versions}
STEPS=15000; EVAL_EVERY=1000
quiet() { grep -vE "libtinfo|[Ww]arp|Devices:|\"cpu\"|\"cuda|Kernel cache|cache/warp|Importing module|GYM_USD|INFO|np.float|Gymnasium|migration|CUDA Toolkit" || true; }

guard() {   # model path
  if [ -f "$1" ] && [ "${OVERWRITE:-0}" != 1 ]; then
    echo "REFUSING: $1 exists (a kept model). OVERWRITE=1 to retrain it in place, or set V1_OUT / V2_OUT." >&2; exit 2
  fi
}

stage_smoke() {
  python MetaL/model_training/train/train_model_v2.py --smoke --config $CFG --data $DATA 2>&1 | quiet | grep -E "smoke|val:"
}

stage_train_v1() {
  guard $V1_OUT; mkdir -p "$(dirname $V1_OUT)" "$(dirname $V1_OUT)/../train_logs"
  log="$(dirname $V1_OUT)/../train_logs/$(basename ${V1_OUT%.pt}).log"
  python MetaL/model_training/train/train_model_v1_sharded.py --config $CFG --data $DATA --steps $STEPS --eval-every $EVAL_EVERY \
      --out $V1_OUT > "$log" 2>&1
  grep -E "^done" "$log"
}

stage_train_v2() {
  guard $V2_OUT; mkdir -p "$(dirname $V2_OUT)" "$(dirname $V2_OUT)/../train_logs"
  log="$(dirname $V2_OUT)/../train_logs/$(basename ${V2_OUT%.pt}).log"
  python MetaL/model_training/train/train_model_v2.py --config $CFG --data $DATA --steps $STEPS --eval-every $EVAL_EVERY \
      --lam-smooth 0.01 --out $V2_OUT $( [ -f $V1_OUT ] && echo "--compare $V1_OUT" ) > "$log" 2>&1
  grep -E "^compare|^done" "$log"
}

stage_validate() {
  python MetaL/model_training/validation/validate.py --config $CFG --data $DATA --models $V1_OUT $V2_OUT \
      --out $RES/val_scores.json 2>&1 | quiet | grep -E "val:|val loss"
}

stage_test() {
  python MetaL/model_training/test/run_test.py --config $CFG --data $DATA --models $V1_OUT $V2_OUT \
      --out $RES/test_scores.json 2>&1 | quiet | grep -E "test:|test loss"
}

[ $# -eq 0 ] && { sed -n '2,24p' "$0"; exit 1; }
STAGES=("$@"); [ "$1" = all ] && STAGES=(train_v1 train_v2 validate test)
for st in "${STAGES[@]}"; do
  declare -F "stage_$st" >/dev/null || { echo "unknown stage: $st" >&2; exit 1; }
  echo "=== $st  ($(date +%H:%M))"
  "stage_$st"
done
echo "=== done: ${STAGES[*]}"
