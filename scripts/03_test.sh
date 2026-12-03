#!/bin/bash
# Held-out test loss of the shipped models on the 200 fixed test windows (128 unseen drones, seed 4321): the number
# that is never used for any choice.
#
#   scripts/03_test.sh deployed    the live-demo model; must equal results/oracle_demo/test_scores.json   (~1 min)
#   scripts/03_test.sh final       slide 13: the three 16,000-step models (0.0161 mean)                  (~2 min)
#   scripts/03_test.sh all         both
#
# Writes $OUT/test_scores_<stage>.json. tests/check_repro.py compares them with the shipped numbers.
source "$(dirname "$0")/_env.sh"

test_models() {
    run $PY MetaL/model_training/test/run_test.py --config robots/oracle.json --data datasets/oracle_pickdrop \
        --out "$1" --models "${@:2}"
}

stage_deployed() { test_models $OUT/test_scores_deployed.json results/oracle_demo/model_v2_oracle_s0.pt; }
stage_final()    { test_models $OUT/test_scores_final.json models/capacity_sweep/base_st16000_s{0,1,2}/model.pt; }

main deployed final -- "$@"
