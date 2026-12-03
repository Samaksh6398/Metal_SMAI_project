#!/bin/bash
# Train Meta-L v2 (base config: encoder 32, rigid-body head 64, latent 6; 29,705 weights) on datasets/oracle_pickdrop.
#
#   scripts/02_train.sh final      slide 13: 16,000 steps, training seeds 0, 1, 2 (~70 min each, 3 in parallel)
#                                  -> $OUT/capacity_sweep/base_st16000_s{0,1,2}/   (shipped: models/capacity_sweep/)
#   scripts/02_train.sh deployed   slides 16-18 live demo: 4,000 steps, seed 0 (~20 min)
#                                  -> $OUT/oracle_demo/model_v2_oracle_s0.pt       (shipped: results/oracle_demo/)
#   scripts/02_train.sh all        both
#
# Writes to $OUT (default rerun/), never over the shipped checkpoints. The kept checkpoint is the one with the lowest
# validation loss. Retraining a seed reproduced the deployed model's flights to 0.02 % (base_st4000_s0 vs deployed).
source "$(dirname "$0")/_env.sh"

stage_final() {
    SWEEP_OUT=$OUT/capacity_sweep run $PY MetaL/model_training/benchmark/capacity_sweep.py train \
        --groups steps --steps-budgets 16000 --jobs 3
}

stage_deployed() {
    mkdir -p $OUT/oracle_demo
    run $PY MetaL/model_training/train/train_model_v2.py --config robots/oracle.json --data datasets/oracle_pickdrop \
        --steps 4000 --eval-every 500 --lam-smooth 0.01 --seed 0 --out $OUT/oracle_demo/model_v2_oracle_s0.pt
}

main final deployed -- "$@"
