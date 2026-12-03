#!/bin/bash
# Slides 8-9: the simulated drones, flown in the analytical oracle (AM_oracle/) with pick-and-drop and wind.
#
#   scripts/01_data.sh base    datasets/oracle_pickdrop: 600 train / 100 val / 200 test drones x 30 s at 100 Hz
#                              (seeds 9000 + shard), ~1.2 GB, ~20 min on 2 threads
#   scripts/01_data.sh more    datasets/oracle_pickdrop_1200: 600 more training drones (seeds 9002, 9003) for the
#                              "more data" control of the capacity sweep (B1); val / test are links to base. +0.8 GB
#   scripts/01_data.sh all     both
#
# Shards that already exist are kept; delete one to rebuild it.
source "$(dirname "$0")/_env.sh"

DATA=oracle_data.py
stage_base() {
    run $PY MetaL/model_training/benchmark/$DATA --oracle-root AM_oracle --config robots/oracle.json \
        --out datasets/oracle_pickdrop --train 2x300 --val 1x100 --test 1x200 --duration 30
}

stage_more() {
    local B=datasets/oracle_pickdrop M=datasets/oracle_pickdrop_1200 f
    [ -f $B/train/train_01.npz ] || { echo "run '01_data.sh base' first" >&2; exit 1; }
    mkdir -p $M/train
    ln -sfn ../oracle_pickdrop/val $M/val
    ln -sfn ../oracle_pickdrop/test_id $M/test_id
    for f in train_00 train_00_payload train_01 train_01_payload; do
        ln -sfn ../../oracle_pickdrop/train/$f.npz $M/train/$f.npz
    done
    run $PY MetaL/model_training/benchmark/$DATA --oracle-root AM_oracle --config robots/oracle.json \
        --out $M --train 4x300 --val 1x100 --test 1x200 --duration 30
}

main base more -- "$@"
