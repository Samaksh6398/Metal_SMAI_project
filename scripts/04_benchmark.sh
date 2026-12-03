#!/bin/bash
# Slide 15: Meta-L v2 against the ML baselines (nominal physics, ridge, MLP 2x160, MLP + last-layer refit), same 27
# inputs, same test windows. The baselines are trained here (1 M samples from the 2 training shards, settings chosen on
# validation), so each run takes ~4 min. Every run checks its Meta-L number against test/run_test.py (parity line).
#
#   scripts/04_benchmark.sh final  the three 16,000-step models -> $OUT/benchmark_final_16k/s{0,1,2}/
#                                  (shipped: results/benchmark_final_16k/, re-run on 2 Dec 2026 for this repo)
#   scripts/04_benchmark.sh demo   the deployed 4,000-step model -> $OUT/oracle_demo/   (shipped: results/oracle_demo/,
#                                  whose baselines.pt the live demo flies; this never overwrites it)
#   scripts/04_benchmark.sh all    both
#
# analysis/final_benchmark.py turns the three final runs into the slide's numbers.
source "$(dirname "$0")/_env.sh"

bench() {   # bench <model.pt> <out dir> <name>
    mkdir -p "$2"
    run $PY MetaL/model_training/benchmark/run_benchmark.py --config robots/oracle.json --data datasets/oracle_pickdrop \
        --model "$1" --out "$2" --name "$3" --train-shards 2 --n-per-shard 500000 --mlp-epochs 40 --stream-episodes 0 \
        > "$2/benchmark.log" 2>&1
    tail -n 6 "$2/benchmark.log"
}

stage_final() {
    local s pids=()
    for s in 0 1 2; do
        bench models/capacity_sweep/base_st16000_s$s/model.pt $OUT/benchmark_final_16k/s$s final_16k_s$s & pids+=($!)
    done
    for s in "${pids[@]}"; do wait "$s"; done
}

stage_demo() { bench results/oracle_demo/model_v2_oracle_s0.pt $OUT/oracle_demo oracle_demo; }

main final demo -- "$@"
