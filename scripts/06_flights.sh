#!/bin/bash
# Closed loop in MuJoCo (demo/): six conditions (default figure-8, in distribution, 1.2 kg payload, 3.0 kg drone,
# 2x speed, everything out of distribution), 15 s, position RMSE from t = 2 s, a crash counts as a crash.
# Design choices were made on dev seeds 100-102; the reported flights use seeds 0-9.
#
#   scripts/06_flights.sh capacity  slides 16-17 (final model) and B1: every sweep model + the deployed one, seeds 0-9
#                                   (180 flights per config); ~1 h on 13 cores
#   scripts/06_flights.sh dev       the same on dev seeds 100-102 (what the sweep's selection rule reads)
#   scripts/06_flights.sh pi        slide 17 / demo: pi-hat in the attitude loop, deployed model (~15 min, one core)
#   scripts/06_flights.sh clip      the GUI's safety clip for the baselines, on / off (~10 min on 10 cores)
#   scripts/06_flights.sh zeroshot  slide 17's 35x: base moments from pi-hat, deployed model, val + test windows
#   scripts/06_flights.sh demo      slide 16: the 80 s six-drone flight (pick, drop, wind), headless recording
#   scripts/06_flights.sh all       capacity pi clip zeroshot demo
#
# Everything writes to $OUT (default rerun/). The final model's zero-shot numbers come from 05_sweep.sh eval.
source "$(dirname "$0")/_env.sh"

REPORTED_RUNS=""
for c in base_st4000 enc16_st4000 enc64_st7000 enc128_st8000 head32_st4000 head128_st5000 head256_st7000 both4x_st8000 \
         dc12_st4000 dc24_st4000 base_st8000 base_st16000; do
    for s in 0 1 2; do REPORTED_RUNS="$REPORTED_RUNS ${c}_s$s"; done
done
for st in 4000 8000; do for s in 0 1 2; do REPORTED_RUNS="$REPORTED_RUNS base_st${st}_s${s}_d2x"; done; done

stage_capacity() {
    # shellcheck disable=SC2086
    run $PY demo/eval_capacity_flight.py --seeds 0 1 2 3 4 5 6 7 8 9 --tag reported --deployed --runs $REPORTED_RUNS \
        --jobs "$JOBS" --out $OUT/capacity_sweep
}
stage_dev()  { run $PY demo/eval_capacity_flight.py --seeds 100 101 102 --tag dev --deployed --jobs "$JOBS" --out $OUT/capacity_sweep; }
stage_pi()   { run $PY demo/eval_pi_attitude.py --out $OUT/pi_attitude; }
stage_clip() { run $PY demo/eval_safety_clip.py --out $OUT/safety_clip --jobs "$JOBS"; }
stage_zeroshot() {
    local split
    for split in test_id val; do
        run $PY MetaL/model_training/benchmark/zero_shot_moments.py --split $split --data datasets/oracle_pickdrop \
            --model results/oracle_demo/model_v2_oracle_s0.pt --out $OUT/zero_shot_moments --viz-live demo
    done
}
stage_demo() { run $PY demo/live_demo.py record --duration 80 --out $OUT/demo6.npz; }

main capacity pi clip zeroshot demo -- "$@"
