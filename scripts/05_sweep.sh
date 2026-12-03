#!/bin/bash
# Slide 14 and backup B1: the capacity sweep (57 runs = 19 configs x training seeds 0, 1, 2), 30 Nov 2026.
#
#   scripts/05_sweep.sh list      the runs and their step budgets
#   scripts/05_sweep.sh train     every run: widths (main), the same configs at 4,000 steps (same), base at 8,000 and
#                                 16,000 steps (steps), base on 1,200 drones at 4,000 and 8,000 steps (data2x).
#                                 About a night on 16 cores; needs datasets/oracle_pickdrop_1200 (01_data.sh more)
#   scripts/05_sweep.sh eval      offline train / val / test scores and the zero-shot moments of every run
#   scripts/05_sweep.sh all       train + eval
#
# Trains into $OUT/capacity_sweep/ (the shipped 57 checkpoints are in models/capacity_sweep/); runs already trained
# or scored are skipped. Closed-loop flights of the sweep: 06_flights.sh capacity. Tables + figures: 07_report.sh.
# The selection rule was written before any result was read (results/capacity_sweep/capacity_sweep.json, "selection").
source "$(dirname "$0")/_env.sh"

SWEEP=$OUT/capacity_sweep
sweep() { SWEEP_OUT=$SWEEP run $PY MetaL/model_training/benchmark/capacity_sweep.py "$@"; }

stage_list()  { sweep list --groups main same steps data2x --steps-budgets 8000 16000 --data2x-steps 4000 8000; }
stage_train() {
    sweep train --groups main same steps --steps-budgets 8000 16000 --jobs "$JOBS"
    sweep train --groups data2x --data2x-steps 4000 8000 --jobs "$JOBS"
}
stage_eval()  {
    run $PY MetaL/model_training/benchmark/capacity_eval.py --sweep $SWEEP --out $SWEEP/offline --jobs "$JOBS"
}

main train eval -- "$@"
