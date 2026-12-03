#!/bin/bash
# Tables and figures, computed only from the result files in results/ (no training, no flights).
#
#   scripts/07_report.sh benchmark   slide 15: the numbers of the 16k benchmark (mean of 3 seeds, ratios, payload bins)
#   scripts/07_report.sh capacity    slide 14 / B1: capacity-sweep tables, 95 % CIs, the selection rule, figures/capacity_sweep/
#   scripts/07_report.sh figures     the benchmark figures and comparison video of the demo run -> $OUT/figures, $OUT/videos
#   scripts/07_report.sh check       compare what scripts 03-06 wrote to $OUT with the shipped numbers
#   scripts/07_report.sh all         benchmark capacity check
source "$(dirname "$0")/_env.sh"

stage_benchmark() { run $PY analysis/final_benchmark.py --runs results/benchmark_final_16k/s0 results/benchmark_final_16k/s1 results/benchmark_final_16k/s2; }
stage_capacity()  { run $PY analysis/capacity_report.py; }
stage_figures()   {
    run $PY analysis/make_figures.py --run results/oracle_demo --out $OUT/figures/oracle_demo
    run $PY analysis/make_video.py --run results/oracle_demo --out $OUT/videos/oracle_comparison.mp4
}
stage_check()     { run $PY tests/check_repro.py --rerun $OUT; }

main benchmark capacity check -- "$@"
