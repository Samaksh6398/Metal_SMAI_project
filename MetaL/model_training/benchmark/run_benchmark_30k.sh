#!/bin/bash
# The benchmark on the Aerial Gym 30k pick-and-drop data, on the workstation (where datasets/ and model_versions/ are).
# Run from model_training/:
#   MetaL/model_training/benchmark/run_benchmark_30k.sh            -> $VIZ/results/drone_30k/ (+ video, figures)
# Then copy $VIZ/results/drone_30k/ to MetaL_benchmark_viz/results/ on your PC and run `streamlit run app.py` there.
set -euo pipefail
cd "$(dirname "$0")/../../.."   # model_training/
export PATH=/home/dev/.conda/envs/aerialgym/bin:$PATH
CFG=robots/tarot/tarot_arm_hardware_2815g.json; DATA=datasets/drone_30k_pickdrop
MODEL=${MODEL:-model_versions/model_v2/models/model_v2_s0.pt}
VIZ=${VIZ:-../MetaL_benchmark_viz}; RES=${RES:-$VIZ/results/drone_30k}
python MetaL/model_training/benchmark/run_benchmark.py --config $CFG --data $DATA --model $MODEL --out $RES --name drone_30k \
    --train-shards 6 --n-per-shard 400000 --mlp-epochs 40 --test-windows 200 --stream-shards 1 --stream-episodes 300
if [ -f $VIZ/make_video.py ]; then
  (cd $VIZ && python make_video.py --run results/drone_30k --out videos/drone_30k_comparison.mp4 \
     && python make_figures.py --run results/drone_30k --out figures/drone_30k)
fi
