# benchmark/: Meta-L v2 vs standard machine-learning baselines

These are new files only; nothing else in `MetaL/` was changed. Every command runs from the repo root (the folder that holds `MetaL/` and `_common.py`).

| File | Role |
|---|---|
| `baselines.py` | The baselines: 0 nominal physics, 1 ridge regression, 2 MLP 2×160, 5 MLP + last-layer refit on the support |
| `run_benchmark.py` | Trains the baselines (settings chosen on val), loads Meta-L v2, then scores everything. Covers the fixed test windows (parity-checked against `test/run_test.py`), the support-length curve, payload and wind bins, streaming over whole flights, and episode-level statistics. Writes `summary.json`, `per_window.csv`, `streams.npz` and `baselines.pt` |
| `oracle_data.py` | Collects AM_oracle pick-and-drop flights in the `drone_30k_pickdrop` shard format |
| `capacity_sweep.py`, `capacity_eval.py` | The capacity sweep (slide 14, B1): trains every config × seed, then scores train / val / test offline |
| `zero_shot_moments.py` | Base moments predicted from π̂ without training on them (slide 17) |
| `run_benchmark_30k.sh` | The same benchmark on the Aerial Gym 30k data, run on the workstation |

The oracle pipeline (data → train → test → benchmark) is `scripts/01`–`04` in the repo root. The visualizer (Streamlit app, video, figures) is in `analysis/`; see the repo README.
