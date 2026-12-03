# Meta-L of residual dynamics

Course project for *Statistical Methods in AI* (final evaluation, 1 Dec 2026). Slides:
[docs/Meta-L_Final_Evaluation.pdf](docs/Meta-L_Final_Evaluation.pdf).

**Meta-L** predicts the force an aerial manipulator (a quadrotor carrying a 2-joint arm) feels but its textbook rigid-body
model misses: wrong masses, a picked-up payload, drag, wind. It is a regression that is linear in 38 physical
parameters θ:

```
H = τ − M̄·q̈  ≈  Ĥ(x) = Y_rb(x)·π(θ) + Y_d(x)·k(c, θ)
```

The features Y come from the robot's equations of motion. A small causal transformer reads the last 0.25 s of flight
and sets a prior over θ. In flight, θ is re-fitted every 0.1 s on the last 1 s of data by a ridge regression shrunk
toward that prior. Training is meta-learning: the gradient flows through that closed-form fit, so the prior is learned
to be a good starting point for it. The controller adds Ĥ to its command.

Every number on the slides is traced to the file that holds it in **[CLAIMS.md](CLAIMS.md)**, including the ones that do
not match.

## What is where

| Path | What | Slides |
|---|---|---|
| `MetaL/` | the model package: rigid-body regressor (`rb.py`), v1 (`model.py`) and v2 (`model_rbc.py`), estimator, filters, controller; data collection, training, validation, test, benchmark. Details: [MetaL/README.md](MetaL/README.md) | 5, 10–12, B4–B10 |
| `AM_oracle/` | the analytical simulator that generates the training data (a slice of the original `AM_oracle` package) | 8–9 |
| `robots/oracle.json` | the robot: masses, geometry, inertias, gains (equal to `RobotConfig()`) | all |
| `demo/` | MuJoCo closed loop: the OOD lab (Qt app and fallback), the six-drone demo, flight evaluations. Details: [demo/README.md](demo/README.md) | 16–18 |
| `analysis/` | reports from result files only: slide 15 (`final_benchmark.py`), capacity sweep (`capacity_report.py`), Streamlit dashboard (`app.py`), figures and video | 14–15, B1 |
| `models/capacity_sweep/` | the 57 trained models of the capacity sweep (final checkpoint, scores, training log); `base_st16000_s{0,1,2}` is the final model | 13–17, B1 |
| `results/` | evidence: `oracle_demo/` (the deployed 4,000-step model and its baselines, flown in the demo), `benchmark_final_16k/`, `capacity_sweep/`, `pi_attitude/`, `safety_clip/`, `zero_shot_moments/`, `aerialgym_30k/` | 13–17, B1–B2 |
| `figures/`, `videos/` | figures and recordings made from `results/` | |
| `data/real_flight/` | one real flight log (4 Nov 2025), probably the one behind B9; its analysis is not included | B9 |
| `scripts/` | one script per stage, `01_data` → `07_report` (below) | |
| `docs/` | the slides, and the development notes of the OOD lab | |

## Setup

Linux, Python 3.10, CPU only. About 3 GB for the environment.

```bash
sudo apt install libxcb-cursor0 libegl1 libosmesa6 fonts-noto-core ffmpeg   # Qt windows, offscreen MuJoCo, UI font
conda env create -f environment.yml                                         # creates the env "metal_viz"
conda activate metal_viz
python demo/check_mujoco.py                                                 # must end with "ok: True"
```

`environment.yml` installs `requirements.txt` (dashboard, figures) and `demo/requirements.txt` (MuJoCo, torch, Qt).
PySide6 is pinned to 6.9.3: 6.12 with pyqtgraph 0.14 aborts in `PlotCurveItem.paint`.

## Run the demo

```bash
python demo/ood_lab_qt.py                    # the OOD lab: audience view on a projector, console on the laptop
python demo/ood_lab_qt.py --layout single    # one window
python demo/live_demo.py play demo/runs/demo6.npz --loop   # replay of the 80 s flight on slide 16
streamlit run analysis/app.py                # the benchmark dashboard (http://localhost:8501)
```

Keys, scenes and the evidence behind each scene: [demo/README.md](demo/README.md).

## Reproduce the Results

Every script runs from the repo root, prints its stages when called without arguments, and writes to `rerun/` (set
`OUT=...` to change it). Nothing writes over `results/` or `models/`, which hold what the slides used. Times are for
the 16-core development PC.

| Script | Slides | What | Time |
|---|---|---|---|
| `scripts/01_data.sh base` | 8–9 | 600 / 100 / 200 simulated drones → `datasets/oracle_pickdrop` (1.2 GB) | ~20 min |
| `scripts/01_data.sh more` | B1 | 600 more training drones → `datasets/oracle_pickdrop_1200` | ~10 min |
| `scripts/02_train.sh final` | 13 | the final model: 16,000 steps, 3 training seeds | ~70 min |
| `scripts/02_train.sh deployed` | 16–18 | the demo model: 4,000 steps, seed 0 | ~20 min |
| `scripts/03_test.sh all` | 13 | test loss of the shipped models on the 200 test windows | 1 min |
| `scripts/04_benchmark.sh final` | 15 | Meta-L vs nominal, ridge, MLP, MLP + refit, for the 3 final models | ~5 min |
| `scripts/05_sweep.sh all` | 14, B1 | the capacity sweep: 57 runs + offline scores | a night |
| `scripts/06_flights.sh capacity` | 16–17, B1 | closed loop of every sweep model, 6 conditions × seeds 0–9 | ~1 h |
| `scripts/06_flights.sh pi clip zeroshot demo` | 16–17 | π̂ in the attitude loop, safety clip, zero-shot base moments, the 80 s flight | ~30 min |
| `scripts/07_report.sh all` | 14–15, B1 | slide 15 numbers, capacity tables and figures, then `tests/check_repro.py` | 1 min |

Steps 03–07 need only the datasets (01), because the trained models are in the repo. A quick check of a fresh clone:
`scripts/01_data.sh base && scripts/03_test.sh all && scripts/07_report.sh check`.



## Conventions

- State `x = [p (3, world), v (3, world), q (4, wxyz body→world), ω (3, body), a (2), ȧ (2)]`; command
  `u = [T, M_b (3), τ₁, τ₂]`; model rows `χ = [x, y, z, a₁, a₂]` (5 rows: labels, regressors and Ĥ).
- Decisions were made on validation windows (seed 1234) and dev flight seeds (100–102); test windows (seed 4321) and
  flight seeds 0–9 are read only for reporting.
- The unit of analysis is the drone: windows of one drone share its physics, so confidence intervals bootstrap over
  drones and paired tests use per-drone means.
