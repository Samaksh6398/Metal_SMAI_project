<h1 align="center">Meta-L</h1>

<p align="center">
  <b>Meta-learned residual dynamics for aerial manipulators</b><br>
  A 30k-weight model that learns the forces a drone's textbook physics misses, adapts to a new airframe from
  one second of flight, and runs in the control loop of a real quadrotor.
</p>

<p align="center">
  <img alt="Python 3.10" src="https://img.shields.io/badge/python-3.10-3776AB?logo=python&logoColor=white">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-CPU-EE4C2C?logo=pytorch&logoColor=white">
  <img alt="MuJoCo" src="https://img.shields.io/badge/simulation-MuJoCo-0b7285">
  <img alt="Hardware" src="https://img.shields.io/badge/hardware-Tarot%20quadrotor%20%2B%202--joint%20arm-555555">
</p>

<p align="center">
  <img src="docs/assets/hardware_side_by_side.gif" width="886"
       alt="Real Tarot quadrotor with a 2-joint arm flying a figure-eight and releasing a 30 g bottle. Left: PX4's built-in controller, blade RMSE about 65 mm. Right: ASMC + Meta-L, about 13 mm.">
</p>
<p align="center"><sub>
  Real flight, 1 Dec 2026 (4× speed): a figure-eight with the arm swinging, a 30 g bottle released mid-flight.
  <b>Left:</b> PX4's built-in position controller. <b>Right:</b> adaptive sliding-mode control (ASMC) + Meta-L v2.<br>
  The panels under each video are the recording's own overlay: flight phase, running blade RMSE, tracking error per axis.
</sub></p>

## Results at a glance

| | Meta-L | Compared with |
|---|---|---|
| **Real hardware**, 30 g release mid-flight | **12.7 mm** blade-tracking RMSE | 66.4 mm with PX4's built-in controller: **5.2× lower** |
| **Offline**, 128 unseen simulated drones | test loss **0.0161**, within 7.4 % of the true-parameter floor (0.0150) | 0.0410 for the best ML baseline (MLP + refit): **2.54× lower**, p ≤ 2.7 × 10⁻¹² |
| **Payload robustness** | loss changes **1.2×** from no payload to 0.4–0.8 kg | 1.9× to 9.4× for every baseline |
| **Closed loop**, 180 MuJoCo flights | **0 crashes**; 9.85 cm median RMSE on a 3 kg airframe | 55.89 cm with nominal physics: **5.7× lower** |
| **Footprint** | **29,705 weights**; adapts with one 38 × 38 linear solve every 0.1 s | the same size as the MLP baselines (31,045) |

The hardware row is one two-lap flight per setup, after tuning, and the two setups use different controllers. It shows
the whole system working on a real drone. The size of Meta-L's own effect comes from the simulated results below.

Course project for *Statistical Methods in AI*, final evaluation (1 Dec 2026):
[slides](docs/Meta-L_Final_Evaluation.pdf). Every number on the slides is traced to the file that holds it in
**[CLAIMS.md](CLAIMS.md)**, including the ones that do not match.

## How it works

An aerial manipulator (a quadrotor carrying a 2-joint arm) feels forces its rigid-body model misses: wrong masses, a
picked-up payload, drag, wind. Meta-L predicts that residual as a regression that is **linear in 38 physical
parameters θ**:

```math
H = \tau - \bar M\,\ddot q \;\approx\; \hat H(x) = Y_{rb}(x)\,\pi(\theta) + Y_d(x)\,k(c, \theta)
```

```mermaid
flowchart LR
    A["last 0.25 s of flight<br/>25 × 27 signals"] --> B["causal transformer<br/>encoder"]
    B --> C["prior over θ<br/>38 physical parameters"]
    D["last 1 s of flight"] --> E["ridge solve shrunk to the prior<br/>38 × 38, every 0.1 s"]
    C --> E
    E --> F["predicted residual Ĥ"]
    F --> G["controller adds Ĥ<br/>to its command"]
```

- **Physics-shaped features.** The regressors Y come from the robot's equations of motion, so a new drone is one
  small linear solve away, and the fitted parameters keep a physical meaning.
- **Learned prior.** A small causal transformer reads the last 0.25 s of flight and sets a prior over θ. One second of
  data is too little to pin down 38 parameters alone; the prior makes the solve well-posed.
- **Meta-learning.** Training backpropagates through the closed-form ridge fit, so the prior is learned to be a good
  starting point for exactly the adaptation used in flight.

## Results

### Real hardware

<p align="center"><img src="docs/assets/hardware_tracking.jpg" width="760" alt="Odometry analysis of the two hardware flights: top view, side view, tracking-error bars and error over time; Meta-L in blue, PX4 in red"></p>

Odometry analysis of the two flights in the GIF (blue: ASMC + Meta-L, run 3; red: PX4's built-in controller). Over
the blade trajectory: total RMSE 12.7 vs 66.4 mm, steady offset 8 vs 40 mm, moving part 10 vs 53 mm.

- The drone ran a v2 checkpoint trained for 15,000 steps on 30,000 simulated Tarot drones (Aerial Gym, seed 0).
- The running value in the GIF's overlay ends at 12.5 and 65.6 mm; the figures above are from the odometry analysis.
- Not in this repo: the flight logs and the onboard checkpoint. The evidence is the two recordings in `videos/` and
  this plot.

### Offline: predicting the residual of unseen drones

Trained on 600 simulated drones with random masses, inertias, drag, motor lag, payloads of 0–0.8 kg picked up
mid-flight, and wind. Tested on 200 windows from 128 drones never seen in training, each with 1 s of support data.
Meta-L is the mean of 3 training seeds (its interval spans all three); the baselines are from the seed-0 run.
95 % confidence intervals bootstrap over drones.

| Method | Weights | Test loss [95 % CI] | Meta-L better on |
|---|---:|---|---:|
| True-parameter floor | – | 0.0150 [0.014, 0.016] | – |
| **Meta-L v2 (ours)** | 29,705 | **0.0161** [0.015, 0.018] | – |
| MLP + last-layer refit | 31,045 | 0.0410 [0.035, 0.048] | 93–95 of 128 drones |
| MLP (2 × 160) | 31,045 | 0.1943 [0.151, 0.257] | 120 of 128 |
| Ridge | 140 | 0.5629 [0.434, 0.710] | 126 of 128 |
| Nominal physics | 0 | 1.2406 [1.020, 1.508] | 128 of 128 |

<p align="center"><img src="docs/assets/offline_by_payload.png" width="620" alt="Test loss by payload carried: Meta-L stays flat near 0.015 while every baseline grows with payload"></p>

Every baseline gets worse as the payload grows; Meta-L does not (in brackets: worst bin / best bin). Source:
`results/benchmark_final_16k/`, summarised in [report.txt](results/benchmark_final_16k/report.txt).

### Closed loop: flying with the prediction

<p align="center"><img src="docs/assets/closed_loop.png" width="860" alt="(a) median tracking RMSE in six flight conditions for nominal physics, Meta-L and Meta-L with the attitude prior; (b) crash counts by payload for each method"></p>

MuJoCo simulation with sensor noise. The controller is the same adaptive sliding-mode controller in every flight;
only the residual correction changes.

**(a) The final model, 180 flights** (3 training seeds × 10 flight seeds × 6 conditions), no crashes. Median
tracking RMSE in cm:

| Condition | Nominal physics | Meta-L v2 | Meta-L + π̂ attitude |
|---|---:|---:|---:|
| Default figure-eight | 3.01 | 2.92 | 2.85 |
| In distribution (0.3 kg payload) | 13.91 | 3.61 | 2.79 |
| Heavy payload, 1.2 kg | 62.74 | 33.44 | **11.19** |
| Heavy drone, 3.0 kg | 55.89 | **9.85** | 8.94 |
| Twice as fast | 16.28 | 6.62 | 6.20 |
| Everything out of distribution | 105.41 | 41.60 | **24.16** |

*Meta-L + π̂ attitude* also hands the fitted physical parameters to the attitude loop, which otherwise assumes a
0.15 kg payload. The parameters are physical enough to reuse: at 1.2 kg, 1.5× the heaviest training load, the error
drops from 33.4 to 11.2 cm, in 10 of 10 flight seeds. Source: `results/capacity_sweep/flight_reported.json`.

**(b) Accurate offline is not the same as safe in the loop.** With the 4,000-step demo model and ten flights per
payload, the ridge baseline crashed in all 40 flights, the MLP in 3 to 8 of 10, and the MLP + refit in all 10 at
1.2 kg. Meta-L, like nominal physics, never crashed. Source: `results/pi_attitude/pi_attitude_eval.json`.

<details>
<summary><b>Training and model size</b></summary>
<br>
<p align="center"><img src="docs/assets/training_capacity.png" width="860" alt="(a) v1 vs v2 training curves on 30k Aerial Gym drones; (b) test loss against training steps for four model sizes"></p>

(a) On 30,000 Aerial Gym drones, v2 reaches a test loss of 0.0345 against 0.1290 for v1 (one seed each).
(b) Capacity sweep, 57 runs: training longer helps the 30k-weight model (0.0235 at 4,000 steps, 0.0161 at 16,000);
9.5–12× more weights does not (0.0170 against 0.0168 at 8,000 steps). Source: `results/capacity_sweep/`, `results/aerialgym_30k/`.
</details>

## Repository layout

| Path | What | Slides |
|---|---|---|
| `MetaL/` | the model package: rigid-body regressor (`rb.py`), v1 (`model.py`) and v2 (`model_rbc.py`), estimator, filters, controller; data collection, training, validation, test, benchmark. Details: [MetaL/README.md](MetaL/README.md) | 5, 10–12, B4–B10 |
| `AM_oracle/` | the analytical simulator that generates the training data (a slice of the original `AM_oracle` package) | 8–9 |
| `robots/oracle.json` | the robot: masses, geometry, inertias, gains (equal to `RobotConfig()`) | all |
| `demo/` | MuJoCo closed loop: the OOD lab (Qt app and fallback), the six-drone demo, flight evaluations. Details: [demo/README.md](demo/README.md) | 16–18 |
| `analysis/` | reports from result files only: slide 15 (`final_benchmark.py`), capacity sweep (`capacity_report.py`), Streamlit dashboard (`app.py`), figures, videos, and this README's GIF (`make_hardware_gif.py`) | 14–15, B1 |
| `models/capacity_sweep/` | the 57 trained models of the capacity sweep (final checkpoint, scores, training log); `base_st16000_s{0,1,2}` is the final model | 13–17, B1 |
| `results/` | evidence: `oracle_demo/` (the deployed 4,000-step model and its baselines, flown in the demo), `benchmark_final_16k/`, `capacity_sweep/`, `pi_attitude/`, `safety_clip/`, `zero_shot_moments/`, `aerialgym_30k/` | 13–17, B1–B2 |
| `figures/`, `videos/` | figures and recordings made from `results/`; the two hardware flights (`With_model.mp4`, `Without_model.mp4`) | |
| `data/real_flight/` | one real flight log (4 Nov 2025), probably the one behind B9; its analysis is not included | B9 |
| `scripts/` | one script per stage, `01_data` → `07_report` (below) | |
| `docs/` | the slides, the development notes of the OOD lab, and the images of this README (`assets/`) | |

## Getting started

Linux, Python 3.10, CPU only. About 3 GB for the environment.

```bash
sudo apt install libxcb-cursor0 libegl1 libosmesa6 fonts-noto-core ffmpeg   # Qt windows, offscreen MuJoCo, UI font
conda env create -f environment.yml                                         # creates the env "metal_viz"
conda activate metal_viz
python demo/check_mujoco.py                                                 # must end with "ok: True"
```

`environment.yml` installs `requirements.txt` (dashboard, figures) and `demo/requirements.txt` (MuJoCo, torch, Qt).
PySide6 is pinned to 6.9.3: 6.12 with pyqtgraph 0.14 aborts in `PlotCurveItem.paint`.

### Run the demo

```bash
python demo/ood_lab_qt.py                    # the OOD lab: audience view on a projector, console on the laptop
python demo/ood_lab_qt.py --layout single    # one window
python demo/live_demo.py play demo/runs/demo6.npz --loop   # replay of the 80 s flight on slide 16
streamlit run analysis/app.py                # the benchmark dashboard (http://localhost:8501)
```

Keys, scenes and the evidence behind each scene: [demo/README.md](demo/README.md).

## Reproduce the results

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
| `scripts/07_report.sh benchmark capacity` | 14–15, B1 | slide 15 numbers, capacity tables and figures | 1 min |
| `python analysis/make_hardware_gif.py` | | the GIF at the top of this page, from `videos/` | 10 s |

Steps 03–07 need only the datasets (01), because the trained models are in the repo. A quick check of a fresh clone:
`scripts/01_data.sh base && scripts/03_test.sh all && scripts/07_report.sh benchmark capacity`.

## Conventions

- State `x = [p (3, world), v (3, world), q (4, wxyz body→world), ω (3, body), a (2), ȧ (2)]`; command
  `u = [T, M_b (3), τ₁, τ₂]`; model rows `χ = [x, y, z, a₁, a₂]` (5 rows: labels, regressors and Ĥ).
- Decisions were made on validation windows (seed 1234) and dev flight seeds (100–102); test windows (seed 4321) and
  flight seeds 0–9 are read only for reporting.
- The unit of analysis is the drone: windows of one drone share its physics, so confidence intervals bootstrap over
  drones and paired tests use per-drone means.
