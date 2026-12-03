# Claims: every number on the slides, traced to a file

Slides: [docs/Meta-L_Final_Evaluation.pdf](docs/Meta-L_Final_Evaluation.pdf), main slides 1–20 and backup B1–B20.
Each number below was read back from the file named, on 2 Dec 2026, not copied from the slides.

| Status | Meaning |
|---|---|
| **traced** | the slide's value equals the file's value at the slide's rounding |
| **corrected** | a file backs the claim, but the slide's number or wording differs from it; the file's value is given |
| **code** | a design fact (size, rate, shape) checked in the code or in the dataset's array shapes, not a measured result |
| **not traced** | no file or script in this repo produces it; the reason is given |

Paths: `results/` and `models/` are in this repo; `datasets/` is rebuilt by `scripts/01_data.sh`.

## Problems found while tracing

1. **Slide 14, 16,000-step column for 281k and 349k weights (0.0169, 0.0169): not traced.** No such runs exist. The
   sweep trained these sizes for at most 8,000 steps (0.0170 both, which the slide also shows). The lowest test loss
   anywhere on their training curves is 0.01699.
2. **Slide 15, MLP + last-layer refit bar (0.0401): corrected to 0.0410.** 0.0401 comes from the baselines trained in
   the 4,000-step demo run (`results/oracle_demo`). The slide compares them with the 16,000-step model. The benchmark of
   the 16,000-step models (`results/benchmark_final_16k`, run on 2 Dec 2026 for this repo) retrains the baselines and
   gets 0.0410. The headline holds: 2.54× lower (slide: 2.5×), 61 % less (slide: 60 %), within 7.4 % of the floor
   (slide: 8 %).
3. **Slide 15, "the baselines grow 2–4×" with payload: corrected.** True for the MLP (4.2×) and the MLP + refit (1.9×);
   ridge grows 8.6× and nominal physics 9.4×.
4. **Slide 16, "crashed at" has no times: corrected.** The 80 s recording gives Ridge 3.6 s, MLP 28.5 s,
   MLP + refit 48.6 s.
5. **Slide 16, "Final 16,000-step model: 5 % lower error": corrected.** 5 % (ratio 0.951, 95 % CI 0.948–0.953) is the
   **Meta-L + π̂** drone. The Meta-L v2 drone, the one in the slide's bar chart, is 1.5 % lower (0.985).
6. **Slide 17, "even the true force model drifts 30 cm at 1.2 kg": not traced.** No result file. It is a development
   observation recorded in [docs/OOD_LAB_CONTEXT.md](docs/OOD_LAB_CONTEXT.md) (§3, §9).
7. **Slide 20, p = 8 × 10⁻¹²: not traced.** No file has it. The 16,000-step benchmark gives p = 2.4–2.7 × 10⁻¹²
   (Meta-L vs MLP + refit, Wilcoxon on per-drone means, per training seed); the 4,000-step demo run gives 1.2 × 10⁻⁴.
8. **Slides 7 and 9, the force a pick adds (2.9 N, ≈ 2.5 N): not traced.** The two slides disagree, and the figure
   scripts are not in this repo. Episode 14's pick is 0.297 kg, whose weight is 2.9 N.
9. **B5 last row (29.6 cm, 5.1 cm): not traced.** One development flight, recorded in `demo/README.md` and the context
   doc only.
10. **B9 and B11–B20 (real flight, v1 mid-term): not traced.** The analysis behind B9 (r = 0.97) and the v1
    Aerial Gym / Gazebo / PX4 evidence are not on the PC this repo was built from. The flight log is likely
    `data/real_flight/manip_info.csv` (4 Nov 2025); its analysis script is missing.

## Main slides

### 1–4 · The problem

| Claim | Status | Source |
|---|---|---|
| q = position (3), attitude (3), arm angles (2) | code | `MetaL/rb.py` (8 generalised coordinates; model rows `SEL = [0, 1, 2, 6, 7]`) |

### 5 · The label

| Claim | Status | Source |
|---|---|---|
| H = τ − M̄ q̈; 3 forces + 2 arm torques | code | `MetaL/measurement.py` (`MeasurementLayer`), dataset key `H_meas` (…, 5) |
| linear in 27 body numbers | code | `MetaL/rb.py` (`P = 27`) |
| linear in 10 drag numbers | code | `MetaL/model.py` (`Yd`, 5 × 10) |
| 27 measured signals, 100 Hz | code | `MetaL/model_rbc.py` (27-input encoder); `robots/oracle.json` dt = 0.01 s |

### 6–7 · Hidden variables

| Claim | Status | Source |
|---|---|---|
| 2.9 N ≈ 11 % of hover thrust | not traced | the figure script is not in this repo. The ratio is consistent: hover = 2.72 kg × 9.81 = 26.7 N, and 2.9 / 26.7 = 10.9 % (`robots/oracle.json` `m_urdf`) |

### 8 · 900 simulated drones

| Claim | Status | Source: `datasets/oracle_pickdrop/collection_info.json` (copy: `results/oracle_demo/collection_info.json`) |
|---|---|---|
| base mass 1.87–2.53 kg | traced | `base_mass` 0.85–1.15 × 2.2 kg |
| link masses, inertia × 0.8–1.2 | traced | `link_mass`, `base_inertia` 0.8–1.2 |
| drag × 0.5–1.5 | traced | `lin_drag`, `quad_drag` 0.5–1.5 |
| motor lag 20–60 ms | traced | `motor_tau` 0.02–0.06 s |
| payload 0–0.8 kg, picked up mid-flight | traced | `pick_mass` 0–0.8 |
| wind ±3 N horizontal (±1 vertical) | traced | `wind_xy` 3.0, `wind_z` 1.0 |
| 600 / 100 / 200 drones × 30 s | traced | `scripts/01_data.sh` (`--train 2x300 --val 1x100 --test 1x200 --duration 30`); shard shapes (300 / 100 / 200, 3000 ticks) |
| every test drone unseen | code | split seeds 9000 / 9100 / 9200 (`oracle_data.py` `SPLIT_SEEDS`) |
| multisine path, Lee controller, analytical simulator | traced | `traj`, `controller`, `simulator` fields |
| CIs bootstrap over drones | code | `run_benchmark.py` `cluster_boot` |

### 9 · What one flight records

| Claim | Status | Source: array shapes in `datasets/oracle_pickdrop/*/*.npz` |
|---|---|---|
| state 19 | code | `R` 9 + `v` 3 + `w` 3 + `a` 2 + `ad` 2 |
| accelerations 8 | code | `acc_meas` 5 + `wdot_meas` 3 |
| last command 6 | code | `uprev` 6 |
| label 5 | code | `H_meas` 5 |
| planned motion 5 | code | `accd_F` 5 (the instruments) |
| truth 13 | code | `acc_true` 5 + `wdot_true` 3 + `H_true` 5 |
| 3,000 ticks per flight; 600 flights ≈ 1.8 M ticks | code | (…, 3000, …); 600 × 3000 |
| shard 0, episode 14: a 0.30 kg pick | traced | `train_00_payload.npz` `pick_mass[14]` = 0.297 kg |
| the pick adds ≈ 2.5 N | not traced | figure script not in this repo (problem 8) |

### 10–12 · The model and its training

| Claim | Status | Source |
|---|---|---|
| encoder 18,234; rigid-body head 6,168; drag prior 5,258; θ̄ + μ = 45; total 29,705 | traced | `models/capacity_sweep/base_st16000_s0/train.log` (encoder, head, total); parameter count of the loaded model (`g` 5,258, `theta_bar` 38, `log_mu` 7) |
| context c ∈ ℝ⁶ from 25 × 27 | code | `MetaL/model.py` `Encoder` (25-step receptive field), `Cfg.dc = 6` |
| one 38 × 38 linear solve | code | `MetaL/model.py` `iv_solve` |
| lead-in 0.72 s, support 0.5–2 s, query 0.5 s | code | `PRE = BURN_C + 48` = 72 ticks; `Cfg.ts_choices = (0.5, 1.0, 2.0)`, `Cfg.tq = 0.5` |
| in flight: the same solve on the last 1 s, every 0.1 s | code | `demo/lab.py` `refit_every=10` ticks |

### 13 · The final model

Files: `results/capacity_sweep/offline/base_st16000_s{0,1,2}.json`, key `final`; mean ± SD over the 3 training seeds.

| Claim | Status | File value |
|---|---|---|
| training loss 0.0158 ± 0.00002 | traced | 0.0158 ± 0.00002 |
| validation loss 0.0160 ± 0.00005 | traced | 0.0160 ± 0.00005 |
| test loss 0.0161 ± 0.00002 | traced | 0.0161 ± 0.00002 (`scripts/03_test.sh final` reproduces each seed) |
| RMSE Fx 0.34 N, Fy 0.31 N, Fz 0.34 N, arm 1 0.0075 N·m, arm 2 0.0052 N·m | traced | 0.3371, 0.3097, 0.3446, 0.0075, 0.0052 |
| 16,000 steps × 12 windows | code | `capacity_sweep.py` steps group; `Cfg.batch = 12` |
| validation 200 fixed windows; test 200 windows from 128 drones | traced | `results/oracle_demo/summary.json` `protocol` (`test_windows` 200, `test_episodes` 128) |

### 14 · Our 30k-weight model is right-sized

Files: `results/capacity_sweep/offline/*.json` (`final.test_loss`, mean of 3 seeds); weights from the `params` field.

| Claim | Status | File value |
|---|---|---|
| 30k: 0.0235 / 0.0168 / 0.0161 at 4,000 / 8,000 / 16,000 steps | traced | base: 0.0235, 0.0168, 0.0161 (29,705 weights) |
| 281k: 0.0249 / 0.0170 at 4,000 / 8,000 | traced | enc128: 0.0249, 0.0170 (280,997 weights) |
| 349k: 0.0245 / 0.0170 at 4,000 / 8,000 | traced | both4x: 0.0245, 0.0170 (348,581 weights) |
| 281k and 349k at 16,000 steps: 0.0169 | **not traced** | no such runs (problem 1) |
| widths varied 16–128 (encoder), 32–256 (head), latent 6–24 | code | `capacity_sweep.py` `CONFIGS` |

### 15 · Beats standard ML baselines

Files: `results/benchmark_final_16k/s{0,1,2}/summary.json`; summary printed by `analysis/final_benchmark.py`
(saved: `results/benchmark_final_16k/report.txt`).

| Claim | Status | File value |
|---|---|---|
| true-parameter floor 0.0150 | traced | 0.0150 |
| Meta-L v2 0.0161 | traced | 0.0161 (0.0162, 0.0161, 0.0161) |
| MLP + last-layer refit 0.0401 | **corrected** | 0.0410 (problem 2) |
| MLP 2×160 0.194, ridge 0.563, nominal 1.241 | traced | 0.1943, 0.5629, 1.2406 |
| 2.5× lower than the best baseline, 60 % less | traced | 2.54×, 61 % |
| within 8 % of the floor | traced | 7.4 % |
| flat across payloads (0.015–0.017) | traced | 0.0146–0.0171 |
| the baselines grow 2–4× | **corrected** | MLP 4.2×, MLP + refit 1.9×, ridge 8.6×, nominal 9.4× (problem 3) |
| Fx, Fy: the MLP beats the floor | traced | MLP 0.221 / 0.195 N vs floor 0.329 / 0.300 N |
| 128 unseen drones, same 27 inputs | code | `protocol`; `baselines.py` `feats` (R 9, v 3, ω 3, arm 2 + 2, acc 5, ω̇ 3). On the 0.5 s query every method, Meta-L included (`model.py` `Yq`), uses the true accelerations; history and support use the measured ones |

### 16 · Accurate offline is not safe in the loop

| Claim | Status | Source |
|---|---|---|
| 80 s flight with pick, drop, wind; 4,000-step checkpoint | traced | `demo/runs/demo6.npz` (`payload_kg` 0.6, `wind_N` 2.0, t = 0–80 s), flown with `results/oracle_demo/model_v2_oracle_s0.pt` |
| nominal physics 21.0 cm, Meta-L v2 9.4 cm | traced | `rmse_cm` 20.98, 9.43 |
| ridge, MLP, MLP + refit crash | traced | `crashed`: ridge 3.6 s, MLP 28.5 s, MLP + refit 48.6 s (problem 4) |
| final 16,000-step model: 180 flights, no crashes | traced | `results/capacity_sweep/flight_reported.json`: 180 rows `base_st16000_s*`, 0 crashed |
| … 5 % lower error | **corrected** | Meta-L + π̂ drone 0.951; Meta-L v2 drone 0.985 (`capacity_sweep.json` `flight_reported_ci.base_st16000`; problem 5) |

### 17 · The fitted parameters are physical enough to reuse

| Claim | Status | Source |
|---|---|---|
| the attitude loop assumes a 0.15 kg payload | code | `robots/oracle.json` `att_payload_guess` 0.15 |
| even the true force model drifts 30 cm at 1.2 kg | **not traced** | problem 6 |
| 35× lower error on base torques (0.325 → 0.009 N·m) | traced | `results/capacity_sweep/offline/zero_shot/base_st16000_s{0,1,2}/zero_shot_moments_test_id.json`, `all`: `nominal` 0.325, `pi_hat_payload` 0.0090 / 0.0099 / 0.0088 → 35.2× on the mean |
| better on ≥ 127 of 128 test drones, every seed | traced | `pi_hat_payload_vs_nominal.better_in` 128 / 127 / 128 |
| 0.3 kg: Meta-L 3.6 → 2.8 cm with π̂ | traced | `flight_reported.json`, condition "In distribution" (payload 0.3), `base_st16000_s*`: medians 3.61, 2.79 |
| 1.2 kg: 33.4 → 11.2 cm | traced | condition "Heavy payload 1.2 kg": medians 33.44, 11.19 |
| better in 10 of 10 seeds | traced | 10 / 10 flight seeds, for each of the 3 training seeds |
| 1.2 kg = 1.5× the heaviest training load | code | 1.2 / 0.8 |

### 18 · Live demo

| Claim | Status | Source |
|---|---|---|
| six drones, one model each; knobs for path, speed, drone mass, payload, arm mass | code | `demo/ood_lab_qt.py`, `demo/lab.py` (the scene also has a seventh, reference drone; see `demo/README.md`) |

### 20 · Where the project stands

| Claim | Status | Source |
|---|---|---|
| v1: 10,000 drones, five held-out splits; 24,594 weights; 141 s on a CPU; 66 Gazebo + PX4 flights | not traced (24,594: code) | v1 mid-term evidence, not on this PC; 24,594 = parameter count of `MetaL.model.MetaL` |
| v2: 2.5× better than the best baseline | traced | slide 15 |
| p = 8 × 10⁻¹² | **not traced** | problem 7 |
| all three ML baselines crash; 9.4 vs 21.0 cm | traced | slide 16 |
| 33.4 → 11.2 cm at 1.2 kg (10 / 10 seeds) | traced | slide 17 |

## Backup slides

### B1 · Capacity sweep

Files: `results/capacity_sweep/offline/*.json`, mean test loss of 3 seeds; % vs `base_st4000` (0.0235).

| Bar | Status | File value |
|---|---|---|
| 16,000 steps 0.0161 (−31 %) | traced | 0.0161 (−31 %) |
| 8,000 steps + 2× data 0.0164 (−30 %) | traced | `base_st8000_s*_d2x` 0.0164 (−30 %) |
| 349k weights, 8,000 steps 0.0170 (−28 %) | traced | 0.0170 (−28 %) |
| 8,000 steps 0.0168 (−29 %) | traced | 0.0168 (−29 %) |
| 2× data, 4,000 steps 0.0228 (−3 %) | traced | 0.0228 (−3 %) |
| 349k weights, 4,000 steps 0.0245 (+4 %) | traced | 0.0245 (+4 %) |

`analysis/capacity_report.py` regenerates the tables and figures; its output matches
`results/capacity_sweep/report_final.log` line for line.

### B2 · Second dataset (Aerial Gym, 30k drones)

Files: `results/aerialgym_30k/v1_loss_curves.csv`, `v2_loss_curves.csv` (step 15,000). The run was made on the
workstation with `MetaL/model_training/training_run_files/drone_30k_train.sh`; it needs Isaac Gym, Aerial Gym and the
Tarot configs, which are not in this repo.

| Claim | Status | File value |
|---|---|---|
| validation 0.1268 → 0.0325, test 0.1289 → 0.0345, 3.7× | traced | 0.1268 / 0.0325, 0.1289 / 0.0345 → 3.74× |
| test RMSE v1 → v2: Fx 0.354 → 0.349, Fy 0.347 → 0.362, Fz 0.391 → 0.453, arm 1 0.243 → 0.142, arm 2 0.254 → 0.037 | traced | same |
| arm 2: 7× lower; Fz 16 % worse | traced | 6.9×; +15.8 % |

### B4, B7, B8, B10 · Model detail

| Claim | Status | Source |
|---|---|---|
| rigid-body head 6 → 64 → 64 → 24, 6,168 weights | code | `MetaL/model_rbc.py`; parameter count `rbh` 6,168 |
| drag prior 6 → 64 → 64 → 10, 5,258 weights, softplus × datasheet | code | `MetaL/model.py` `MetaL.g`, `kbar`; count 5,258 |
| prior mean for 34 of 38 numbers; seven learned strengths μ | code | `log_mu` 7 |
| v1 24,594 (23,281 in flight); v2 29,705; +6,168 head, +256 wider input, −1,313 adversary | code | counts: v1 `enc` 17,978 + `adv` 1,313 + `g` 5,258 + 45; v2 `enc` 18,234 (+256) + `rbh` 6,168 + `g` 5,258 + 45 |
| encoder: 27 → 32, 2 layers, 2 heads × 16-d, window 13, FF 32 → 64 → 32, 32 → 6; 18,234 (v1 17,978) | code | `MetaL/model.py` `Encoder(d=32, nh=2, layers=2, win=13, dc=6)`, FF `2 * d` |
| v2 data: 600 drones, 0–0.8 kg, wind ±3 N | traced | slide 8 |
| v1 data: 10,000 Aerial Gym drones, payload 0–0.3 kg | not traced | v1, not on this PC (scripts: `drone_10k_collect.sh`) |

### B5 · Design choices and evidence

| Claim | Status | Source |
|---|---|---|
| 29,705 weights | traced | slide 10 |
| within 1.6× of the floor on 128 unseen drones | traced | `results/oracle_demo/summary.json` (4,000-step model): 0.0235 / 0.0150 = 1.56. The final model is within 1.07× (slide 15) |
| error flat across payload bins (0.020–0.025) | traced | same file, `by_payload` Meta-L: 0.0202–0.0247 |
| all three ML baselines crash in closed loop | traced | slide 16 |
| all 27 of π̂: 29.6 cm after ~40 s; payload part: 5.1 cm | **not traced** | problem 9 |

### B9, B11–B20 · Real flight and v1 (mid-term)

Not traced (problem 10): r = 0.97 (95 % CI 0.96–0.98), 6 % (3–9 %) disagreement (B9); 10,000 drones, five splits
(B13, B14); −44 % validation loss 0.0718 → 0.0400, 0.0433 / 0.0439 (B15); RMSE and shift factors (B16, B17);
11 paths × 2 controllers × 3 flights = 66 Gazebo flights and the per-path table (B18–B19). The v1 model and estimator
code is in `MetaL/` (`model.py`, `estimator.py`); the v1 pipelines are `drone_10k_collect.sh` and
`drone_10k_train.sh`; the Gazebo / PX4 flight code (`flight_tests/`) is not in this repo.
