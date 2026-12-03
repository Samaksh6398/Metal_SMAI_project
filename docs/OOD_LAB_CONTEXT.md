# Meta-L OOD Lab — development notes (29 Nov 2026)

> **Historical document, old folder layout.** Written before the Qt app and the capacity sweep, as a handoff for an AI
> coding assistant. Paths are as they were then: `MetaL_benchmark_viz/` is now the repo root, `live/` is `demo/`,
> `../MetaL` is `MetaL/`, `../model_versions/` is `models/`. Current usage: [demo/README.md](../demo/README.md);
> numbers on the slides: [CLAIMS.md](../CLAIMS.md).

Snapshot: **29 Nov 2026, 19:30 IST**. File list and sizes were checked against the user's PC at about 19:20 IST: the source in `MetaL_benchmark_viz/live/` is byte-identical to the last delivery. Bytecode caches show the lab was run on the PC around 18:04 and 19:05. No `videos/recordings/` folder existed, so no recording has been saved on the PC yet. Record is untested there.

Read sections 0–3 first. Everything else is reference.

---

## 0. TL;DR

- **What.** An interactive, professor-driven "out-of-distribution lab" in MuJoCo for **Meta-L v2**, a physics-structured, meta-learned residual-dynamics model of a quadrotor carrying a 2R arm. You change the trajectory, speed, drone mass, payload and arm-link mass while the drones fly, and watch every trained model respond.
- **Two modes.**
  - *Prediction*: one drone is flown by the true model; five models predict its residual force live.
  - *Flight*: six drones; each model is its own drone's feed-forward. The sixth drone is *Meta-L + π̂ attitude*: Meta-L whose identified payload parameters also drive the attitude loop.
- **Run** (from `MetaL_benchmark_viz/`; the `MetaL` package is bundled in the repo, see `live/metal_root.py`):
  ```bash
  python live/ood_lab.py                         # GUI: MuJoCo viewer + matplotlib control panel
  python live/ood_lab.py --tour                  # scripted story drives the knobs
  python live/ood_lab.py --script "0:next;3:mode=flight" --video /tmp/t.mp4 --duration 6 --fps 6   # headless smoke test
  python live/live_demo.py                       # the six-drone closed-loop demo (wind + pick/drop events)
  ```
- **Where things are.**
  - Lab code: `live/`.
  - Evidence scripts: `live/eval_pi_attitude.py` and `MetaL/model_training/benchmark/zero_shot_moments.py`.
  - Results: `results/pi_attitude/`, `results/zero_shot_moments/`, `results/oracle_demo/` (trained models).
  - User run sheet: `live/README.md`.
- **Headline results** (simulation): Meta-L's identified payload parameters, fed into the attitude loop,
  - cut closed-loop tracking error at a 1.2 kg payload from **33.2 → 11.8 cm** (10 seeds, 10/10);
  - predict base moments Meta-L never trained on **19× better** than the deployed nominal model (0.017 vs 0.325 N·m, 127/128 test episodes).
- **First things to fix**: see §12. A respawned drone keeps its old ASMC attitude integral `ieR`; the `lab.py` docstring is stale.

---

## 1. Background

- **Research.** Meta-L v2 learns the **residual dynamics** of an aerial manipulator (quadrotor + 2-link planar arm in the x–z plane):
  ```
  H = τ − M̄ χ̈ = Y_rb(state, accel) · π_tot(θ) + Y_d · k(c, θ)
  ```
  - `χ` = the 5 **model rows** `SEL = [0, 1, 2, 6, 7]` = (x, y, z, arm joint 1, arm joint 2) of the 8 generalized coordinates (3 translation, 3 base rotation, 2 arm). The base moments (rows 3:6) are **not** in the learned residual.
  - `π` = 27 rigid-body parameters (`MetaL/rb.py`, `P = 27`):

    | idx | meaning |
    |---|---|
    | 0 | base mass `mb` |
    | 1:4 | base first moment `hb` (body frame) |
    | 4 | link-1 mass `m1` |
    | 5:8 | link-1 first moment `h1` (about joint 1, link frame) |
    | 8:14 | link-1 inertia `I1` about the joint point, order xx, xy, xz, yy, yz, zz |
    | 14 | link-2 + payload mass `m2` |
    | 15:18 | link-2 + payload first moment `h2` (about the elbow, link frame) |
    | 18:24 | link-2 + payload inertia `I2` about the elbow |
    | 24:27 | constant world-frame wind force |

    There is **no base rotational inertia** in π: the five rows cannot observe it.
  - `θ` (38 numbers) is adapted online by IV-ridge (`adapt_rbc`) on a **1 s support window** every 0.1 s, then made physically consistent by `project_theta` (pseudo-inertia LLᵀ). The context `c` comes from an encoder (`MetaLRBC`, 27 inputs); `θ̄(c)` is the prior.
- **Deployment stack** (`MetaL/`):
  - `runtime.Runtime` combines `measurement.SensorModel` / `MeasurementLayer` (FIR filters, Kalman filters, ω̇ history) with `controller.ASMC`. The ASMC has an adaptive sliding term `sig (B,2)`, an attitude integral `ieR (B,3)` clamped by `att_i_clamp`, and `alpha_cmd (B,3)`.
  - The **attitude loop** computes base torques with an inverse-dynamics callback `attitude_id(x_att, alpha) = M[3:6,3:6]·α + bias[3:6]`. It is evaluated on a **nominal** model: URDF masses + a fixed payload guess, `cfg.att_payload_guess = 0.15 kg`.
- **Config constants** (`MetaL/config.py`, `RobotConfig()`):
  - Timing and gravity: `dt = 0.01` s (control); gravity 9.81.
  - Base: `base_mass = 2.20`, `base_com_body = 0`, `base_inertia = [0.035, 0.035, 0.06]`.
  - Links: `link1_mass = 0.22`, `link2_mass = 0.30`; lengths 0.12 / 0.16 m; CoMs 0.05 / 0.10 m; `arm_mount_body = [0, 0, −0.08]`.
  - Actuator limits: `u_max = [60 N thrust, 4, 4, 2 N·m base torques, 3, 3 N·m arm]`; `u_min = [0, −4, −4, −2, −3, −3]`.

---

## 2. Layout

### On the user's PC (Pop!_OS, Python 3.10 → MuJoCo 3.17, matplotlib with Qt or Tk)

```
~/Stuffs/meta_learning/
  MetaL/                        the package (rb.py, model.py, model_rbc.py, runtime.py, controller.py, measurement.py,
                                filters.py, config.py, checks.py, dataset_collection/, model_training/{benchmark,train,test,...})
    model_training/benchmark/   baselines.py, run_benchmark.py, oracle_data.py, run_oracle_demo.sh,
                                run_benchmark_30k.sh, zero_shot_moments.py, README.md
  MetaL_benchmark_viz/          everything built in these sessions (this doc lives in docs/)
    app.py, vizlib.py           Streamlit visualizer of the benchmark (8 tabs)
    make_video.py, make_figures.py
    live/                       MuJoCo: OOD lab + six-drone demo (see §4)
    results/oracle_demo/        trained models: model_v2_oracle_s0.pt, baselines.pt (ridge, MLP, refit), summary.json, ...
    results/pi_attitude/        pi_attitude_eval.json (closed-loop evidence)
    results/zero_shot_moments/  zero_shot_moments_{test_id,val}.json
    videos/                     oracle_comparison.mp4, live_closed_loop.mp4 (6 drones), ood_lab_tour.mp4
    figures/oracle_demo/        benchmark figures
  AM_oracle/                    the analytical oracle simulator that generated training data
```

**Not on the PC:** the oracle dataset `datasets/oracle_pickdrop/` (1.1 GB: shards `train/`, `val/`, `test_id/`, `keep_episodes_tilt60_err2m.json`). It was generated in the cloud workspace by `MetaL/model_training/benchmark/run_oracle_demo.sh data`. The cloud workspace layout was `model_training/{MetaL, _common.py, datasets/, model_versions/, robots/oracle.json}`. Before re-running the benchmark or `zero_shot_moments.py` on the PC, regenerate the data and check where `robots/oracle.json` and `_common.py` live on the PC; the script expects them beside `MetaL/`.

**Python path:** all `live/` scripts take `--metal-root` (default: `live/metal_root.default_metal_root()`, which chooses between the snapshot bundled in the repo, `MetaL_benchmark_viz/MetaL`, and the working copy one folder up; `METAL_ROOT` overrides) and insert it into `sys.path`, so `import MetaL` works.

---

## 3. History: how we got here (all on 28–29 Nov 2026)

1. **Benchmark** (`MetaL/model_training/benchmark/`).
   - Compared v2 against nominal physics (0), ridge (1), MLP 2×160 (2) and MLP + last-layer refit (5), on AM_oracle pick-and-drop data.
   - Splits: 600 train / 100 val / 200 test drones, 30 s each.
   - Protocol: fixed test windows (seed 4321), 1 s support → 0.5 s query, loss normalised per row; episode-cluster bootstrap; Wilcoxon on per-episode means.

   | Method | Test normalised loss [95% CI] |
   |---|---|
   | v2 | 0.0235 [0.0213, 0.0259] |
   | Refit | 0.0401 |
   | MLP | 0.194 |
   | Ridge | 0.563 |
   | Nominal | 1.241 |
   | True-parameter floor | 0.0150 |

   Known weakness: v2 is the worst method in the first 0.5 s after a payload change, because its support window mixes before and after.
2. **Visualizer.** Streamlit app (`app.py`, 8 tabs), figures, comparison video.
3. **Live closed-loop demo** (`live/live_demo.py`, `flight.py`, `mj_drone.py`, `overlay.py`).
   - The MuJoCo model reproduces the package's force model exactly: `check_mujoco.py` runs `MetaL.checks.convention_check`, residual 0.0.
   - Each drone runs the full deployment stack. Scripted events repeat every 40 s: 0.6 kg pick at 6 s, wind 2 N + gusts at 14 s, drop at 22 s, wind off at 30 s.
   - Finding: ridge and MLP **crash in closed loop** although their open-loop accuracy matches the benchmark. They learned H ≈ thrust along the attitude, i.e. the controller's own output, which creates an algebraic loop with gain ≈ 1.
4. **OOD lab v1** (`lab.py`, `lab_panel.py`, `ood_lab.py`). User's choices, given as multiple-choice answers:
   - both modes, switchable;
   - knobs = trajectory + speed + masses (wind and arm geometry deliberately left out);
   - a "URDF update" toggle;
   - a desktop control panel.

   Bugs found on the way:
   - Trajectories lacked the 1.5 m hover height, so drones flew at z ≈ 0; all earlier numbers were discarded.
   - The "true" prediction-mode pilot still used the nominal attitude model, so it leaned 30 cm at 1.2 kg.

   That second bug revealed the research limitation: **base moments are outside the learned residual**, so a heavy payload on the arm makes every drone lean, Meta-L included.
5. **OOD lab v2** (this round). Asked for: feed Meta-L's identified π̂ into the attitude loop, improve the UI, and let the professor drive it. User's choices:
   - π̂ via a MuJoCo copy;
   - π̂ drone shown as an extra lane;
   - all evidence types;
   - UI: presentation theme, OOD gauges + headline, story mode, live Record, auto-respawn, safe limits + Extreme, big Back-to-normal;
   - "cut story mode first" if time ran short. It didn't need cutting; everything shipped.

   Three of my own designs were overturned by data (§8): the safety gate, full π̂, and raw (unsymmetrised) π̂.

---

## 4. Architecture of `live/`

```
ood_lab.py ──► LabPanel (lab_panel.py)     control panel, actions → App.act(...)
     │             ▲
     ▼             │ reads lab state / logs
    Lab (lab.py) ──┼─ PredictEngine (drone 0)        TruthFF flies; ShadowRes runs 5 models in the shadow
     │             └─ FlightEngine (drones 1..6)     MultiFF: one feed-forward per drone; AttitudeBank
     ▼
 MuJoCoDrones (mj_drone.py)   7 drones in one scene; inactive group parked below the floor and frozen
 LiveRuntime (flight.py) = MetaL Runtime + per-drone feed-forward (MultiFF) + attitude_id callback
 pi_attitude.py               π̂ → MuJoCo copy → base-moment inverse dynamics for the π̂ drone
```

### 4.1 `mj_drone.py` — the simulator

- **`drone_xml(cfg, n, spacing, colors, floor, axis, origins)`.** Each drone has: base (free joint); link1 and link2 hinges about y; a payload body welded at the gripper (geom `paygeom{i}`); a colour beacon site `top{i}` 0.25 m above the base.
  - Scene: dark skybox, checker floor with reflectance 0.02, shadows.
  - `PAY_MIN = 1e-7` (MuJoCo needs a positive payload mass).
- **`full_inertia(m, d, M)`.** Compatibility helper: the `mj_fullM` signature differs between MuJoCo 3.x and 4.x, and `d.qM` vs `d.M`.
- **`MuJoCoDrones(cfg, B, spacing, colors, floor, axis, origins)`**, a `SimAdapter`. Methods:
  - `reset(tasks, x0, thrust0)`, `set_state(x, rows)`, `state()` → (B, 17)
  - `set_payload(payload)`, `set_masses(rows, base_mass, m1, m2)` (base inertia scales with `base_mass / cfg.base_mass`)
  - `reset_rows(rows, x0, thrust0)`, `hide_rows(rows)` (park at z = −6, frozen), `park(i)`
  - `step(u_cmd, q_d, dq_d, ext_force)` → dict with `u_first`, `tg8` (8-row generalized force), `tg8_applied`, `nud` (accelerations), `tgi8`, `tau5`
  - `attitude_id()` / `arm_id()`: nominal inverse dynamics for the controller
  - Index arrays `b_base`, `b_l1`, `b_l2`, `b_pay`; `origin` (B, 3)
- **Physics.** Integrator: RK4 at 2.5 ms (4 substeps per 10 ms control tick). Rotor lag, drag, angular damping, joint friction and servo PD are applied through `xfrc_applied` / `qfrc_applied`.
- **State `x` (17).** p(0:3) world, v(3:6) world, quat(6:10), ω(10:13) body, arm angles a(13:15), arm rates ad(15:17). MuJoCo free joint: linear velocity and acceleration in the **world** frame, angular in the **body** frame, so generalized forces in rows 3:6 are body-frame torques.

### 4.2 `flight.py` — feed-forwards and the live demo engine

- **`LABELS` / `COLORS`** keyed by method: `nominal`, `ridge`, `mlp`, `mlp_refit`, `metal_v2`, `metal_pi`, `truth`. Matplotlib labels may be Unicode (`9+ Meta-L + π̂ attitude`); MuJoCo 3D labels must be ASCII (see §9).
- **`FF` base class**: `observe(k, d)`, `start_step(k, st)`, `feedforward(st, acc_r, wd_r, k, Y=None)`. Implementations:

  | Class | What it does |
  |---|---|
  | `NominalPhysFF(pi0)` | URDF physics |
  | `TruthFF(k_true, eps)` + `set_truth(pi)` | the true model |
  | `GlobalMLFF(model, Mbar, name)` | ridge / MLP |
  | `MLPRefitFF(net, lam, filt, gtot, Mbar, n_sup=100, every=10)` | Cholesky refit of the last layer every 10 ticks |
  | `MetaLv2FF(m, Mbar, gtot, dt, n_sup=100, every=10)` | Keeps buffers; `adapt_rbc` + `project_theta` every 10 ticks once the 1 s window is full; exposes `th`, `c`, `mass_est`; needs `set_last_command(u)` each tick |

- **`MultiFF(methods, rbm)`.** Dispatches drone rows to their FF; one shared regressor `Y` per tick.
- **`LiveRuntime(Runtime)`.** `step(k, xm, x_att, ref, acc_raw, tau5_prev)` → controls. Constructed as `LiveRuntime(cfg, MultiFF(...), Mbar, attitude_id, B)`.
- **`Flight(cfg, models, methods=..., events=Events(...))`.** The live-demo engine.
  - If `"metal_pi"` is in `methods`, it builds a per-drone `AttitudeBank` with a `PiAttitude` for that drone and updates it every tick.
- **`Events(payload_kg, wind_N, ...)`** gives the scripted schedule; `demo_reference(...)` gives the figure-8 reference (z0 = 1.5).
- **`load_models(results_dir, cfg)`** returns a dict: `metal`, `ridge`, `mlp`, `refit_lam`, `refit_filt`, ...

### 4.3 `lab.py` — the lab engine (729 lines)

**Constants.**
- `SEL`, `METHODS = [nominal, ridge, mlp, mlp_refit, metal_v2]` (prediction mode), `FLIGHT_METHODS = METHODS + ["metal_pi"]`.
- `SHORT` (ASCII 3D tags), `PRED_ORIGIN = (0, 5)`, `LANE = 2.2` m.
- `FAMILIES`: fig8_vertical, fig8_horizontal, circle_vertical, multisine, steps, hover. Only `multisine` is in `TRAINING_LIKE`.
- `SAFE_THRUST, SAFE_TORQUE = 1.00, 1.05`.
- `PRESETS`: "In distribution" (multisine, speed 1, 2.2 kg, payload 0.3, links ×1), "Heavy payload" (1.2), "Heavy drone" (3.0), "Fast (2x)" (speed 2), "Everything OOD" (steps, 1.3, 2.6 kg, 1.0 kg, ×1.8).

**`TrajGen(family, speed)`.**
- `_shape(phi)` → (p, d, dd, q, dq, ddq).
- `peak(speed)` → (V, A, Q) peaks.
- `step(dt)` → reference tuple, **phase-integrated** with a low-passed speed multiplier (τ = 0.8 s), so speed changes are smooth.
- Positions are offset by `Z0 = 1.5` m. The multisine phases are the class attribute `MS`; override per instance for seeds.
- Horizontal extent of every family ≤ ±0.9 m, which is why `LANE = 2.2`.

**`Conditions`** (dataclass): `family, speed, base_mass, payload, link_scale, models_know`.

**Readout and limits.**
- `load_ranges()` reads `training_ranges.json`: p50/p95/p99/max of speed, acceleration, arm rate and arm acceleration; plus mass ranges base [1.87, 2.53], payload [0, 0.8], link scale [0.8, 1.2]. All from the AM_oracle training flights.
- `actuator_needs(c, cfg, gen)` → `(thrust, torque, which)` as fractions of the limits.
  - Thrust = m_tot · (g + A_peak) / 60 N.
  - Torque = the worst **static** gravity moment of arm + payload over the reference's arm angles: on base pitch (/4 N·m) and on each servo (/3 N·m).
- `feasible(c, cfg)` checks against `SAFE_*`.
- `ood_gauges(c, R, cfg)` → (list of gauge dicts, (headline, level, detail)). Status:
  - `in` = inside the band;
  - `edge` = up to 25 % outside, or actuator need 80–100 %;
  - `out` = beyond that.
- `ood_report(...)` / `Lab.ood()` is the old text table, no longer used by the v2 panel.

**`NominalSwitch(metal, rbm, cfg)`.** Implements the "URDF update" toggle. `apply(c)` retargets Meta-L's `pi0` and recomputes its prior Cholesky `L0` (via `_pseudo`) to the new masses, or restores the originals. `pi_nominal(c)` returns what nominal physics uses.

**`ShadowRes(truth, shadows, rbm)`.** The truth FF flies the drone; the shadow FFs (refit, Meta-L) observe the same data so they adapt exactly as deployed.

**`Engine` base.**
- `state()`, `sim_step(u, ref)` (fills the full-B arrays).
- `apply_masses()` writes the Conditions into MuJoCo and also into the attitude model through `att_masses()`.
- `true_mass()`, `pi_true()`, `_noise(x)` (sensor model), `_x0(ref)`.

**`PredictEngine`** (row [0], `methods = METHODS`).
- `att_masses()` = **true masses including payload**: the pilot is the true model.
- `step()` runs the controller every tick. Every `LOG_EVERY = 2` ticks (50 Hz) all 5 models predict H at the *measured state with true accelerations* (the benchmark's query metric).
- Logs: `t`, `err[k]` (normalised), `F[k]` / `F_true` (force rows minus the URDF model, used for the 3D arrows), `p`, `p_ref`, `mass_est`, `mass_true`, `track`. Logs trim at 6000 entries.
- `rolling(window_s)` returns the mean error per model.

**`FlightEngine`** (rows 1..6, `methods = FLIGHT_METHODS`).
- Attitude: an `AttitudeBank` where every drone uses the deployed nominal model (`self.att`), except `metal_pi`, which uses `self.att_pi` updated through `_update_pi_attitude()`: `payload_part(symmetrize_pi(π̂), pi_nominal_att())` → `PiGate` → `att_pi.set_pi(...)`.
- `_make_ff(name)` creates a fresh FF with no side effects; `_make_ffs()` builds all and binds `self.nom`, `self.metal`, `self.metal_pi`.
- Crash when divergence > 2.5 m or the state is non-finite: the drone is parked and `crashes[j]` incremented.
- With `respawn=True` (GUI only; **off in evaluations**), `_respawn(j, r1)` puts the drone back after `RESPAWN_S = 3.0` s: fresh FF, its ASMC `sig` / `alpha_cmd` row, filter buffers, KF states and ω̇ history zeroed. **It does not reset `ieR`** (§12).
- `rmse_cm()` = RMSE while flying, t ≥ 2 s, with per-row counts `n_err`.
- Logs: `t`, `err` (B), `p`, `p_ref`, `mass_est`, `mass_true`, `mass_est_pi`, `pi_trusted`.

**`Lab(cfg, results_dir, seed)`.**
- Scene: 7 drones. Origins: `PRED_ORIGIN` plus 6 lanes at x = (i − 2.5) · 2.2.
- Owns `c` (Conditions), `nsw`, `ranges`, `pred`, `flight`, `events`, `extreme`, `limit_msg`, `mode`.
- `set_mode(mode)` hides the other group and resets.
- `limit(kw)`: with Extreme off, a change that would push the true model past `SAFE_*` is bisected to the largest flyable value, rounded toward safe. A change that *reduces* the need is always allowed. A family change may lower the speed.
- `set(label=None, unlimited=False, **kw)` applies (after `limit` unless `unlimited`), updates the URDF switch and engine, and logs an event marker. Same-instant events merge. A family change restarts the flight.
- `reset()`, `step()`, `ood()`, property `eng`.

### 4.4 `pi_attitude.py` — π̂ → attitude (285 lines)

- **`pi_to_bodies(pi)` / `bodies_to_pi(m, b_base, b_l1, b_l2, b_pay)`.** The conversion and its exact inverse.
  - Link frames have their origin at the joint, so π's "about the joint point, link frame" maps directly.
  - CoM = h/m; I_com = I_joint − m(‖c‖²E − ccᵀ). Eigen-decomposition gives `body_inertia` + `body_iquat`, with det fixed to +1.
- **`symmetrize_pi(pi)`.** Zeroes `Y_ODD = [2, 6, 16, 9, 12, 19, 22]`: the y first moments, and I_xy and I_yz of both links. This averages π with its mirror image about the arm plane, so it stays physically consistent (the pseudo-inertia is linear in π).
- **`payload_part(pi_hat, pi_nominal)`.** `concat(pi_nominal[:14], pi_hat[14:])`: link 2 + payload from π̂, base and link 1 from the (possibly updated) URDF. **Default** (see §8).
- **`AttitudeModel(cfg)`.** A one-drone `MuJoCoDrones` copy.
  - `set(base_mass, m1, m2, payload)` = nominal-style masses.
  - `set_pi(pi, base_inertia=None)` = identified parameters. The payload body gets mass 1e-9 because the payload is lumped into link 2.
  - `row(x, alpha)` → base torque (3); `inverse(qpos, qvel, qacc)` → all 8 rows; `fn()` → `attitude_id` callable.
  - **Must clear `body_sameframe` (and `body_simple` / `dof_simplenum`)**, otherwise MuJoCo ignores runtime `body_ipos` / `body_iquat` changes (§9).
- **`AttitudeBank(models)`.** Per-drone `attitude_id`: row i → `models[i]`.
- **`MetaLPiFF(MetaLv2FF)`.** Identical feed-forward; adds `n_adapt` (count of full support windows) and `pi_hat` (27, from `m.pi_tot(th)` after every adaptation).
- **`PiAttitude(cfg, rbm, gate=None, use="payload")`.** Helper used by `flight.Flight`: `reset()`, `update(ff)`.
- **`PiGate(tau_s=0.0, rate_kg_s=inf, settle_s=0.0)`.** Default = raw π̂ once the first window is full, nominal before that. The low-pass and fallback variants are kept for ablations (§8).

### 4.5 `lab_panel.py` — the control panel (415 lines)

- **`LabPanel(plt, lab, on_action, ui_scale=None, interactive=True)`.** Dark theme (colour constants at the top of the file). Scale = screen height / 1080 via `screen_scale()` (Qt, else Tk), clipped to 0.75–1.6, or `--ui-scale`. Figure ≈ 14 × 8.6 in × scale.
- **Left column (controls):**
  - title + story ◀ / ▶ with an "i/n" label;
  - MODE (two buttons) and TRAJECTORY (six buttons);
  - four `Slider`s, each showing a green training band and a red unflyable zone (`_knob_bands()` bisects `feasible`);
  - URDF and Extreme toggle buttons;
  - BACK TO NORMAL; four preset buttons; Reset / Pause / ● Record;
  - a toast line.
- **Right column (readouts):**
  - a story caption (wraps; at most 2 lines);
  - headline + detail;
  - the gauge axes (`refresh_ood()` redraws them);
  - three live plots: error vs time (log in prediction mode, cm in flight mode), per-model bars (log; crash counts `✗n`, `↻` while respawning), identified mass vs truth.
- **Methods:** `sync_widgets()`, `refresh_ood()`, `mode_changed()`, `set_story()`, `set_toast()`, `set_recording()`, `update(window_s=30)`, `render()`, `image()`, `invalidate()`.
- **Performance design:**
  - No `plt.ion()`.
  - `render()` blits: it caches the figure without the three live axes, then redraws only those each refresh (full draw ≈ 150 ms vs ≈ 75 ms on the cloud box).
  - Any static change sets `_dirty`; foreign redraws are caught via `draw_event`.
  - Sliders are synced with `drawon = False` to avoid extra redraws.
  - All matplotlib default keymaps are cleared (`q` would close the window) and the toolbar is hidden.
- **Keys in the panel** mirror the viewer keys (§6) through `_on_key`.

### 4.6 `ood_lab.py` — the app (623 lines)

- **`STORY`**: 10 scenes `(title, caption, mode, conditions)`. Each sets the complete state, so Back and Next work in any order:
  1. In distribution
  2. Payload 1.2 kg
  3. + 2× speed
  4. Heavier drone
  5. URDF updated
  6. New trajectory shape
  7. Heavier arm links
  8. Closed loop
  9. Closed loop, 1.2 kg
  10. Your turn

  Scenes 1, 8 and 10 also reset the flight. **The caption of scene 9 hardcodes "2.8× … (10 seeds)"**, computed from `pi_attitude_eval.json` when written.
- **`TOUR`**: the timed script for `--tour` (events at 0–64 s; videos were rendered with `--duration 80`).
- **Script language** (`--script "t:cmd;..."`):
  - `preset=NAME`, `mode=prediction|flight`, `know=0|1`, `set=k v, k v`;
  - `normal`, `extreme`, `record`, `reset`, `pause`, `next`, `back`;
  - `key=value` for single knobs (`speed`, `payload`, `base_mass`, `link_scale`, `family`).
- **`LabScene(lab)`**: 3D overlays.
  - `rebuild()` sets the static reference path per mode/family.
  - `render(scn, reset_static)`:
    - *Prediction*: trail, reference dot, a black F_true arrow plus coloured per-model arrows (0.035 m/N, capped at 40 N), mass tag, and a two-line caption.
    - *Flight*: per-lane trails, reference dots, error lines, crash balls, ASCII tags (staggered heights, centred, `SHORT[k]`, RMSE, `xN` crash count).
- **`set_camera(cam, mode, lab)`**: prediction looks at origin 0 from 3.6 m (azimuth 90, elevation −8); flight looks at (0, 0, 1.25) from 2.1 · n_lanes m.
- **`Offscreen(model, W, H)`**: its **own GL context** (EGL, else OSMesa) in the main thread, independent of the viewer's GLFW thread and of `MUJOCO_GL` (MuJoCo reads that once, at import).
- **`Recorder(out_dir, fps=15, H=720, W3=1280)`**:
  - `start(model)` → path `videos/recordings/ood_lab_<date>_<time>.mp4`;
  - `frame(...)` composes the 3D view (following the viewer camera) with the panel image, piped to ffmpeg (or `imageio_ffmpeg`);
  - `adapt(secs)`: drops shadows/reflections above 60 ms/frame, 8 fps above 120 ms, **stops with a message** above 450 ms. It duplicates frames so the file stays real-time;
  - `stop()`.
- **`App(lab, rec_dir)`**:
  - `act(cmd, ...)` with `mode`, `set`, `slide` (debounced 0.3 s through `apply_pending`), `preset` (unlimited), `normal` (In-distribution preset + `models_know` off + Extreme off + reset), `extreme`, `reset`, `pause`, `record` (toggled in the main loop), `story ±1`;
  - `after_change()` syncs the panel, toasts the limit message, rebuilds the scene on a mode or family change;
  - `push` / `drain` queue keys coming from the viewer thread.
- **`build_lab(a, respawn)`**: respawn on for the GUI and offscreen video; hides the prediction drone's beacon site `top0`.
- **`run_gui(a)` main loop**:
  - drain → pending sliders → record toggle → physics (budget max(15 ms, 1/30 − render time), inside `v.lock()`) → 3D overlay at 40 Hz + `v.sync()` → panel `update()` + `render()` at `--panel-hz` (default 2.5) → `flush_events` every 50 ms → recorder frame at its fps.
  - On exit it prints `ood_lab timing: sim/real …x | physics …% | overlay …% | panel …% | recording …%`.
  - It closes the viewer, waits, then calls **`os._exit(0)`**: GLFW's atexit terminate races the viewer thread on MuJoCo 3.x.
- **`run_video(a)`**: deterministic offscreen render of a script (Agg panel + `Offscreen`).
- **CLI flags**: `--metal-root`, `--results`, `--config`, `--seed`, `--tour`, `--script`, `--max-seconds`, `--panel-hz`, `--ui-scale`, `--rec-dir`, `--video`, `--duration`, `--fps`.

### 4.7 The other modules

- **`overlay.py`**: `SceneDraw` (static path + trails + tags for `live_demo`), `Dashboard`, and `tags_and_status()`, which turns labels into ASCII for MuJoCo and shortens crash tags to `N CRASHED`.
- **`live_demo.py`**: modes `live` / `record` / `play` / `video`.
  - Flags: `--methods` (default six, including `metal_pi`), `--payload 0.6`, `--wind 2.0`, `--speed`, `--duration 80`, `--fps 25`, `--loop`, `--no-dashboard`, `--max-seconds`, `--texts`, `--script`.
  - The camera framing adapts to six drones.
  - Recordings: `runs/demo.npz` (5 drones, old) and `runs/demo6.npz` (6 drones, current).
- **`eval_pi_attitude.py`**: the closed-loop evidence.
  - `run(lab, seconds, events, seed, gate)`: seed > 0 draws new multisine phases (seed 0 = default reference); the sensor-noise RNG is seeded.
  - Parts: `sweep` (payload {0, 0.4, 0.8, 1.2} × seeds 0..9, 15 s), `ood` (5 single runs), `transient` (pick 1.2 kg at 6 s, drop at 12 s; raw vs fallback gate).
  - Output: `results/pi_attitude/pi_attitude_eval.json`. About 15 min on one core.
- **`check_mujoco.py`**: physics gate (must print `ok: True`).
- **`MetaL/model_training/benchmark/zero_shot_moments.py`**:
  - `--split val|test_id`, `--data`, `--model`, `--out`, `--viz-live`, `--keep`, `--test-windows 200`.
  - Uses the benchmark's own windows (`fixed_windows_ids`, `TEST_SEED` / `VAL_SEED`).
  - π̂ per window via `adapt_rbc` + `project_theta`.
  - Base moments computed by MuJoCo inverse dynamics at true states and accelerations, for: truth, nominal, pi_hat, pi_hat_sym, pi_hat_payload, pi_true (URDF base inertia), and the `_trueI` variants.
  - Episode-cluster bootstrap + Wilcoxon. Writes `zero_shot_moments_<split>.json`. About 20 s.

---

## 5. Data flow of one control tick (flight mode)

1. `TrajGen.step(dt)` → reference (p, v, a, q, dq, ddq), identical for every lane.
2. `Engine._noise(x)` → measured state `xm` (shared sensor-noise draw); `acc_raw` comes from finite differences + noise.
3. `LiveRuntime.step(k, xm, x, ref, acc_raw, tau5_prev)`:
   - the measurement layer filters;
   - `MultiFF.start_step` / `feedforward` gives each drone its own H feed-forward (shared regressor);
   - the ASMC position and arm loops run;
   - the attitude loop calls `attitude_id` = `AttitudeBank` (nominal model for all, π̂ copy for `metal_pi`).
4. `MuJoCoDrones.step(...)` integrates (RK4, 4 × 2.5 ms) and returns the true generalized forces and accelerations.
5. The FFs' `observe()` buffers data. Every 10 ticks, once the 1 s window is full, Meta-L adapts. `FlightEngine._update_pi_attitude()` pushes the new π̂ (symmetrised, payload part) into `att_pi`; it takes effect from the next tick.
6. Crash checks, RMSE accumulation, respawn, logs.

---

## 6. User-facing behaviour (for the professor)

| Key (viewer and panel) | Action |
|---|---|
| `1` / `2` | prediction / flight mode |
| `3` or space | pause |
| `4` | reset the flight |
| `5` `6` `7` `8` | presets: heavy payload, heavy drone, fast, everything OOD |
| `9` | record on / off |
| `0` | back to normal |
| → / PageDown | next story scene (works with a presentation clicker) |
| ← / PageUp | previous story scene |

Letter keys belong to MuJoCo's render toggles. GLFW key codes: right 262, left 263, PageUp 266, PageDown 267.

**Safeguards.**
- With **Extreme off**, the knobs stop at the flyable limit (red zone on the slider), and a toast names the binding actuator. Presets bypass the limits; they are curated and known to fly.
- **Back to normal** restores the In-distribution preset, turns off the URDF toggle and Extreme, and resets the flight.
- Crashed drones respawn after 3 s, and the panel counts the crashes.

---

## 7. Results (simulation; numbers are copied from the files named)

**Zero-shot base moments** (`results/zero_shot_moments/zero_shot_moments_test_id.json`). 200 test windows, 128 episodes; rows Meta-L never trained on.

| Model | RMSE (N·m) [95% CI] | Pitch (N·m) |
|---|---|---|
| Deployed nominal (URDF + 0.15 kg guess) | 0.325 [0.291, 0.364] | 0.323 |
| π̂, all 27 parameters | 0.132 [0.119, 0.146] | 0.112 |
| π̂, mirror-symmetric | 0.117 [0.104, 0.131] | 0.112 |
| **π̂, link 2 + payload (deployed)** | **0.017 [0.015, 0.019]** | 0.015 |
| True π with URDF base inertia (floor) | 0.004 [0.004, 0.005] | 0.003 |

Deployed π̂ vs nominal: better in 127/128 episodes, p = 1e-22. Base inertia barely matters here (the true-inertia variants are nearly identical).

**Closed loop, 10 seeds** (`results/pi_attitude/pi_attitude_eval.json`, `sweep_stats`). Flight mode, multisine with random phases, 15 s, RMSE from 2 s; paired by construction.

| Payload | Meta-L | Meta-L + π̂ | π̂ better in | Wilcoxon p |
|---|---|---|---|---|
| 0.0 kg | 2.9 cm | 2.6 cm | 8/10 | 0.064 (not significant: expected, no moment to fix) |
| 0.4 kg | 5.8 cm | 4.2 cm | 10/10 | 0.002 |
| 0.8 kg | 16.1 cm | 7.9 cm | 10/10 | 0.002 |
| 1.2 kg | 33.2 cm | 11.8 cm | 10/10 | 0.002 |

0.002 is the smallest p a two-sided Wilcoxon test with 10 pairs can give. Ridge crashed in 10/10 seeds at every payload; MLP + refit in 10/10 at 1.2 kg.

**Other runs** (same JSON, single runs):
- **Transient** (pick 1.2 kg at 6 s, drop at 12 s, seed 0): π̂ drone 8.5 cm (fallback gate 11.9) vs Meta-L 15.9 cm.
- **OOD presets**, Meta-L → Meta-L + π̂:

  | Preset | Meta-L | Meta-L + π̂ |
  |---|---|---|
  | Heavy drone, URDF not updated | 10.4 cm | 9.7 cm |
  | Heavy drone, URDF updated | 3.8 cm | 3.0 cm |
  | Arm links ×1.8 | 9.2 cm | 6.3 cm |
  | Fast 2× | 6.3 cm | 6.0 cm |
  | Everything OOD | 40.7 cm | 25.9 cm |

**Live demo, 80 s** (`live/runs/demo6.npz`; figure-8, 0.6 kg pick/drop, wind 2 N + gusts):

| Drone | RMSE |
|---|---|
| Nominal | 21.0 cm |
| Ridge, MLP, refit | crash |
| Meta-L | 9.4 cm |
| Meta-L + π̂ | **4.6 cm** |

**Prediction mode, OOD lab v1** (single runs, 8 s, rolling 2 s normalised error):

| Condition | Nominal | Ridge | MLP | Refit | Meta-L |
|---|---|---|---|---|---|
| In distribution | 0.73 | 0.12 | 0.45 | 0.025 | **0.008** |
| Payload 1.2 kg | 16.2 | 14.4 | 15.0 | **0.019** | 0.025 |
| + 2× speed | 15.6 | 13.3 | 11.9 | 0.165 | **0.055** |
| Point-to-point jumps | 0.80 | 0.46 | 0.64 | 0.254 | **0.058** |

MLP + refit beats Meta-L on payload with the training-like trajectory; Meta-L wins when shape or speed are out of distribution.

---

## 8. Design decisions, and the evidence that decided them

No decision below was taken on the reported test numbers. Keep it that way.

| Decision | Alternatives | Evidence | Decided on |
|---|---|---|---|
| π̂ reaches the attitude loop through a **MuJoCo copy** (not an analytic 3-row regressor) | extend `rb.py` with moment rows; payload-only guess | Fastest exact route. Verified: copy = true multibody on all 8 rows to machine precision; `Y_rb·π` matches the 5 rows to 2e-6; nominal copy = simulator's `attitude_id` exactly (0.0) | user's choice |
| **Mirror-symmetric π̂** | raw π̂ | Raw π̂ is worse than nominal on roll; the y-couplings are barely observable. Val: roll 0.059 → 0.020 N·m, better in 75/84 episodes (p = 9e-12) | validation windows |
| **No safety gate** (raw π̂ once the first window is full) | fallback to nominal while π̂ moves; low-pass 0.3 s | Dev seeds 100–102, pick/drop: fallback 11.8 cm, low-pass 8.8, raw 8.4 (plain Meta-L 16.1). Holding π̂ back delays a correction that already points the right way | dev seeds 100–102 |
| **Only link 2 + payload** from π̂ | all 27 parameters | Full π̂ **degraded after ~40 s** of a wind + pick/drop live flight (29.6 cm in 40–80 s vs Meta-L 10.6): base mass drifted to ~1.9 kg, traded against link 2, while moments stayed right. Payload-only gave 5.1 cm. Open loop on val: 0.015 vs 0.110 N·m | dev live flight; validation windows |
| π̂ drone shown as a **sixth lane** (not a toggle) | toggle; both; replace | Side-by-side comparison at the same instant | user's choice |
| Prediction mode keeps **5 models** | add `metal_pi` | The truth pilot flies that drone; attitude doesn't change force predictions | design |
| Safe limits at the **verified edge** (thrust ≤ 100 %, static torque ≤ 105 %) | 95 % / 90 % | The static torque estimate is conservative: the curated 1.2 kg preset reads 103 % and flies | GUI test |
| Presets bypass limits; knobs don't | — | Presets are curated and verified | design |
| Respawn **only in the GUI** | always | Evaluations must count a crash as a crash | design |

**Interpretation for the paper / talk.** The five rows observe the payload well and the base poorly. The identifiable part of π̂ is exactly the part that changes, and it is physically meaningful enough to drive a control loop it was never trained for. Open research question: prove which θ directions are excited, using the Fisher information of the support window.

---

## 9. Bugs found and lessons (do not reintroduce)

| # | Problem | Fix / rule |
|---|---|---|
| 1 | MuJoCo ignores runtime `body_ipos` / `body_iquat` on bodies compiled with a coincident inertial frame | Set `m.body_sameframe[b] = 0` (and `body_simple`, `dof_simplenum` if present) for any body whose inertia you edit at runtime. The first π̂ bridge was silently wrong by ~6e-3 N·m |
| 2 | Lab trajectories lacked the 1.5 m hover height (drones at z ≈ 0, floor contact) | `TrajGen.step` adds `Z0`; every number before the fix was discarded |
| 3 | The "true" pilot used the nominal attitude model (leaned 30 cm at 1.2 kg) | `PredictEngine.att_masses()` = true masses including payload |
| 4 | MuJoCo 4 API changes: `d.qM` → `d.M`, `mj_fullM` signature | Use `mj_drone.full_inertia(m, d, M)` |
| 5 | `viewer.set_texts` crashes on exit (MuJoCo 4.0.1) | 3D geom labels instead; `--texts` opt-in in `live_demo` |
| 6 | GLFW terminate races the viewer thread at exit (MuJoCo 3.x) | Close the viewer, wait, `os._exit(0)` |
| 7 | `plt.ion()` triggers a full panel redraw on every artist change | Never use `plt.ion()`; use `LabPanel.render()` (blitting) and set `_dirty` |
| 8 | Matplotlib default keymaps (`q` closes the panel, `l` toggles log) | Cleared in `LabPanel.__init__`; toolbar hidden |
| 9 | MuJoCo's 3D font is ASCII-only (`π̂` renders as garbage) | ASCII tags (`SHORT`, `overlay.tags_and_status`) |
| 10 | Live recording froze the loop on software OpenGL (1.2 s/frame in flight mode) | Render outside `v.lock()`; adaptive quality; stop with a message |
| 11 | MKL batched LU hang (`torch.linalg.solve`, 161×161 batches) in the benchmark | `torch.linalg.cholesky` + `cholesky_solve` |
| 12 | Respawn re-binding other drones' FF handles (`_make_ffs()` side effects) | `_make_ff(name)` is side-effect free |
| 13 | Ridge / MLP closed-loop crash suspected as a bug | It is genuine: verified open loop on the same data (algebraic loop on the controller's own thrust) |
| 14 | `--max-seconds` exit; `pkill -f` patterns killing the calling shell (ops) | Find PIDs first |

---

## 10. Conventions and invariants

- **Numbers.**
  - Report numbers only from result files (`results/*.json`, run logs). The README evidence tables were generated from those files by a fill script in the cloud workspace (not delivered); update them when results change.
  - Design decisions on **validation windows or dev seeds** (100–102, the live dev flight); report on **test windows / seeds 0–9**.
- **Rows and frames.** `SEL = [0, 1, 2, 6, 7]`. Base moments are rows 3:6, in the **body frame**; the free-joint angular state is in the body frame, linear in the world frame.
- **π layout and conversion.** Always go through `pi_attitude.pi_to_bodies` / `set_pi`, never hand-edited MuJoCo fields. The payload is lumped into link 2 in π.
- **Physics checks.** After any change to physics or the controller, rerun `python live/check_mujoco.py` (must print `ok: True`) and the π round-trip test (§11).
- **Evaluations** use `respawn = False`; the GUI uses `respawn = True`.
- **3D labels are ASCII.** Matplotlib text can be Unicode.
- **Panel code.** No `plt.ion()`. Static changes call `sync_widgets()` / `refresh_ood()` (they set `_dirty`). The live plots are only `ax1`, `ax2`, `ax3`.
- **Threads.** Viewer keys arrive on the viewer thread; push them onto `App.queue` and act in the main thread.
- **Offscreen GL** uses its own EGL context; do not rely on `MUJOCO_GL` after `import mujoco`.
- **Exit** through `os._exit(0)` at the end of `run_gui` (MuJoCo 3.x GLFW race).

---

## 11. How to run and test

```bash
cd MetaL_benchmark_viz                                       # the repo folder
python live/check_mujoco.py                                  # physics gate: ok: True
# headless smoke test of the lab (no windows; exercises story, modes, presets, extreme, offscreen render):
python live/ood_lab.py --script "0:next;0.5:next;1:mode=flight;1.5:preset=Everything OOD;2:normal;2.5:extreme;3:back" \
       --video /tmp/smoke.mp4 --duration 4 --fps 4
# GUI with a script and auto-exit (prints the timing line):
python live/ood_lab.py --script "0:next;3:mode=flight;6:preset=Heavy payload;9:normal" --max-seconds 15
# GUI test on a headless box:
Xvfb :98 -screen 0 2400x1200x24 & DISPLAY=:98 MPLBACKEND=QtAgg python live/ood_lab.py --max-seconds 15
# evidence:
python live/eval_pi_attitude.py --out results/pi_attitude             # ~15 min, one core
python live/eval_pi_attitude.py --skip sweep,ood                      # transient only
cd ../MetaL && python model_training/benchmark/zero_shot_moments.py --split val --data <datasets/oracle_pickdrop> \
   --model ../MetaL_benchmark_viz/results/oracle_demo/model_v2_oracle_s0.pt \
   --out ../MetaL_benchmark_viz/results/zero_shot_moments --viz-live ../MetaL_benchmark_viz/live
# six-drone demo:
python live/live_demo.py record --duration 80 --out live/runs/demo6.npz
python live/live_demo.py video live/runs/demo6.npz --fps 15 --out videos/live_closed_loop.mp4
```

**π̂ round-trip test** (sketch of the test that was run). For random base mass, link scale and payload:
1. Build `pi = RigidBody(cfg).pi_task(bm, m1, m2, pay, [0,0,0], cfg.base_com_body)`.
2. `AttitudeModel(cfg).set_pi(pi, base_inertia = cfg.base_inertia · bm / cfg.base_mass)`.
3. Compare `inverse(qpos, qvel, qacc)` against a `MuJoCoDrones(cfg, 1, floor=False)` with `set_masses` + payload mass, at random states. Expect about 1e-12; about 1e-3 if the reference's placeholder payload mass differs.
4. Rows `[0, 1, 2, 6, 7]` must equal `rbm.regressor(...) @ pi` to about 2e-6.

**Measured performance** (2-core cloud box, software OpenGL; the presentation laptop is **not measured**):

| What | Cost |
|---|---|
| Control tick, prediction mode | ≈ 8.6 ms (10 ms period) |
| Control tick, flight mode (6 lanes) | ≈ 12.5 ms |
| GUI (5-lane era, under Xvfb) | ≈ 0.6× real time |
| Panel full redraw / blit | ≈ 150 / 75 ms |
| Offscreen frame, flight, with / without shadows | 1.2 / 0.54 s (software GL; milliseconds on a GPU) |

---

## 12. Known issues and tech debt (start here)

1. **Respawn doesn't reset the ASMC attitude integral.** `FlightEngine._respawn` (lab.py ~line 594) zeroes `c.sig[j]` and `c.alpha_cmd[j]` but not `c.ieR[j]`. A respawned drone starts with a stale, clamped attitude integral. Fix: add `c.ieR[j] = 0.0`.
2. **Stale docstring.** The `lab.py` module docstring still says "six drones … drones 1–5"; it is now 7 (prediction drone + 6 lanes).
3. **Real-time speed on the presentation laptop is unknown.** Check the `ood_lab timing:` line. Below 0.8×, use `--panel-hz 1`, close apps, or drop a lane. The flight tick exceeds the 10 ms control period on slow CPUs. Levers: stagger the two Meta-L adaptations (`k % 10` phases), lower the overlay Hz, parallelise physics and adaptation.
4. **Record is untested on the PC.** It needs GPU EGL (or OSMesa, slow). On a slow machine it stops with a message.
5. **Story scene 9's caption hardcodes "2.8×"**; recompute it from `pi_attitude_eval.json` if the results change.
6. **Evidence scope.** Multi-seed covers only the multisine family, a payload sweep and a static payload. Transient and OOD presets are single runs. Wind is not in the lab. Statistics beyond 10 seeds are not done.
7. **`zero_shot_moments.py`** needs the oracle dataset, which is not on the PC (§2).
8. **3D framing.** Flight lanes look small (camera 12.6 m away). In the delivered `live_closed_loop.mp4`, the rightmost tag is cut at the frame edge (the camera was widened after that render).
9. **Leftovers.** `ood_report` / `Lab.ood()` (the old text table) are no longer used by the panel. The `F_nom` log key is created but never filled. The `--tour` help says 90 s while the script ends at 64 s.
10. **Wind and arm geometry are not lab knobs.** Wind exists in `live_demo` (`Events`). Arm length changes the kinematics behind `rb.py` / the MuJoCo XML, and the trained models, so it needs more than a slider.

---

## 13. Next steps (prioritised suggestions)

1. Fix §12.1 and §12.2; re-run the headless smoke test; re-run `eval_pi_attitude.py --skip sweep,ood` to confirm nothing moved.
2. Measure real time on the presentation laptop; optimise the flight tick if it is below 0.8×.
3. **Research: identifiability.** Fisher information / condition number of the support-window regressor per θ direction. Show formally that base parameters are weakly excited and the payload strongly; relate it to the payload-only finding.
4. **Research: moment rows.** Either extend the learned residual to base moments (train on 8 rows; the oracle shards would need moment labels), or derive the analytic 3-row regressor so π̂ can be evaluated without MuJoCo.
5. **Evidence breadth.** Multi-seed over all families, a transient sweep (pick/drop at several masses), and wind on; report with CIs.
6. **Lab features.** Wind knob (gust model in both engines); follow-camera in prediction mode; per-scene camera presets for story mode; an auto-play story; a crash-free "safe preview" of a setting before applying it.
7. **Packaging.** Add `pyqt5` (or Tk) and `imageio-ffmpeg` to `requirements.txt`; a one-line launcher; maybe a single-window app (Qt with an embedded offscreen MuJoCo image) for projectors.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **H** | Residual generalized force on the 5 model rows (τ − M̄χ̈) |
| **M̄** | Nominal mass matrix rows |
| **π / π̂** | True / identified rigid-body parameters (27) |
| **θ** | Meta-L's 38 adapted parameters |
| **c** | Context from the encoder |
| **Support / query** | Adaptation window (1 s) / evaluation window (0.5 s) |
| **Nominal attitude model** | URDF masses + 0.15 kg payload guess, used by the deployed attitude loop |
| **π̂ drone / `metal_pi`** | Meta-L whose payload part of π̂ drives its attitude model |
| **Training band** | Range seen in the AM_oracle training flights (`training_ranges.json`) |
| **Extreme** | Unlocks knob values past the flyable limit |
