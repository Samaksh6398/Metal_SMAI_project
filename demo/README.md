# demo/ — Meta-L in closed loop: the OOD lab and the six-drone demo

Every drone runs your deployment stack (`MetaL/runtime.py`): sensor noise, the deployed filters, and the ASMC controller. Only the feed-forward model differs between drones, plus one drone whose attitude loop also uses Meta-L's identified parameters.

| Drone | Feed-forward | Adapts in flight |
|---|---|---|
| 0 Nominal physics | URDF rigid body | no |
| 1 Ridge regression | benchmark model, oracle-trained | no |
| 2 MLP 2×160 | benchmark model, oracle-trained | no |
| 5 MLP + refit | benchmark model; output layer re-fitted on the last 1 s every 0.1 s | yes |
| 9 Meta-L v2 | `adapt_rbc` on the last 1 s every 0.1 s, then the package's physical projection | yes |
| 9+ Meta-L + π̂ attitude | the same Meta-L feed-forward; its identified payload parameters **also** drive the attitude loop's inverse dynamics | yes |

The trained models in `../results/oracle_demo/` are unchanged. The MuJoCo body matches `rb.py`: `python demo/check_mujoco.py` runs your `MetaL.checks.convention_check`, which passes with zero residual.

## Install (once, on the presentation laptop)

```bash
sudo apt install libxcb-cursor0 libegl1 libosmesa6 fonts-noto-core   # Qt windows, offscreen MuJoCo, UI font
conda env create -f environment.yml           # from the repo folder; env "metal_viz" (or: conda env update -f environment.yml --prune)
conda activate metal_viz                      # Python 3.10; sets PYTHONNOUSERSITE=1 (also keep PYTHONPATH empty)
python demo/check_mujoco.py                   # physics gate: must print "ok: True"
```

## The Qt app (for the talk)

```bash
cd MetaL-SMAI                                # the repo root
python demo/ood_lab_qt.py                     # laptop + projector: audience view on the projector, console on the laptop
python demo/ood_lab_qt.py --layout single     # one window (automatic when only one screen is connected)
python demo/ood_lab_qt.py --tour              # the scripted story drives the knobs
```

- **Audience view:** story caption, 3D view (drag to rotate, right-drag to pan, scroll to zoom, double-click to re-frame), OOD headline and gauges, error over time, ranking, identified mass.
  - In flight mode, the error plot is scaled to the models that are still tracking. Off-scale models are tagged `▲ MLP 1.97 m`; crashes show as `✗`, with a ribbon for the down time.
  - Click a ranking row to hide or show that model. Pause (space), then hover the error plot to read exact values.
- **Console (laptop):** story navigator with the speaker caption, every control, gauges, and a live preview of what the projector shows.
- **Keys (any window):** the same as below, plus `T` theme (dark / light), `F11` fullscreen, `F2` swap screens, `F3` one / two windows, `Ctrl+Q` quit.
- **Ctrl+C in the terminal** quits gracefully: the recording is finalised and the sim process stops.
- **Safety clip (`C`, on at start; `--clip off`)**: in flight mode, Ridge, MLP and MLP + refit may correct URDF physics by
  at most ±2σ of their training data, so they stop crashing (126 → 5 of 180 flights, `results/safety_clip/`). The
  clip overrides them ~90 % of the time (ranking: `CLIP 92%`), and they then track worse than plain URDF physics.
  Meta-L is never clipped. Story scene 8 shows the raw crash (clip off), scene 9 switches the clip on.
- **Record (`9`)** saves the audience view to `videos/recordings/`. It lowers the 3D frame rate from ~29 to ~19 fps while on.
- **Speed:** the physics runs in its own process. The badge at the top-left of the 3D view shows the measured sim speed; on this laptop it is about 0.55–0.7× real time.

`python demo/ood_lab.py` (below) is the original two-window app, kept as the fallback.

## The OOD lab: let the professor drive

```bash
cd MetaL-SMAI                                # the repo root
python demo/ood_lab.py                        # MuJoCo window + control panel; anyone can change anything
python demo/ood_lab.py --tour                 # a scripted story drives the knobs (you narrate)
```

### Two modes

- **Prediction (`1`).** One drone is flown by the true model, including its attitude model, so it stays on its path whatever the knobs say. All five models predict its residual force live from the same measured signals. This isolates the models from the controller.
  - Black arrow at the drone: the true force beyond the URDF model. Coloured arrows: each model's guess.
- **Flight (`2`).** Six drones, one per model, each with its model as its own feed-forward. Crashed drones respawn after 3 s, and the panel counts the crashes (✗n, ↻ = respawning).

### The panel

| Area | What it does |
|---|---|
| **Left: controls** | |
| Mode | Switches between the two modes. |
| Trajectory | Six shapes; only the multisine is training-like. |
| Knobs | Speed, drone mass, payload, arm-link mass. Green band = the range seen in training. Red zone = beyond what even the true model can fly. |
| URDF update | Gives the physics models the new drone and arm masses. The payload stays unknown, as in reality. |
| Extreme | Unlocks the red zones. |
| BACK TO NORMAL (`0`) | Restores in-distribution settings, a clean flight, and turns Extreme off. |
| Presets | Four curated out-of-distribution scenes, all verified to fly. |
| Reset / Pause / ● Record | |
| **Right: readouts** | |
| Headline | IN DISTRIBUTION, AT THE EDGE or OUT OF DISTRIBUTION, naming the worst factors. |
| Gauges | One per factor, against its training band: trajectory shape, speeds, masses, thrust needed, torque needed. |
| Live plots | Error over time, error per model now, and Meta-L's identified mass against the truth. |

Keys work in both windows:

| Key | Action |
|---|---|
| `1` / `2` | prediction / flight mode |
| `3` or space | pause / resume |
| `4` | reset the flight |
| `5` `6` `7` `8` | presets: heavy payload (1.2 kg), heavy drone (3.0 kg), fast (2×), everything OOD |
| `0` | back to normal |
| `9` | record on / off |
| → or PageDown | story: next scene (a presentation clicker works) |
| ← or PageUp | story: previous scene |

Letter keys stay with MuJoCo (rendering flags). Mouse: left-drag rotates, right-drag pans, scroll zooms.

**Story mode** (◀ ▶ in the panel). Ten scenes. Each one sets the complete state, so you can jump back and forth. Each shows a caption to speak to: in distribution → payload 1.2 kg → + 2× speed → heavier drone → URDF updated → new trajectory shape → heavier arm links → closed loop → closed loop at 1.2 kg (Meta-L vs Meta-L + π̂) → "your turn".

**● Record** saves the 3D view (following your camera, with the overlays) next to the panel. Output goes to `videos/recordings/ood_lab_<date>_<time>.mp4`.
- It renders offscreen with its own EGL context, so it needs a GPU driver.
- On a slow machine it first drops shadows, then frame rate. If it still can't keep up (software OpenGL), it stops with a message instead of freezing the demo. Use OBS then, or `--tour --video` for an offline render.

**Timing.** On exit the lab prints `ood_lab timing: sim/real …x`. Below about 0.8×, close other apps or use `--panel-hz 1`. The panel scales to the screen; override with `--ui-scale 1.3`.

## Meta-L's identified parameters in the attitude loop (π̂ → attitude)

**Why.** The learned residual covers five rows: Fx, Fy, Fz, arm1, arm2. The base moments are handled by the attitude loop's own inverse dynamics. The deployed controller computes those from a nominal model: URDF masses plus a fixed payload guess (`att_payload_guess` = 0.15 kg). A heavy payload on the arm therefore leaves an unmodelled moment, and every drone leans, Meta-L included.

**How** (`pi_attitude.py`). Meta-L already identifies the rigid-body parameters π (27 numbers, `rb.py`).
1. **π̂ goes into a one-drone MuJoCo copy.** Each body gets its mass, CoM and inertia from π̂, so MuJoCo computes the three base-moment rows exactly. π has no base rotational inertia (the five rows cannot observe it), so that comes from the URDF.
2. **Mirror symmetry.** π̂ is averaged with its mirror image about the arm plane (`symmetrize_pi`). The y-couplings are barely observable and only add spurious roll.
3. **Only link 2 + payload.** Only that part of π̂ is used (`payload_part`). Base and link 1 come from the URDF, or from the updated URDF if the toggle is on.
4. **Timing.** π̂ is used raw, as soon as the first 1 s support window is full; before that, the nominal model.

**Verification.**
- The copy built from π matches the true multibody on all 8 rows to machine precision.
- Your regressor `Y_rb·π` agrees on the five model rows to 2e-6.
- The nominal copy equals the simulator's attitude model exactly (0.0).
- A MuJoCo detail that silently broke the first version: bodies compiled with a coincident inertial frame ignore runtime changes to `body_ipos` / `body_iquat` unless `body_sameframe` is cleared.

**Design decisions, and the data that decided them** (none on the test numbers below):

| Decision | Evidence | Where decided |
|---|---|---|
| Mirror symmetry | Roll error 0.059 → 0.020 N·m, better in 75/84 episodes | validation windows |
| No safety gate | Falling back to nominal while π̂ moves was worse: 11.8 cm vs 8.4 cm raw (plain Meta-L 16.1) | dev seeds 100–102, pick 1.2 kg / drop |
| Link 2 + payload only | Full π̂ degraded after ~40 s of a wind + pick/drop flight (29.6 cm in 40–80 s); payload-only gave 5.1 cm. Open loop: 0.015 vs 0.110 N·m | dev live flight; validation windows |

### Evidence

**1. Zero-shot base moments.** Open loop, on the leaderboard's 200 test windows (128 episodes, seed 4321). These are rows Meta-L never trains on. Labels are rebuilt in MuJoCo from the true task parameters (the shards store only five rows). Script: `MetaL/model_training/benchmark/zero_shot_moments.py`.

| Base-moment model | RMSE (N·m) [95% CI] | roll / pitch / yaw (N·m) |
|---|---|---|
| Deployed nominal model (URDF + 0.15 kg guess) | 0.325 [0.291, 0.364] | 0.027 / 0.323 / 0.017 |
| π̂, all 27 parameters | 0.132 [0.119, 0.146] | 0.060 / 0.112 / 0.007 |
| π̂, mirror-symmetric | 0.117 [0.104, 0.131] | 0.017 / 0.112 / 0.005 |
| **π̂, link 2 + payload only (as deployed)** | 0.017 [0.015, 0.019] | 0.006 / 0.015 / 0.001 |
| True π (URDF base inertia): floor | 0.004 [0.004, 0.005] | 0.002 / 0.003 / 0.000 |

True base-moment RMS: 0.081 / 0.599 / 0.031 N·m (roll / pitch / yaw).
π̂ (link 2 + payload) vs the nominal model: better in 127/128 episodes, error ratio 0.048, Wilcoxon p = 1.0e-22. CIs: bootstrap over episodes.

**2. Closed loop, multi-seed.** Flight mode, multisine reference, 10 seeds (new reference phases per seed), 15 s each, RMSE from t = 2 s. All drones fly every run, so Meta-L and Meta-L + π̂ are paired. Script: `demo/eval_pi_attitude.py`.

| Payload | Meta-L (cm) | Meta-L + π̂ (cm) | Difference [95% CI] | π̂ better in | Wilcoxon p | Crashes: ridge / MLP / refit |
|---|---|---|---|---|---|---|
| 0.0 kg | 2.9 | **2.6** | 0.2 [0.0, 0.4] | 8/10 | 0.064 | 10 / 4 / 0 of 10 |
| 0.4 kg | 5.8 | **4.2** | 1.6 [1.5, 1.8] | 10/10 | 0.002 | 10 / 8 / 0 of 10 |
| 0.8 kg | 16.1 | **7.9** | 8.2 [8.0, 8.3] | 10/10 | 0.002 | 10 / 3 / 3 of 10 |
| 1.2 kg | 33.2 | **11.8** | 21.4 [21.2, 21.7] | 10/10 | 0.002 | 10 / 8 / 10 of 10 |

With 10 pairs, p = 0.002 is the smallest p a two-sided Wilcoxon test can give.

**3. Single runs.** Pick 1.2 kg at 6 s, drop at 12 s (seed 0):

| π̂ drone | RMSE (cm) | Mean error 0–2 s after pick | Mean error 0–2 s after drop |
|---|---|---|---|
| raw pi-hat (default) | 8.5 | 13.9 | 13.9 |
| fallback gate (ablation) | 11.9 | 22.9 | 15.4 |
| Meta-L (nominal attitude), same flight | 15.9 | 25.3 | 16.2 |

OOD presets (illustrative):

| Condition | Nominal | Ridge | MLP | MLP + refit | Meta-L | Meta-L + π̂ |
|---|---|---|---|---|---|---|
| Heavy drone 3.0 kg (URDF not updated) | 55.9 | crash | crash | 101.5 | 10.4 | 9.7 |
| Heavy drone 3.0 kg (URDF updated) | 13.6 | crash | 135.4 | 93.7 | 3.8 | 3.0 |
| Arm links x1.8 | 35.0 | crash | 138.3 | 116.5 | 9.2 | 6.3 |
| Fast 2x, payload 0.3 | 16.1 | crash | crash | 95.3 | 6.3 | 6.0 |
| Everything OOD | 105.4 | crash | crash | crash | 40.7 | 25.9 |

Values are RMSE in cm.

**4. Live demo, 80 s** (vertical figure-8, 0.6 kg pick/drop, wind 2 N + gusts, two cycles): Meta-L 9.4 cm, Meta-L + π̂ attitude **4.6 cm**, nominal physics 21.0 cm. Ridge, MLP and MLP + refit crash. Full line: `RMSE (cm, t >= 2 s): 0 Nominal physics: 21.0, 1 Ridge regression: crashed, 2 MLP 2x160: crashed, 5 MLP + refit: crashed, 9 Meta-L v2: 9.4, 9+ Meta-L + π̂ attitude: 4.6`

**Reproduce:**

```bash
python demo/eval_pi_attitude.py --out results/pi_attitude                     # ~15 min, one core
python MetaL/model_training/benchmark/zero_shot_moments.py --split test_id \
   --data datasets/oracle_pickdrop --model results/oracle_demo/model_v2_oracle_s0.pt \
   --out results/zero_shot_moments --viz-live demo
```

## The six-drone demo (`live_demo.py`)

```bash
python demo/live_demo.py                      # LIVE: MuJoCo window + dashboard (six drones; --methods for a subset)
python demo/live_demo.py play demo/runs/demo6.npz --loop                     # SAFE: replay of the 80 s recording
python demo/live_demo.py video demo/runs/demo6.npz --out videos/live_closed_loop.mp4
```

**Scripted events** (repeat every 40 s): pick up 0.6 kg at 6 s; wind 2 N + gusts at 14 s; drop at 22 s; wind off at 30 s.

**Keys:** `1` pick/drop now, `2` wind on/off, `3` pause, `4` reset, `7` / `8` slower/faster, `9` back to the script.

`runs/demo.npz` is the earlier five-drone recording, which still plays.

## What to say, and what to be ready for

- **Global ML models fail at the first OOD knob, and some fail even in distribution.** A 1.2 kg payload multiplies their prediction error 33–120×. In closed loop, ridge crashes in every seed at every payload: it learned the controller's own thrust, an algebraic loop.
- **Meta-L identifies physics, so physics can use it.** Its π̂ predicts the three base moments it never trained on: 0.017 vs 0.325 N·m for the deployed nominal model (19× smaller RMSE, better in 127/128 episodes). Fed into the attitude loop, it cuts tracking error at 1.2 kg from 33.2 to 11.8 cm (10 seeds, better in 10/10).
- **Be ready: the full π̂ was worse.** Base and link-1 estimates drift in closed loop and are traded against link 2. Only the payload part is reliable. That is a finding about identifiability, not a tuning choice: the five rows observe the payload well and the base poorly.
- **Be ready: MLP + refit is strong in open-loop prediction.** It beats Meta-L at 1.2 kg on the training-like trajectory (0.019 vs 0.025). Meta-L wins once shape or speed are out of distribution, and in closed loop.
- **Not covered:** wind and arm geometry as lab knobs (wind is in `live_demo.py`), and statistics beyond 10 seeds of one reference family.

## Files

| File | What |
|---|---|
| `ood_lab.py` | The OOD lab app: windows, keys, story mode, recorder, `--tour`, `--script`, `--video` |
| `lab_panel.py` | The lab's control panel (theme, gauges, live plots) |
| `lab.py` | Lab engine: trajectories, conditions, training ranges, actuator limits, prediction and flight engines, presets |
| `pi_attitude.py` | π̂ → attitude: conversion, attitude models, Meta-L + π̂ feed-forward, payload part, gate (ablation) |
| `eval_pi_attitude.py` | Closed-loop evidence for π̂ → attitude (multi-seed sweep, OOD runs, transient) |
| `live_demo.py`, `flight.py`, `overlay.py` | The six-drone demo |
| `mj_drone.py` | MuJoCo model of the oracle robot, with the deployment stack's force model |
| `check_mujoco.py` | Physics gate |
| `training_ranges.json` | Training envelope from the oracle data |
