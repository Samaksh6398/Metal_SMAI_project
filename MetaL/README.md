# MetaL: the Meta-L model package

Meta-L predicts the forces a drone with a 2-DOF arm feels but its simple rigid-body model does not explain (arm
reaction, payload, drag, wind) so the controller can cancel them before the drone drifts. It is **physics-structured**
(the answer is built from the robot's equations of motion), **learned** (a small transformer reads the situation and
sets priors) and **adaptive** (38 physical parameters are re-estimated every 10 ms in flight).

```
H  =  τ − M̄·χ̈   =   Y_rb(state) · π_tot(θ)   +   Y_d(state) · k(c, θ)
      └ the missing force ┘   └ rigid-body physics ┘   └ drag + friction ┘
```

- **χ = [x, y, z, a₁, a₂]**: the 5 model rows: drone position (3) and the arm's two joint angles (2).
- **τ**: the force/torque the controller applied on those rows; **M̄**: the nominal mass matrix; **χ̈**: measured acceleration.
- **H**: what is left over: the force the textbook model `τ = M̄·χ̈` misses. Meta-L's output is the prediction **Ĥ**.

The model flown on the real drone is **model v1** (`model.py`); **model v2** (`model_rbc.py`) is a variant built on it.
(The block diagram `docs/model_inputs_and_parts.png` of the original workspace is not part of this repo; slides 10, B4 and B8 of
[the presentation](../docs/Meta-L_Final_Evaluation.pdf) show the same parts.)

---

## 1. The idea in three layers

| Layer | What it does | Learned? | File |
|---|---|---|---|
| **Physics** | The rigid-body equations of the drone + 2-link arm, written so they are **exactly linear** in 27 physical parameters π (masses, first moments, inertias, a constant wind force). A second, fixed matrix does the same for 10 drag / friction coefficients k. | No: fixed maths | `rb.py`, `model.py` (`Yd`) |
| **Learned prior** | A causal transformer reads the last 0.25 s of motion and outputs a 6-number context c. From c it sets the drag prior k̄(c); the model also stores a learned default θ̄ for all 38 parameters and 7 learned "trust strengths" μ. | Yes: stored in the `.pt` checkpoint | `model.py` (`Encoder`, `MetaL`) |
| **Online adaptation** | An estimator starts from the prior and corrects the 38 parameters every tick so the predicted force matches the measured one. This is how a payload is found in flight without being told its mass. | No weights; its strengths μ are learned | `estimator.py` (`IVKalman`) |

Why this split: the physics makes the model's outputs **physically meaningful** (the payload comes out in kg) and keeps it
from learning nonsense; the learned prior tells the estimator **where to start and how much to trust that start**; the
estimator handles **what changes during a flight** (picking up and dropping a payload, wind).

---

## 2. The 38 parameters θ

```
θ (38) = θ_π (27)              θ_p (1)      θ_k (10)
         └ base (4)            payload      └ drag: linear 3, quadratic 3
           link 1 (10)                        arm friction: viscous 2, Coulomb 2
           link 2 (10)
           wind (3)
```

Stored as scaled deviations from the nominal robot, turned into physical values by
- `MetaL.pi_tot(θ)`: **π_tot = π_URDF + S_π·θ_π + v_p·p_scale·θ_p** (27 inertial parameters). `v_p` is the fixed
  direction a point mass in the gripper adds to link 2, so one number (the payload in kg) moves link 2's mass, first
  moment and inertia consistently.
- `MetaL.k_tot(k̄, θ)`: **k = k̄(c) + K_nom·θ_k**, clipped at 0 (drag and friction can't be negative).

First moments (mass × centre-of-mass offset) are used instead of CoM positions because they keep the equations linear.
Every estimate is projected back to a physically possible body: positive masses within bounds, payload in
[0, payload_max], pseudo-inertia ≥ 0 (`model.py`: `bound_masses`, `project_pi`, `project_theta`).

---

## 3. One control tick, in flight (every 10 ms)

```
 sensors ──► measurement layer ──► three streams ─┬─► encoder ─► c ─► k̄(c) ──┐
                                                  │                θ̄, μ ─────┼─► prior
                                                  ├─► physics regressors Φ ───┼──────────┐
                                                  └─► measured label H_meas ──┘          ▼
                                                                          IV-Kalman estimator ─► θ̂
                                                                                                  │
                         PX4 ◄── adaptive sliding-mode controller ◄── Ĥ = Y_rb·π_tot(θ̂) + Y_d·k ◄─┘
```

| # | Step | Input → output | Where |
|---|---|---|---|
| 1 | **Measure** | raw mocap / gyro / servo signals → filtered state, measured accelerations χ̈, ω̇ (30 Hz low-pass + kinematic Kalman filter). The *same* filters are used to build the training data. | `measurement.py` `MeasurementLayer`, `filters.py` |
| 2 | **Stream 1: encoder input** | last 25 ticks of z = [R (9), v (3), ω (3), a (2), ȧ (2)] (v2: + thrust, arm torques, previous acceleration = 27) → normalised by the dataset's mean/std | `MetaL.latent`, `Norm` |
| 3 | **Context** | 25 × 19 → **c ∈ ℝ⁶**. Causal transformer: 2 layers, width 32, 2 heads, banded attention window 13 per layer (receptive field exactly 25 ticks), learned relative-position bias | `Encoder`, `BandedAttention` |
| 4 | **Drag prior** | c → MLP 6→64→64→10 → **k̄(c) = K_nom·softplus(g(c) + b₀) ≥ 0** | `MetaL.kbar` |
| 5 | **Stream 2: physics** | current state + χ̈ → regressor **Φ** (5 × 38): Y_rb (5 × 27) for the bodies, Y_d (5 × 10) for drag and friction | `rb.py` `RigidBody.regressor`, `model.py` `Yd`, `MetaL.cols` |
| 6 | **Stream 3: label** | last command τ and χ̈ → **H_meas = τ − M̄·χ̈**, the missing force as measured | `MeasurementLayer.finish` |
| 7 | **Adapt** | prior (θ̄, k̄, μ) + Φ + H_meas → **θ̂**. Kalman update `θ ← θ + s·K·(H_meas − Φθ)`; instruments from commanded accelerations (noise can't bias θ), weak-instrument switch, dead zone, covariance cap, per-group forgetting (payload 1 s, wind 5 s, links 30–60 s), physical projection every 10 ticks | `estimator.py` `IVKalman.step` |
| 8 | **Predict** | θ̂ → **Ĥ = Y_rb·π_tot(θ̂) + Y_d·k(c, θ̂)** (3 forces + 2 arm torques) | `runtime.py` `MetaLFF.feedforward` |
| 9 | **Control** | Ĥ + target → `s = ė + Λe`, `τ = M̄·χ̈_r + Ĥ − M̄·(K_D·s + σ·s/(|s|+φ))` → thrust + desired attitude (+ arm torque feed-forward) | `controller.py` `ASMC` |
| 10 | **Fly** | thrust + body rates → PX4's rate loops → motors; the next tick starts at step 1 | PX4 |

`runtime.py` `Runtime.step` runs steps 1–9 in simulation. On the drone the same model runs in its own process
(`flight_tests/hardware/metal_worker.py`, with a C rigid-body regressor `fast_rb.c` to hold 100 Hz); the flight
controller is `flight_tests/hardware/asmc.py`. `runtime.py` also has baselines behind the same interface:
`NominalFF` (URDF model only), `DOBFF` (disturbance observer), `OracleModelFF` (true parameters, the reference).

---

## 4. How the model is trained (meta-learning)

Training teaches the model to be **a good starting point for the estimator**, not to predict H directly. Each training
step imitates "adapt on a little flight data, then predict what comes next" (`model.py` `train`):

| Step | What happens | Function |
|---|---|---|
| 1 | Sample a batch of windows from random drones: 72 ticks of history, a **support** part (0.5, 1 or 2 s) and a **query** part (0.5 s) right after it | `train` |
| 2 | Run the encoder, build the regressors and labels on the window | `stretch_terms` |
| 3 | **Adapt** θ on the support part only: instrumental-variable ridge regression from the learned prior, `θ = θ̄ + (ΨᵀΦ/n_ref + diag μ)⁻¹ Ψᵀ r / n_ref` (Φ measured regressor, Ψ instruments from commanded accelerations, μ the learned trust strengths) | `adapt`, `iv_solve`, `switch_instruments` |
| 4 | **Predict** the query part with the adapted θ | `predict` |
| 5 | **Loss** = mean squared query error, each row divided by its label std; + a smoothness term on c (λ_tv 0.02); + a payload **adversary** with gradient reversal (λ_adv 0.5) so c does not encode the payload, which must then go through θ_p | `train`, `GradRev` |
| 6 | Adam (lr 2e-3, cosine schedule, gradient clip 1.0) updates the encoder, g, θ̄ and log μ together | `train` |

Gradients flow **through the adaptation step**, so the prior θ̄, k̄(c) and the strengths μ are learned to be what makes
the *estimator* predict well, which is what happens in flight.

Training data come from thousands of simulated drones that differ at once (masses, inertias, CoM, payload, drag, arm
friction, wind), flown with sensor noise and the deployed filters:

| Model | Data | Training |
|---|---|---|
| v1 (on the drone) | 10k drones × 10 s, Lee controller + multisine excitation, payload 0–0.3 kg (`datasets/drone_10k`) | 1,500 steps, batch 12 (`train/train_model_v1.py`) |
| v2 | 30k drones × 60 s, trajectory library, pick + drop mid-flight, payload 0–0.8 kg, wind (`datasets/drone_30k_pickdrop`, sharded) | 15,000 steps, best-on-validation checkpoint (`train/train_model_v2.py`) |

---

## 5. Model v1 vs model v2

| | v1 (`model.py` `MetaL`) | v2 (`model_rbc.py` `MetaLRBC`) |
|---|---|---|
| Encoder input | 19: motion only, cannot see mass | 27: + thrust, arm torques, previous measured acceleration, so mass = force ÷ acceleration is visible |
| Context sets | drag prior k̄(c) only | drag prior **and** the rigid-body prior: base mass + CoM, and per link a pseudo-inertia J = L·Lᵀ (always physical) |
| Estimator starts from | one learned constant θ̄ | θ̄(c), which moves with the situation |
| Payload in c | kept out by the adversary | must be in c (no adversary) |
| Extra loss | — | smoothness of the rigid-body prior (λ 0.01) |
| Learned weights | 24,594 | 29,705 |

`model_rbc.py` `load_any(path)` loads either kind of checkpoint.

---

## 6. File-by-file

### Core model (`MetaL/`)

| File | Role |
|---|---|
| `config.py` | `RobotConfig`: every robot-dependent number (masses, link geometry, URDF inertias, drag / friction nominals, filter and controller gains, payload and mass bounds). Loaded from `robots/tarot/*.json`. |
| `rb.py` | `RigidBody`: the rigid-body regressor `Y_rb` (5 × 27) of base + 2-link arm, nominal π, its scales, the payload direction `v_p`, and M̄. |
| `model.py` | Model v1: drag regressor `Yd`, `Encoder` (banded-attention transformer), `MetaL` (k̄(c), θ̄, μ, π_tot, k_tot), checkpoints, physical projection, the IV window solver (`iv_solve`, `relevance`, `switch_instruments`), `stretch_terms` / `adapt` / `predict`, and the meta-training loop `train`. Also `Split` / `Norm` (single-file datasets). |
| `model_rbc.py` | Model v2: `MetaLRBC` (27-input encoder + rigid-body prior head), `adapt_rbc`, `load_any`. Adds to `model.py`, changes nothing in it. |
| `estimator.py` | `IVKalman`: the online estimator used in flight (batched, float64). |
| `measurement.py` | `SensorModel` (adds real-sensor noise, simulation only) and `MeasurementLayer` (the filters + labels that run on the robot). |
| `filters.py` | 30 Hz low-pass, steady-state kinematic Kalman filter, the consistent filter applied to labels and regressors alike (batch numpy for datasets, streaming torch for deployment, identical numbers). |
| `controller.py` | `ASMC`: adaptive sliding-mode controller with model feed-forward + SO(3) attitude loop; `BaseInertiaID`. |
| `runtime.py` | `Runtime`: one call per control tick (measure → adapt → feed-forward → control), and the feed-forward variants `MetaLFF`, `NominalFF`, `DOBFF`, `OracleModelFF`. |
| `checks.py` | `convention_check`: run first on a new simulator adapter; with known parameters the measured label must equal the model, otherwise it names the frame / sign / ordering bug. |

### Making the data (`dataset_collection/`)

| File | Role |
|---|---|
| `collect_pickdrop_v1.py` | Collector for v1's data: one payload per episode, HDF5 logs. |
| `collect_pickdrop_v2.py` | Collector for v2's data: 60 s episodes from the trajectory library, picks and drops mid-flight, arm always moving, wider wind. |
| `trajectory_library.py` | Drone + arm trajectory families (circle, Hilbert, pick-and-place, Lorenz, steps, …) chained into long episodes. |
| `controllers.py` | Controllers that fly the collection (Lee SE(3), Aerial Gym's Lee, nominal ASMC) and the v1 collection loop. They shape the motion, never the labels. |
| `builder.py`, `build_dataset.py` | Logged true trajectories (HDF5) → training npz, with the sensor model and the same filters as in flight. |
| `make_keep_list.py` | Drops episodes the collector flew badly (tilt ≥ 60° or drift ≥ 2 m) from a sharded dataset. |
| `sim/adapter.py` | The simulator interface (state / command conventions every adapter must honour). |
| `sim/aerialgym_adapter.py` | Aerial Gym (Isaac Gym) adapter: a different drone per environment, payload pick / drop, wind. |
| `sim/isaac_adapter.py`, `sim/sim_setup.py` | Plain Isaac Gym adapter template; shared environment construction. |
| `sim/scenario.py` | Task randomisation, reference trajectories, wind / gusts. |
| `collection_run_files/` | `drone_10k_collect.sh`, `drone_30k_pickdrop.sh`: the full collection pipelines. |

### Training, validation, testing (`model_training/`)

| File | Role |
|---|---|
| `train/train_model_v1.py` | Train v1 on a single npz (the 10k model on the drone). |
| `train/train_model_v1_sharded.py` | Train v1 on the sharded 30k data. |
| `train/train_model_v2.py` | Train v2 (rigid-body prior head, smoothness penalty). |
| `train/train_with_valcurve.py` | v1 training with a validation curve at every log point. |
| `shard_windows.py` | Shards → fixed-length windows → window loss, shared by training, validation and testing. |
| `validation/validate.py` | Validation loss on fixed val windows (seed 1234); the trainers use it to keep the best checkpoint. |
| `validation/eval_losses.py`, `validation/plot_valcurve.py` | Train / val / test loss with exactly the training objective; the curve plot. |
| `test/run_test.py` | Held-out test loss on the `test_id` shards (seed 4321), never used for model selection. |
| `test/eval_rmse.py` | Held-out prediction error in physical units (N, N·m). |
| `training_run_files/` | `drone_10k_train.sh`, `drone_30k_train.sh`: train → validate → test pipelines (refuse to overwrite kept models). |

---

## 7. Running it

From `model_training/` (the run files put the `aerialgym` conda env on `PATH`):

```bash
./MetaL/dataset_collection/collection_run_files/drone_30k_pickdrop.sh data     # collect (resumable)
./MetaL/model_training/training_run_files/drone_30k_train.sh all               # train v1 + v2, validate, test
./MetaL/model_training/training_run_files/drone_10k_train.sh all               # the 10k model (v1, on the drone)
```

Load a trained model:

```python
import sys; sys.path.insert(0, ".")                  # from the repo root
from MetaL.model_rbc import load_any
from MetaL.estimator import IVKalman
m = load_any("models/capacity_sweep/base_st16000_s0/model.pt")   # the final v2 model (slide 13), seed 0
est = IVKalman(m, B=1)                               # starts at θ̄; call est.step(...) every tick
```

The v2 results in the presentation come from the oracle pipeline in [`../scripts/`](../scripts/) (see the repo README).
The commands above are the Aerial Gym (v1, 30k) pipelines; they need Isaac Gym, Aerial Gym and the Tarot robot configs
(`robots/tarot/`), which are not in this repo. The PX4 SITL / Gazebo and hardware flight code (`flight_tests/`, backup
slides B18–B20) is not in this repo either.

## Conventions

- State `x (17) = [p (3, world), v (3, world), q (4, wxyz body→world), ω (3, body), a (2), ȧ (2)]`; `a = 0` is the arm
  hanging straight down.
- Command `u = [T (along body z), M_b (3, body), τ₁, τ₂]`.
- Model rows `χ = [x, y, z, a₁, a₂]`: everything (labels, regressors, Ĥ) has 5 rows.
- Structural assumptions (changing them means a new regressor): floating base + planar 2R arm, both joints about the
  same body axis.
