"""OOD lab engine: change the flight and the robot while it flies, and watch every trained model respond.

One MuJoCo scene holds six drones:
    drone 0       PREDICTION mode: flown safely by the true-parameter controller; every model runs "in the shadow"
                  (same measured signals, same adaptation as in the benchmark) and predicts the residual force H at
                  every tick, scored against the true H (the benchmark's query metric, live)
    drones 1-5    FLIGHT mode: each model is the feed-forward of its own drone (as in live_demo.py)
The inactive group is parked below the floor. Knobs (any time):
    trajectory family + speed multiplier (phase-integrated, so a speed change is smooth)
    drone base mass, payload mass, arm-link mass scale (applied to the MuJoCo bodies at once)
    "models know the new nominal masses": the physics models (nominal, Meta-L) get the updated URDF masses, the way an
    engineer would update a URDF after weighing the drone; the payload stays unknown; ML models cannot use it either way.
Training envelope (training_ranges.json, from the AM_oracle training flights) drives the out-of-distribution readout.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np
import torch

from MetaL.config import RobotConfig
from MetaL.dataset_collection.sim.scenario import nominal_tasks, task_k
from MetaL.measurement import SensorModel
from MetaL.model import Yd, _pseudo
from MetaL.rb import RigidBody

from pi_attitude import AttitudeBank, AttitudeModel, MetaLPiFF, PiGate, payload_part, symmetrize_pi
from flight import (COLORS, LABELS, FF, GlobalMLFF, LiveRuntime, MetaLv2FF, MLPRefitFF, MultiFF, NominalPhysFF, TruthFF,
                    load_models, ml_inputs)
from mj_drone import MuJoCoDrones

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]
HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["nominal", "ridge", "mlp", "mlp_refit", "metal_v2"]             # prediction mode
FLIGHT_METHODS = METHODS + ["metal_pi"]                                    # flight mode adds Meta-L + pi-hat attitude
SHORT = {"nominal": "Nominal", "ridge": "Ridge", "mlp": "MLP", "mlp_refit": "MLP+refit", "metal_v2": "Meta-L",
         "metal_pi": "Meta-L+pi", "truth": "True model"}
PRED_ORIGIN = (0.0, 5.0)
LANE = 2.2


# ============================================================================ trajectories
FAMILIES = {
    "fig8_vertical": "Figure-8, vertical",
    "fig8_horizontal": "Figure-8, horizontal",
    "circle_vertical": "Circle, vertical",
    "multisine": "Multisine (training-like)",
    "steps": "Point-to-point jumps",
    "hover": "Hover",
}
TRAINING_LIKE = {"multisine"}


_PEAKS: Dict = {}            # TrajGen shape key -> (max |p'|, max |p''|, max |q'|) over one cycle
_ARMS: Dict = {}             # TrajGen shape key -> arm reference angles over one cycle (161, 2)


def _minjerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5, (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4), (60 * s - 180 * s ** 2 + 120 * s ** 3)


class TrajGen:
    """Reference of one family as a function of a phase phi (s of "nominal time"); speed multiplier s: phi' = s.
    v = s p'(phi), a = s^2 p''(phi). The multiplier is low-passed (tau 0.8 s) so a speed change never jumps."""
    W = 2 * math.pi / 8.0
    Z0 = 1.5
    STEPS = np.array([[0.0, 0.0, 0.0], [0.65, 0.0, 0.30], [-0.55, 0.0, -0.25], [0.45, 0.0, -0.30], [-0.60, 0.0, 0.30]])
    T_STEP = 2.0
    MS = dict(fx=(0.07, 0.13, 0.21), ax=(0.35, 0.25, 0.2), px=(0.3, 1.9, 4.1),
              fz=(0.09, 0.17, 0.23), az=(0.15, 0.12, 0.08), pz=(1.1, 2.6, 0.4),
              fy=(0.06, 0.15), ay=(0.2, 0.15), py=(0.7, 3.0))

    def __init__(self, family="fig8_vertical", speed=1.0):
        self.family, self.s_target, self.s, self.phi = family, speed, speed, 0.0

    def reset(self):
        self.phi = 0.0; self.s = self.s_target

    def _shape(self, phi):
        """p, dp/dphi, d2p/dphi2 (3,) each, relative to (0, 0, Z0); arm q, dq, ddq (2,)."""
        w, f = self.W, self.family
        z3 = np.zeros(3)
        if f == "fig8_vertical":
            p = np.array([0.8 * math.sin(w * phi), 0.0, 0.35 * math.sin(2 * w * phi)])
            d = np.array([0.8 * w * math.cos(w * phi), 0.0, 0.7 * w * math.cos(2 * w * phi)])
            dd = np.array([-0.8 * w * w * math.sin(w * phi), 0.0, -1.4 * w * w * math.sin(2 * w * phi)])
        elif f == "fig8_horizontal":
            p = np.array([0.8 * math.sin(w * phi), 0.4 * math.sin(2 * w * phi), 0.0])
            d = np.array([0.8 * w * math.cos(w * phi), 0.8 * w * math.cos(2 * w * phi), 0.0])
            dd = np.array([-0.8 * w * w * math.sin(w * phi), -1.6 * w * w * math.sin(2 * w * phi), 0.0])
        elif f == "circle_vertical":
            p = np.array([0.55 * math.sin(w * phi), 0.0, 0.45 * (math.cos(w * phi) - 1.0)])
            d = np.array([0.55 * w * math.cos(w * phi), 0.0, -0.45 * w * math.sin(w * phi)])
            dd = np.array([-0.55 * w * w * math.sin(w * phi), 0.0, -0.45 * w * w * math.cos(w * phi)])
        elif f == "multisine":
            p, d, dd = np.zeros(3), np.zeros(3), np.zeros(3)
            for ax, (fk, ak, pk) in ((0, ("fx", "ax", "px")), (1, ("fy", "ay", "py")), (2, ("fz", "az", "pz"))):
                for fr, a, ph in zip(self.MS[fk], self.MS[ak], self.MS[pk]):
                    om = 2 * math.pi * fr
                    p[ax] += a * (math.sin(om * phi + ph) - math.sin(ph))
                    d[ax] += a * om * math.cos(om * phi + ph)
                    dd[ax] += -a * om * om * math.sin(om * phi + ph)
        elif f == "steps":
            n = len(self.STEPS); k = int(phi // self.T_STEP); u = (phi - k * self.T_STEP) / self.T_STEP
            a0, a1 = self.STEPS[k % n], self.STEPS[(k + 1) % n]
            s0, s1, s2 = _minjerk(u)
            p = a0 + (a1 - a0) * s0; d = (a1 - a0) * s1 / self.T_STEP; dd = (a1 - a0) * s2 / self.T_STEP ** 2
        else:                                                    # hover
            p, d, dd = z3.copy(), z3.copy(), z3.copy()
        wa = 0.55 * w
        if f == "hover":
            q = np.array([0.2, 0.9]); dq = np.zeros(2); ddq = np.zeros(2)
        else:
            q = np.array([0.20 + 0.30 * math.sin(wa * phi), 0.90 + 0.35 * math.sin(wa * phi + 1.0)])
            dq = np.array([0.30 * wa * math.cos(wa * phi), 0.35 * wa * math.cos(wa * phi + 1.0)])
            ddq = np.array([-0.30 * wa * wa * math.sin(wa * phi), -0.35 * wa * wa * math.sin(wa * phi + 1.0)])
        return p, d, dd, q, dq, ddq

    def _key(self):
        return (self.family, self.W, self.T_STEP, self.STEPS.tobytes(), tuple(sorted(self.MS.items())))

    def _unit_peaks(self):
        """max |p'|, max |p''|, max |q'| over one 16 s cycle (641 samples): depend on the shape only, so cached."""
        k = self._key()
        if k not in _PEAKS:
            dn, ddn, dqn = [], [], []
            for phi in np.linspace(0, 16, 641):
                p, d, dd, q, dq, ddq = self._shape(phi)
                dn.append(np.linalg.norm(d)); ddn.append(np.linalg.norm(dd)); dqn.append(np.abs(dq).max())
            _PEAKS[k] = (max(dn), max(ddn), max(dqn))
        return _PEAKS[k]

    def arm_grid(self):
        """Arm reference angles over one cycle (161 samples), cached (actuator_needs)."""
        k = self._key()
        if k not in _ARMS:
            _ARMS[k] = np.array([self._shape(phi)[3] for phi in np.linspace(0.0, 16.0, 161)])
        return _ARMS[k].copy()

    def peak(self, speed):
        """Peak |v|, |a| (m/s, m/s^2) and arm rate of this family at a given speed multiplier (one 16 s cycle).
        Bit-identical to the per-sample loop it replaced (max over i of fl(s * x_i) = fl(s * max x_i): rounding is
        monotonic), but ~1000x faster after the first call per family: feasible() calls it inside bisections."""
        dn, ddn, dqn = self._unit_peaks()
        return max(0.0, speed * dn), max(0.0, speed ** 2 * ddn), max(0.0, speed * dqn)

    def step(self, dt):
        """Advance one tick; returns the reference tuple (p, v, a, q_d, dq_d, ddq_d), each (1, ch) float64."""
        self.s += (self.s_target - self.s) * (1 - math.exp(-dt / 0.8))
        p, d, dd, q, dq, ddq = self._shape(self.phi)
        s = self.s
        out = (p + [0.0, 0.0, self.Z0], s * d, s * s * dd, q, s * dq, s * s * ddq)
        self.phi += s * dt
        return tuple(torch.as_tensor(np.asarray(o, float), dtype=D64)[None] for o in out)


# ============================================================================ conditions
@dataclass
class Conditions:
    family: str = "fig8_vertical"
    speed: float = 1.0
    base_mass: float = 2.2
    payload: float = 0.0
    link_scale: float = 1.0
    models_know: bool = False


def load_ranges(path=os.path.join(HERE, "training_ranges.json")):
    return json.load(open(path))


def ood_report(c: Conditions, gen: TrajGen, R: Dict, cfg: RobotConfig):
    """[(name, value text, training text, status)], status in {'in', 'edge', 'out'}; and an overall OOD score
    (max over factors of how far outside the training envelope, 0 = inside)."""
    V, A, Q = gen.peak(c.speed)
    rows = []

    def ratio_row(name, val, hi, unit, fmt="{:.2f}"):
        r = val / hi
        st = "in" if r <= 1.0 else ("edge" if r <= 1.25 else "out")
        rows.append((name, (fmt + " " + unit).format(val), ("<= " + fmt + " " + unit).format(hi), st, max(0.0, r - 1.0)))

    def range_row(name, val, lo, hi, unit):
        span = hi - lo
        d = max(0.0, lo - val, val - hi) / max(span, 1e-9)
        st = "in" if d == 0 else ("edge" if d <= 0.25 else "out")
        rows.append((name, f"{val:.2f} {unit}", f"{lo:.2f}-{hi:.2f} {unit}", st, d))

    rows.append(("Trajectory shape", FAMILIES[c.family], "multisine", "in" if c.family in TRAINING_LIKE else "edge", 0.0))
    ratio_row("Peak speed", V, R["speed_m_s"]["p99"], "m/s")
    ratio_row("Peak acceleration", A, R["accel_m_s2"]["p99"], "m/s²")
    ratio_row("Peak arm rate", Q, R["arm_rate_rad_s"]["p99"], "rad/s")
    range_row("Drone base mass", c.base_mass, *R["base_mass_kg"], "kg")
    range_row("Payload", c.payload, *R["payload_kg"], "kg")
    range_row("Arm-link mass ×", c.link_scale, *R["link_mass_scale"], "")
    m_tot = c.base_mass + (cfg.link1_mass + cfg.link2_mass) * c.link_scale + c.payload
    need = m_tot * (cfg.gravity + A) / cfg.u_max[0]                 # thrust for the peak acceleration vs the motors' limit
    rows.append(("Thrust needed / max", f"{100 * need:.0f} %", "<= 100 %", "in" if need <= 0.85 else ("edge" if need <= 1.0 else "out"),
                 0.0))
    score = max(r[4] for r in rows)
    return rows, score


def actuator_needs(c: "Conditions", cfg: RobotConfig, gen: "TrajGen" = None):
    """What even the true model needs from its actuators, as a fraction of the limit:
    thrust = total weight + peak manoeuvre force; torque = worst static gravity moment of arm + payload over the arm
    angles of the reference, on the base (pitch) and on each arm servo. > 1: no controller can fly it."""
    gen = gen or TrajGen(c.family)
    _, A, _ = gen.peak(c.speed)
    m1, m2, mp = cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale, c.payload
    m_tot = c.base_mass + m1 + m2 + mp
    thrust = m_tot * (cfg.gravity + A) / cfg.u_max[0]
    l1, l2, c1, c2 = cfg.link1_length, cfg.link2_length, cfg.link1_com, cfg.link2_com
    mx = cfg.arm_mount_body[0]; g = cfg.gravity
    Q = gen.arm_grid()
    a1, a12 = Q[:, 0], Q[:, 0] + Q[:, 1]
    x1 = mx - c1 * np.sin(a1); xe = mx - l1 * np.sin(a1)
    x2 = xe - c2 * np.sin(a12); xp = xe - l2 * np.sin(a12)
    base = g * np.abs(m1 * x1 + m2 * x2 + mp * xp).max() / cfg.u_max[2]
    j1 = g * np.abs(m1 * (x1 - mx) + m2 * (x2 - mx) + mp * (xp - mx)).max() / cfg.u_max[4]
    j2 = g * np.abs(m2 * (x2 - xe) + mp * (xp - xe)).max() / cfg.u_max[5]
    torque = max(base, j1, j2)
    which = ["base pitch", "arm joint 1", "arm joint 2"][int(np.argmax([base, j1, j2]))]
    return float(thrust), float(torque), which


SAFE_THRUST, SAFE_TORQUE = 1.00, 1.05          # the edge verified in flight (the 'Everything OOD' preset flies)


def feasible(c: "Conditions", cfg: RobotConfig) -> bool:
    t, q, _ = actuator_needs(c, cfg)
    return t <= SAFE_THRUST and q <= SAFE_TORQUE


def ood_gauges(c: "Conditions", R: Dict, cfg: RobotConfig):
    """Structured OOD readout for the panel: one dict per factor (value, training band, display range, status) and a
    one-line headline naming the worst factors."""
    gen = TrajGen(c.family)
    V, A, Q = gen.peak(c.speed)
    thrust, torque, which = actuator_needs(c, cfg, gen)
    G = []

    def add(name, val, lo, hi, vmax, unit, fmt="{:.2f}", vmin=0.0, limit=None):
        span = max(hi - lo, 1e-9)
        if limit is not None:                                   # actuator rows: the band is "feasible", 1.0 is the wall
            st = "in" if val <= 0.80 else ("edge" if val <= 1.0 else "out"); d = max(0.0, val - 1.0)
        else:
            d = max(0.0, lo - val, val - hi) / (hi if lo == 0 else span)
            st = "in" if d == 0 else ("edge" if d <= 0.25 else "out")
        G.append(dict(name=name, val=float(val), lo=float(lo), hi=float(hi), vmin=float(vmin), vmax=float(vmax),
                      unit=unit, fmt=fmt, status=st, dist=float(d), limit=limit))

    G.append(dict(name="Trajectory shape", text=FAMILIES[c.family], status="in" if c.family in TRAINING_LIKE else "edge",
                  dist=0.0 if c.family in TRAINING_LIKE else 0.2, kind="category"))
    add("Peak speed", V, 0.0, R["speed_m_s"]["p99"], 3.5, "m/s")
    add("Peak acceleration", A, 0.0, R["accel_m_s2"]["p99"], 9.0, "m/s\u00b2")
    add("Peak arm rate", Q, 0.0, R["arm_rate_rad_s"]["p99"], 4.0, "rad/s")
    add("Drone mass", c.base_mass, *R["base_mass_kg"], 3.4, "kg", vmin=1.4)
    add("Payload", c.payload, *R["payload_kg"], 1.6, "kg")
    add("Arm-link mass", c.link_scale, *R["link_mass_scale"], 2.6, "\u00d7", vmin=0.4)
    add("Thrust needed", thrust, 0.0, 0.8, 1.25, "of max", fmt="{:.0%}", limit=1.0)
    add("Torque needed", torque, 0.0, 0.8, 1.25, f"of max ({which})", fmt="{:.0%}", limit=1.0)
    out = [g for g in G if g["status"] != "in" and g.get("kind") != "category"]
    if not out and G[0]["status"] == "in":
        head = ("IN DISTRIBUTION", "in", "every factor inside the training range")
    else:
        worst = sorted(out, key=lambda g: -g["dist"])[:2]
        parts = []
        for g in worst:
            if g.get("limit") is not None:
                parts.append(f"{g['name'].lower()} {g['val']:.0%}")
            elif g["val"] > g["hi"]:
                parts.append(f"{g['name'].lower()} {g['val'] / g['hi']:.1f}\u00d7 training max")
            else:
                parts.append(f"{g['name'].lower()} below training min")
        if G[0]["status"] != "in":
            parts.append("new trajectory shape")
        lvl = "out" if any(g["status"] == "out" for g in out) else "edge"
        head = ("OUT OF DISTRIBUTION" if lvl == "out" else "AT THE EDGE OF TRAINING", lvl, ", ".join(parts[:3]))
    return G, head


# ============================================================================ the physics models' URDF update
class NominalSwitch:
    """Keeps the oracle URDF parameters and swaps in updated ones (models_know) for the physics models."""

    def __init__(self, metal, rbm: RigidBody, cfg: RobotConfig):
        self.m, self.rbm, self.cfg = metal, rbm, cfg
        self.pi0_urdf = metal.pi0.clone(); self.L0_urdf = metal.L0.clone() if hasattr(metal, "L0") else None

    def pi_nominal(self, c: Conditions):
        cfg = self.cfg
        if not c.models_know:
            return torch.as_tensor(self.rbm.pi_nominal(), dtype=D64)
        return torch.as_tensor(self.rbm.pi_task(c.base_mass, cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale,
                                                0.0, [0, 0, 0], cfg.base_com_body), dtype=D64)

    def apply(self, c: Conditions):
        """Retarget Meta-L's nominal pi0 (and its rigid-body prior's Cholesky anchor L0) to the given URDF."""
        m = self.m
        if not c.models_know:
            m.pi0.copy_(self.pi0_urdf)
            if self.L0_urdf is not None:
                m.L0.copy_(self.L0_urdf)
            return
        pi = self.pi_nominal(c).float()
        m.pi0.copy_(pi)
        if self.L0_urdf is not None:
            from MetaL.model_rbc import LINKS
            p = pi.double(); L = []
            for mi, hs, Is in LINKS:
                J0 = _pseudo(p[mi], p[hs], p[Is])
                L.append(torch.linalg.cholesky(J0 + 1e-10 * torch.eye(4, dtype=J0.dtype)).float())
            m.L0.copy_(torch.stack(L))


# ============================================================================ prediction mode
class ShadowRes:
    """Runtime residual of the prediction drone: the true model flies it; the shadows only observe and adapt."""

    def __init__(self, truth: TruthFF, shadows: Dict[str, FF], rbm):
        self.inner = MultiFF([truth], rbm); self.shadows = shadows

    def observe(self, k, d):
        for f in self.shadows.values():
            f.observe(k, d)

    def start_step(self, k, st):
        for f in self.shadows.values():
            f.start_step(k, st)

    def feedforward(self, st, acc_r, wd_r, k):
        return self.inner.feedforward(st, acc_r, wd_r, k)


class Engine:
    """Common parts: one group of drones in the shared scene, the reference, sensor noise, logs."""

    def __init__(self, sim: MuJoCoDrones, rows, cfg: RobotConfig, cond: Conditions, seed: int):
        self.sim, self.rows, self.cfg, self.c = sim, list(rows), cfg, cond
        self.B = len(self.rows)
        self.rbm = RigidBody(cfg); self.Mbar = torch.as_tensor(self.rbm.mbar(), dtype=D64)
        from MetaL.filters import design
        self.gtot = torch.as_tensor(design(cfg)[2], dtype=torch.float32)
        self.gen = TrajGen(cond.family, cond.speed)
        self.rng = np.random.default_rng(seed); self.sensor1 = SensorModel(cfg, 1, self.rng)
        self.k_true = task_k(nominal_tasks(1, cfg, payload=0.0))
        self.att = AttitudeModel(cfg); self.att_f = self.att.fn()

    # -------------------------------------------------------------- group I/O on the shared adapter
    def state(self):
        return self.sim.state()[self.rows]

    def sim_step(self, u, ref):
        B = self.sim.B
        U = torch.zeros(B, 6, dtype=D64); QD = torch.zeros(B, 2, dtype=D64); DQD = torch.zeros(B, 2, dtype=D64)
        U[self.rows] = u; QD[self.rows] = ref[3].expand(self.B, -1); DQD[self.rows] = ref[4].expand(self.B, -1)
        out = self.sim.step(U, QD, DQD, torch.zeros(B, 3, dtype=D64))
        return {k: v[self.rows] for k, v in out.items()}

    def apply_masses(self):
        c, cfg = self.c, self.cfg
        self.sim.set_masses(self.rows, c.base_mass, cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale)
        pay = self.sim.pay.clone(); pay[self.rows] = c.payload; self.sim.set_payload(pay)
        self.att.set(*self.att_masses())

    def att_masses(self):
        """Deployed controller: URDF masses (or the updated ones if the URDF toggle is on) + the fixed payload guess."""
        c, cfg = self.c, self.cfg
        if c.models_know:
            return c.base_mass, cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale, cfg.att_payload_guess
        return cfg.base_mass, cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess

    def true_mass(self):
        c, cfg = self.c, self.cfg
        return c.base_mass + (cfg.link1_mass + cfg.link2_mass) * c.link_scale + c.payload

    def pi_true(self):
        c, cfg = self.c, self.cfg
        return torch.as_tensor(self.rbm.pi_task(c.base_mass, cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale,
                                                c.payload, [0, 0, 0], cfg.base_com_body), dtype=D64)[None]

    def _noise(self, x):
        xm1 = self.sensor1.measure(x[:1]); return x + (xm1 - x[:1])

    def _x0(self, ref):
        x0 = torch.zeros(self.B, 17, dtype=D64); x0[:, 6] = 1.0
        x0[:, 0:3] = ref[0]; x0[:, 3:6] = ref[1]; x0[:, 13:15] = ref[3]; x0[:, 15:17] = ref[4]
        return x0


class PredictEngine(Engine):
    name = "prediction"
    methods = METHODS
    LOG_EVERY = 2                                              # log / predict every 2nd control tick (50 Hz)

    def att_masses(self):                                      # the pilot is the true model: true masses incl. payload
        c, cfg = self.c, self.cfg
        return c.base_mass, cfg.link1_mass * c.link_scale, cfg.link2_mass * c.link_scale, c.payload

    def __init__(self, sim, cfg, models, cond, nsw: NominalSwitch, seed=0, refit_every=10):
        super().__init__(sim, [0], cfg, cond, seed)
        self.models, self.nsw = models, nsw
        self.truth = TruthFF(self.k_true, cfg.eps_fric)
        self.metal = MetaLv2FF(models["metal"], self.Mbar, self.gtot, cfg.dt, every=refit_every)
        self.refit = MLPRefitFF(models["mlp"], models["refit_lam"], models["refit_filt"], self.gtot, self.Mbar, every=refit_every)
        self.Hs = models["metal"].Hs.double()
        self.reset()

    def reset(self):
        self.gen.family, self.gen.s_target = self.c.family, self.c.speed; self.gen.reset()
        self.metal.__init__(self.models["metal"], self.Mbar, self.gtot, self.cfg.dt, every=self.metal.every)
        self.refit.__init__(self.models["mlp"], self.models["refit_lam"], self.models["refit_filt"], self.gtot, self.Mbar,
                            every=self.refit.every)
        self.rt = LiveRuntime(self.cfg, ShadowRes(self.truth, {"mlp_refit": self.refit, "metal_v2": self.metal}, self.rbm),
                              self.Mbar, self.att_f, 1)
        self.ref0 = self.gen.step(0.0)
        self.apply_masses(); self.truth.set_truth(self.pi_true())
        self.sim.reset_rows(self.rows, self._x0(self.ref0), thrust0=self.true_mass() * self.cfg.gravity)
        self.k, self.t, self.v_prev, self.tau5_prev = 0, 0.0, None, None
        self.log = dict(t=[], err={k: [] for k in METHODS}, F={k: [] for k in METHODS}, F_true=[], F_nom=[], p=[], p_ref=[],
                        mass_est=[], mass_true=[], track=[])

    def conditions_changed(self, structural=False):
        self.gen.s_target = self.c.speed
        if self.gen.family != self.c.family:
            self.gen.family = self.c.family; self.reset(); return
        self.apply_masses(); self.truth.set_truth(self.pi_true())

    @torch.no_grad()
    def step(self):
        cfg, k = self.cfg, self.k
        ref = self.gen.step(cfg.dt) if k > 0 else self.ref0
        x = self.state(); xm = self._noise(x)
        acc_raw = None
        if self.v_prev is not None:
            acc_raw = (x[:, 3:6] - self.v_prev) / cfg.dt + torch.as_tensor(self.rng.normal(0, cfg.sensor["accel_m_s2"], (1, 3)), dtype=D64)
        u = self.rt.step(k, xm, x, ref, acc_raw, self.tau5_prev)
        out = self.sim_step(u, ref)
        self.rt.prev["u"] = out["u_first"]; self.metal.set_last_command(out["u_first"])
        self.v_prev, self.tau5_prev = x[:, 3:6], out["tau5"]
        if self.k % self.LOG_EVERY:                            # predictions are only for display: evaluate them at 50 Hz
            self.k += 1; self.t = self.k * cfg.dt
            return
        # ---- every model predicts H at this tick (measured state, true accelerations: the benchmark's query metric)
        st = self.rt.prev["st"]; nud = out["nud"]; acc = nud[:, SEL]; wd = nud[:, 3:6]
        H = out["tg8"][:, SEL] - acc @ self.Mbar.T
        m = self.models["metal"]
        Y = self.rbm.regressor(st["R"].float(), st["w"].float(), wd.float(), st["a"].float(), st["ad"].float(),
                               acc[:, :3].float(), acc[:, 3:].float()).double()
        Yq = Yd(st["R"], st["v"], st["ad"], cfg.eps_fric)
        kn = m.kn.double()
        pi_nom = self.nsw.pi_nominal(self.c)
        P = {"nominal": Y @ pi_nom - acc @ self.Mbar.T + (Yq @ kn.unsqueeze(-1)).squeeze(-1),
             "ridge": self.models["ridge"](ml_inputs(st, acc, wd)).double(),
             "mlp": self.models["mlp"](ml_inputs(st, acc, wd)).double()}
        f = self.models["mlp"].features(ml_inputs(st, acc, wd)).double()
        P["mlp_refit"] = (torch.cat([f, torch.ones(1, 1, dtype=D64)], -1) @ self.refit.W) * self.Hs
        th = self.metal.th
        kt = (m.kbar(self.metal.c, (1,)).double() + kn * th[:, -10:]).clamp_min(0.0)
        P["metal_v2"] = (torch.einsum("bik,bk->bi", Y, m.pi_tot(th.float()).double()) - acc @ self.Mbar.T
                         + (Yq @ kt.unsqueeze(-1)).squeeze(-1))
        H_urdf = Y @ torch.as_tensor(self.rbm.pi_nominal(), dtype=D64) - acc @ self.Mbar.T + (Yq @ kn.unsqueeze(-1)).squeeze(-1)
        L = self.log
        for key in METHODS:
            e = ((P[key] - H) / self.Hs) ** 2
            L["err"][key].append(float(e.mean())); L["F"][key].append(P[key][0, :3].numpy() - H_urdf[0, :3].numpy())
        L["F_true"].append(H[0, :3].numpy() - H_urdf[0, :3].numpy())
        L["t"].append(self.t); L["p"].append(x[0, 0:3].numpy() + self.sim.origin[0]); L["p_ref"].append(ref[0][0].numpy())
        L["mass_est"].append(self.metal.mass_est); L["mass_true"].append(self.true_mass())
        L["track"].append(float((x[0, 0:3] - ref[0][0]).norm()))
        for kk in ("t", "p", "p_ref", "mass_est", "mass_true", "track", "F_true"):
            if len(L[kk]) > 6000:
                del L[kk][:1000]
        for key in METHODS:
            if len(L["err"][key]) > 6000:
                del L["err"][key][:1000]; del L["F"][key][:1000]
        self.k += 1; self.t = self.k * cfg.dt

    def rolling(self, window_s=2.0):
        """Rolling mean normalised error per method over the last window_s seconds (the live score)."""
        n = max(1, int(window_s / (self.cfg.dt * self.LOG_EVERY)))
        return {k: float(np.mean(v[-n:])) if v else float("nan") for k, v in self.log["err"].items()}


# ============================================================================ safety clip (GUI only)
CLIP_METHODS = ("ridge", "mlp", "mlp_refit")
CLIP_SIGMA = 2.0


class ClipFF(FF):
    """Safety clip of a learned feed-forward: a trust region around URDF physics,
        ff = ff_URDF + clamp(ff_model - ff_URDF, -k Hs, +k Hs)       (Hs = training std of H on each model row)
    k = 0 is the nominal drone, k = inf the raw model. k = CLIP_SIGMA = 2 was chosen on dev seeds 100-102: the only k
    tried with no crash (0/54 runs over six conditions; k = 3: 2/36, 5: 11/36, 10: 21/36). The clip is active ~90 % of
    the time at k = 2, so a clipped baseline is URDF physics + a bounded bias, and it tracks worse than nominal.
    Reported seeds 0-9 (results/safety_clip, eval_safety_clip.py): baseline crashes 126 -> 5 of 180 flights; the 5 are
    MLP in Everything OOD, where nominal itself drifts ~1 m: the clip cannot save a model when nominal is marginal.
    Meta-L is never clipped: its correction is physical (projected theta) and legitimately reaches ~4 Hs (payload);
    the same clip made Meta-L + pi-hat 2.3x worse at 1.2 kg. GUI only: evaluations fly unclipped (clip=False)."""
    uses_Y = True

    def __init__(self, inner, eng, bound):
        self.inner, self.eng, self.b, self.name = inner, eng, bound, inner.name
        self.frac = 0.0                                  # EMA (~1 s) of the ticks on which the clip was active
        self.hits = self.ticks = 0                       # over the whole flight (evaluation)

    def observe(self, k, d):
        self.inner.observe(k, d)

    def start_step(self, k, st):
        self.inner.start_step(k, st)

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        kw = dict(Y=Y) if getattr(self.inner, "uses_Y", False) else {}
        ff = self.inner.feedforward(st, acc_r, wd_r, k, **kw)
        ffn = Y @ self.eng.nom.pi                        # the nominal drone's feed-forward on this drone's state
        dev = ff - ffn
        cl = torch.max(torch.min(torch.nan_to_num(dev, nan=0.0), self.b), -self.b)
        hit = bool((cl != dev).any())
        self.frac += 0.01 * (hit - self.frac); self.hits += hit; self.ticks += 1
        return ffn + cl


class FlightEngine(Engine):
    name = "flight"

    methods = FLIGHT_METHODS

    RESPAWN_S = 3.0

    def __init__(self, sim, cfg, models, cond, nsw: NominalSwitch, seed=0, refit_every=10, diverge_m=2.5, rows=None,
                 respawn=False, clip=False):
        self.respawn, self.clip = respawn, clip
        super().__init__(sim, rows or list(range(1, 1 + len(FLIGHT_METHODS))), cfg, cond, seed)
        self.models, self.nsw, self.refit_every, self.diverge_m = models, nsw, refit_every, diverge_m
        # attitude loop: every drone uses the deployed nominal model, except Meta-L + pi-hat, which uses its own copy
        self.i_pi = FLIGHT_METHODS.index("metal_pi")
        self.att_pi = AttitudeModel(cfg); self.gate = PiGate()
        bank = [self.att] * self.B; bank[self.i_pi] = self.att_pi
        self.att_f = AttitudeBank(bank).fn()
        self.reset()

    def pi_nominal_att(self):
        """The deployed attitude model's parameters as a pi vector (URDF or updated masses + the payload guess)."""
        bm, m1, m2, pay = self.att_masses()
        return self.rbm.pi_task(bm, m1, m2, pay, [0, 0, 0], self.cfg.base_com_body)

    def base_inertia_att(self):
        return np.asarray(self.cfg.base_inertia) * self.att_masses()[0] / self.cfg.base_mass

    def _update_pi_attitude(self, force=False):
        f = self.metal_pi
        if force or f.n_adapt != self._n_seen:
            self._n_seen = f.n_adapt
            ph = None if f.pi_hat is None else payload_part(symmetrize_pi(f.pi_hat), self.pi_nominal_att())
            pi = self.gate.update(ph, self.pi_nominal_att(), full_window=f.n_adapt > 0)
            self.att_pi.set_pi(pi, self.base_inertia_att())

    def _make_ff(self, name):
        """A fresh feed-forward of one method (no side effects); clipped if the safety clip is on and it is a baseline."""
        ff = self._make_raw_ff(name)
        return ClipFF(ff, self, self._clip_bound()) if self.clip and name in CLIP_METHODS else ff

    def _make_raw_ff(self, name):
        cfg, M = self.cfg, self.models
        if name == "nominal":
            return NominalPhysFF(self.nsw.pi_nominal(self.c))
        if name in ("ridge", "mlp"):
            return GlobalMLFF(M[name], self.Mbar, name)
        if name == "mlp_refit":
            return MLPRefitFF(M["mlp"], M["refit_lam"], M["refit_filt"], self.gtot, self.Mbar, every=self.refit_every)
        cls = MetaLPiFF if name == "metal_pi" else MetaLv2FF
        return cls(M["metal"], self.Mbar, self.gtot, cfg.dt, every=self.refit_every)

    def _clip_bound(self):
        return CLIP_SIGMA * self.models["metal"].Hs.double()      # the baselines were trained with the same Hs

    def set_clip(self, on):
        """Switch the safety clip on / off mid-flight. Each baseline keeps its own state (the refit's last layer);
        only the wrapper is added or removed. The other drones are untouched."""
        self.clip = bool(on)
        for j, name in enumerate(self.methods):
            if name in CLIP_METHODS:
                f = self.ffs[j]
                raw = f.inner if isinstance(f, ClipFF) else f
                self.ffs[j] = self.rt.res.methods[j] = ClipFF(raw, self, self._clip_bound()) if self.clip else raw

    def clip_frac(self):
        """Per drone: the fraction of the last ~1 s on which the clip overrode its model (nan: not clipped)."""
        return np.array([f.frac if isinstance(f, ClipFF) else np.nan for f in self.ffs])

    def _make_ffs(self):
        ffs = [self._make_ff(n) for n in self.methods]
        ix = self.methods.index
        self.nom, self.metal, self.metal_pi = ffs[ix("nominal")], ffs[ix("metal_v2")], ffs[ix("metal_pi")]
        return ffs

    def reset(self):
        self.gen.family, self.gen.s_target = self.c.family, self.c.speed; self.gen.reset()
        self.ffs = self._make_ffs()
        self.rt = LiveRuntime(self.cfg, MultiFF(self.ffs, self.rbm), self.Mbar, self.att_f, self.B)
        self.ref0 = self.gen.step(0.0)
        self.apply_masses()
        self.sim.reset_rows(self.rows, self._x0(self.ref0.__class__(r.expand(self.B, -1) for r in self.ref0)),
                            thrust0=self.true_mass() * self.cfg.gravity)
        self.k, self.t, self.v_prev, self.tau5_prev = 0, 0.0, None, None
        self.crashed = np.zeros(self.B, bool); self.err2 = np.zeros(self.B); self.n_err = np.zeros(self.B)
        self.crashes = np.zeros(self.B, int); self.crash_t = np.full(self.B, -1.0)
        self.gate.reset(self.pi_nominal_att()); self._n_seen = -1; self._update_pi_attitude(force=True)
        self.log = dict(t=[], err=[], p=[], p_ref=[], mass_est=[], mass_true=[], mass_est_pi=[], pi_trusted=[])

    def conditions_changed(self, structural=False):
        self.gen.s_target = self.c.speed
        if self.gen.family != self.c.family:
            self.gen.family = self.c.family; self.reset(); return
        self.apply_masses(); self.nom.pi = self.nsw.pi_nominal(self.c); self._update_pi_attitude(force=True)

    @torch.no_grad()
    def step(self):
        cfg, k = self.cfg, self.k
        r1 = self.gen.step(cfg.dt) if k > 0 else self.ref0
        ref = tuple(r.expand(self.B, -1).clone() for r in r1)
        x = self.state(); xm = self._noise(x)
        acc_raw = None
        if self.v_prev is not None:
            acc_raw = (x[:, 3:6] - self.v_prev) / cfg.dt + torch.as_tensor(self.rng.normal(0, cfg.sensor["accel_m_s2"], (1, 3)), dtype=D64)
        u = self.rt.step(k, xm, x, ref, acc_raw, self.tau5_prev)
        u = torch.where(torch.isfinite(u), u, torch.zeros_like(u))
        out = self.sim_step(u, ref)
        self.rt.prev["u"] = out["u_first"]; self.metal.set_last_command(out["u_first"][4:5])
        self.metal_pi.set_last_command(out["u_first"][self.i_pi:self.i_pi + 1])
        self._update_pi_attitude()
        self.v_prev, self.tau5_prev = x[:, 3:6], out["tau5"]
        err = (x[:, 0:3] - ref[0]).norm(dim=-1).numpy()
        new = ((~np.isfinite(err)) | (err > self.diverge_m)) & ~self.crashed
        for j in np.where(new)[0]:
            self.crashed[j] = True; self.sim.park(self.rows[j]); self.crashes[j] += 1; self.crash_t[j] = self.t
        err = np.where(self.crashed, np.nan, err)
        if self.t >= 2.0:
            ok = ~self.crashed; self.err2[ok] += err[ok] ** 2; self.n_err[ok] += 1
        if self.respawn:
            for j in np.where(self.crashed & (self.t - self.crash_t >= self.RESPAWN_S))[0]:
                self._respawn(j, r1)
        L = self.log
        L["t"].append(self.t); L["err"].append(err); L["p"].append(x[:, 0:3].numpy() + self.sim.origin[self.rows])
        L["p_ref"].append(r1[0][0].numpy()); L["mass_est"].append(self.metal.mass_est); L["mass_true"].append(self.true_mass())
        L["mass_est_pi"].append(self.metal_pi.mass_est); L["pi_trusted"].append(self.gate.trusted)
        for kk in L:
            if len(L[kk]) > 6000:
                del L[kk][:1000]
        self.k += 1; self.t = self.k * cfg.dt

    def rmse_cm(self):
        """RMSE while flying (t >= 2 s); a respawned drone keeps its earlier flying time. Crashes are counted apart."""
        return 100 * np.sqrt(self.err2 / np.maximum(self.n_err, 1))

    def _respawn(self, j, r1):
        """Put a crashed drone back on the reference with a fresh feed-forward and fresh controller / filter state for
        its row (the other drones are untouched)."""
        name = self.methods[j]
        x0 = self._x0(tuple(r.expand(self.B, -1) for r in r1))
        self.sim.reset_rows([self.rows[j]], x0[j:j + 1], thrust0=self.true_mass() * self.cfg.gravity)
        ff = self._make_ff(name)                                  # fresh instance of that drone's method
        if name == "metal_v2":
            self.metal = ff
        elif name == "metal_pi":
            self.metal_pi = ff; self.gate.reset(self.pi_nominal_att()); self._n_seen = -1; self._update_pi_attitude(force=True)
        elif name == "nominal":
            self.nom = ff
        self.ffs[j] = ff; self.rt.res.methods[j] = ff
        c = self.rt.ctrl; c.sig[j] = 0.0; c.alpha_cmd[j] = 0.0; c.ieR[j] = 0.0   # ieR: attitude integral
        ml = self.rt.meas
        for f in (ml.f_accL, ml.f_accJ, ml.f_qL, ml.f_wL, ml.f_tau, ml.f_accd):
            if f.buf is not None:
                f.buf[:, j] = 0.0
        for kf in (ml.kfj, ml.kfg):
            if kf.s is not None:
                kf.s[j] = 0.0
        for w in ml.wd_hist:
            w[j] = 0.0
        if self.v_prev is not None:
            self.v_prev = self.v_prev.clone(); self.v_prev[j] = x0[j, 3:6]
        if self.tau5_prev is not None:
            self.tau5_prev = self.tau5_prev.clone(); self.tau5_prev[j] = 0.0
        self.crashed[j] = False


# ============================================================================ the lab
class Lab:
    """Both engines on one six-drone scene; switch modes, change conditions, reset."""

    def __init__(self, cfg: RobotConfig, results_dir: str, seed: int = 0):
        self.cfg = cfg
        self.models = load_models(results_dir, cfg)
        nf = len(FLIGHT_METHODS); n = 1 + nf
        origins = [PRED_ORIGIN] + [((i - (nf - 1) / 2) * LANE, 0.0) for i in range(nf)]
        colors = ["#2C2C2A"] + [COLORS[k] for k in FLIGHT_METHODS]
        self.sim = MuJoCoDrones(cfg, n, colors=colors, origins=origins)
        self.sim.reset(nominal_tasks(n, cfg, payload=0.0) | {"motor_tau": np.full(n, 0.04)},
                       torch.tensor([[0, 0, 1.5, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0.2, 0.9, 0, 0]] * n, dtype=D64))
        self.c = Conditions()
        self.nsw = NominalSwitch(self.models["metal"], RigidBody(cfg), cfg)
        self.ranges = load_ranges()
        self.pred = PredictEngine(self.sim, cfg, self.models, self.c, self.nsw, seed)
        self.flight = FlightEngine(self.sim, cfg, self.models, self.c, self.nsw, seed)
        self.events: List = []
        self.extreme, self.limit_msg = False, None
        self.mode = None
        self.set_mode("prediction")

    @property
    def eng(self):
        return self.pred if self.mode == "prediction" else self.flight

    def set_mode(self, mode):
        if mode == self.mode:
            return
        self.mode = mode
        hide = self.flight.rows if mode == "prediction" else self.pred.rows
        self.sim.hide_rows(hide)
        self.nsw.apply(self.c)
        self.eng.reset(); self.events = [(0.0, "mode: " + mode)]

    def limit(self, kw):
        """Safe limits (Extreme off): a change may not push the true model past SAFE_THRUST / SAFE_TORQUE of its
        actuators; it is clamped to the largest flyable value instead (a change that reduces the need is always
        allowed). Returns (kw, message or None)."""
        if self.extreme:
            return kw, None
        cur = actuator_needs(self.c, self.cfg)
        cand = replace(self.c, **kw)
        if feasible(cand, self.cfg):
            return kw, None
        new = actuator_needs(cand, self.cfg)
        if new[0] <= cur[0] + 1e-9 and new[1] <= cur[1] + 1e-9:
            return kw, None
        num = {k: v for k, v in kw.items() if k in ("speed", "base_mass", "payload", "link_scale")}
        kw = dict(kw)
        if num:
            lo, hi = 0.0, 1.0
            for _ in range(18):
                f = 0.5 * (lo + hi)
                t = replace(self.c, **{**kw, **{k: getattr(self.c, k) + f * (v - getattr(self.c, k)) for k, v in num.items()}})
                lo, hi = (f, hi) if feasible(t, self.cfg) else (lo, f)
            for k, v in num.items():
                o = getattr(self.c, k); x = o + lo * (v - o)
                kw[k] = float(np.floor(x * 1000) / 1000 if v > o else np.ceil(x * 1000) / 1000)   # round toward safe
        if "family" in kw and not feasible(replace(self.c, **kw), self.cfg):   # a family whose peaks are too high
            lo, hi = 0.25, kw.get("speed", self.c.speed)
            for _ in range(18):
                f = 0.5 * (lo + hi)
                lo, hi = (f, hi) if feasible(replace(self.c, **{**kw, "speed": f}), self.cfg) else (lo, f)
            kw["speed"] = round(lo, 3)
        t, q, which = actuator_needs(replace(self.c, **kw), self.cfg)
        lim = "thrust" if t >= q * SAFE_THRUST / SAFE_TORQUE else which
        return kw, f"limited to keep the drone flyable ({lim}); switch on Extreme to go further"

    def set(self, label=None, unlimited=False, **kw):
        """Change conditions (a family change restarts the flight); logs an event marker; returns its text.
        unlimited=True skips the safe limits (presets: curated and verified to fly)."""
        kw, self.limit_msg = (kw, None) if unlimited else self.limit(kw)
        old = replace(self.c)
        for k, v in kw.items():
            setattr(self.c, k, v)
        self.nsw.apply(self.c)
        fam_changed = old.family != self.c.family
        self.eng.conditions_changed()
        txt = []
        for k in kw:
            a, b = getattr(old, k), getattr(self.c, k)
            if a == b:
                continue
            if k == "family":
                txt.append(FAMILIES[b])
            elif k == "models_know":
                txt.append("URDF updated" if b else "URDF original")
            else:
                txt.append(f"{ {'speed': 'speed', 'base_mass': 'drone', 'payload': 'payload', 'link_scale': 'arm mass'}[k]} "
                           f"{b:.2f}{ {'speed': 'x', 'base_mass': ' kg', 'payload': ' kg', 'link_scale': 'x'}[k]}")
        text = label or ", ".join(txt)
        if fam_changed:
            self.events = [(0.0, text)]
        elif txt or label:
            if self.events and abs(self.events[-1][0] - self.eng.t) < 0.05:     # same instant: one marker, latest text
                self.events[-1] = (self.eng.t, text)
            else:
                self.events.append((self.eng.t, text))
        return text

    def reset(self):
        self.eng.reset(); self.events = [(0.0, "reset")]

    @property
    def clip(self):
        return self.flight.clip

    def set_clip(self, on, marker=True):
        """Safety clip of the flight baselines (ClipFF); prediction mode never clips (no loop to destabilise)."""
        if bool(on) == self.flight.clip:
            return
        self.flight.set_clip(on)
        if marker and self.mode == "flight":
            self.events.append((self.eng.t, "safety clip " + ("on" if on else "off")))

    def step(self):
        self.eng.step()

    def ood(self):
        return ood_report(self.c, TrajGen(self.c.family), self.ranges, self.cfg)


PRESETS = {
    "In distribution": dict(family="multisine", speed=1.0, base_mass=2.2, payload=0.3, link_scale=1.0),
    "Heavy payload": dict(payload=1.2),
    "Heavy drone": dict(base_mass=3.0),
    "Fast (2x)": dict(speed=2.0),
    "Everything OOD": dict(family="steps", speed=1.3, base_mass=2.6, payload=1.0, link_scale=1.8),
}
