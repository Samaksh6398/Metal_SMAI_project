"""Simulation scenario generators, simulator-agnostic: task randomization, reference trajectories, wind.

Ported from experiments/meta_phase1/task_oracle.py (TaskRanges, sample_tasks) and rollout.py (multisine_refs,
figure8_refs, OU turbulence) with the nominal values taken from RobotConfig, so the same seeds give the same tasks,
references and gusts as the frozen experiments when the config is the oracle's.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

from ...config import RobotConfig

D64 = torch.float64


# ============================================================================ tasks
@dataclass
class TaskRanges:
    """Sampling ranges. Multiplicative ranges are relative to the URDF (RobotConfig) values."""
    payload: Tuple[float, float] = (0.0, 0.30)        # kg (absolute)
    base_mass: Tuple[float, float] = (0.85, 1.15)
    base_inertia: Tuple[float, float] = (0.80, 1.20)
    link_mass: Tuple[float, float] = (0.80, 1.20)
    lin_drag: Tuple[float, float] = (0.50, 1.50)
    quad_drag: Tuple[float, float] = (0.50, 1.50)
    ang_damp: Tuple[float, float] = (0.70, 1.30)
    joint_fric: Tuple[float, float] = (0.70, 1.30)
    wind_xy: float = 1.0                              # N, |component| <= wind_xy
    wind_z: float = 0.3
    motor_tau: Tuple[float, float] = (0.02, 0.06)     # s, rotor first-order lag


ID_RANGES = TaskRanges()
OOD_PAYLOAD = TaskRanges(payload=(0.35, 0.60))


def sample_tasks(n: int, ranges: TaskRanges, rng: np.random.Generator, cfg: RobotConfig) -> Dict[str, np.ndarray]:
    U = lambda r, size=None: rng.uniform(r[0], r[1], size=size if size is not None else n)
    Ix, Iy, Iz = cfg.base_inertia
    return {
        "payload": U(ranges.payload),
        "base_mass": cfg.base_mass * U(ranges.base_mass),
        "Ixx": Ix * U(ranges.base_inertia), "Iyy": Iy * U(ranges.base_inertia), "Izz": Iz * U(ranges.base_inertia),
        "link1_mass": cfg.link1_mass * U(ranges.link_mass),
        "link2_mass": cfg.link2_mass * U(ranges.link_mass),
        # one factor per task, (n, 3): the robot's per-axis drag shape is kept
        "linear_drag": np.asarray(cfg.linear_drag_xyz)[None, :] * U(ranges.lin_drag)[:, None],
        "quadratic_drag": np.asarray(cfg.quadratic_drag_xyz)[None, :] * U(ranges.quad_drag)[:, None],
        "angular_damping": cfg.angular_damping * U(ranges.ang_damp),
        "joint_viscous_friction": cfg.joint_viscous * U(ranges.joint_fric),
        "joint_coulomb_friction": cfg.joint_coulomb * U(ranges.joint_fric),
        "wind": np.stack([rng.uniform(-ranges.wind_xy, ranges.wind_xy, n), rng.uniform(-ranges.wind_xy, ranges.wind_xy, n),
                          rng.uniform(-ranges.wind_z, ranges.wind_z, n)], axis=-1),
        "motor_tau": U(ranges.motor_tau),
    }


def nominal_tasks(B: int, cfg: RobotConfig, payload: float = 0.15) -> Dict[str, np.ndarray]:
    f = lambda v: np.full(B, float(v))
    return {"payload": f(payload), "base_mass": f(cfg.base_mass), "Ixx": f(cfg.base_inertia[0]), "Iyy": f(cfg.base_inertia[1]),
            "Izz": f(cfg.base_inertia[2]), "link1_mass": f(cfg.link1_mass), "link2_mass": f(cfg.link2_mass),
            "linear_drag": np.tile(cfg.linear_drag_xyz, (B, 1)), "quadratic_drag": np.tile(cfg.quadratic_drag_xyz, (B, 1)),
            "angular_damping": f(cfg.angular_damping),
            "joint_viscous_friction": f(cfg.joint_viscous), "joint_coulomb_friction": f(cfg.joint_coulomb),
            "wind": np.zeros((B, 3)), "motor_tau": f(0.04)}


def drag_xyz(v) -> np.ndarray:
    """Task drag as (B, 3): per-axis tasks pass through, older per-task scalars (B,) apply to all three axes."""
    v = np.asarray(v, dtype=np.float64)
    return np.repeat(v[:, None], 3, 1) if v.ndim == 1 else v


def task_k(tp) -> torch.Tensor:
    """True dissipation coefficients in the model's k layout (B, 10)."""
    jv, jc = np.asarray(tp["joint_viscous_friction"]), np.asarray(tp["joint_coulomb_friction"])
    return torch.as_tensor(np.concatenate([drag_xyz(tp["linear_drag"]), drag_xyz(tp["quadratic_drag"]),
                                           np.stack([jv] * 2 + [jc] * 2, -1)], -1), dtype=D64)


def task_pi(tp, rbm, payload=None) -> np.ndarray:
    """True rigid-body parameters (B, 27) of each task, payload as a point mass at the gripper."""
    pay = tp["payload"] if payload is None else payload
    return np.stack([rbm.pi_task(tp["base_mass"][e], tp["link1_mass"][e], tp["link2_mass"][e], pay[e], tp["wind"][e])
                     for e in range(len(tp["payload"]))])


# ============================================================================ references
def multisine_refs(B: int, t: torch.Tensor, g: torch.Generator):
    """Random sum of sines for x, y, z and both joints; returns (p, v, a, q, dq, ddq), each (B, ch, T)."""
    K = 3

    def make(n_ch, amp, fmin, fmax):
        f = fmin + (fmax - fmin) * torch.rand(B, n_ch, K, generator=g, dtype=D64)
        w = 2 * math.pi * f
        a = amp * torch.rand(B, n_ch, K, generator=g, dtype=D64) / K
        ph = 2 * math.pi * torch.rand(B, n_ch, K, generator=g, dtype=D64)
        arg = w[..., None] * t + ph[..., None]
        p = (a[..., None] * torch.sin(arg)).sum(2)
        v = (a[..., None] * w[..., None] * torch.cos(arg)).sum(2)
        acc = -(a[..., None] * w[..., None] ** 2 * torch.sin(arg)).sum(2)
        return p, v, acc
    amp_xyz = torch.tensor([1.4, 1.4, 0.5], dtype=D64)[None, :, None]
    p, v, a = make(3, 1.0, 0.05, 0.25)
    p, v, a = p * amp_xyz, v * amp_xyz, a * amp_xyz
    p[:, 2] += 1.5
    q, dq, ddq = make(2, 1.0, 0.08, 0.6)
    sq = torch.tensor([0.55, 0.45], dtype=D64)[None, :, None]
    q, dq, ddq = q * sq, dq * sq, ddq * sq
    q[:, 0] += 0.2; q[:, 1] += 0.9
    return p, v, a, q, dq, ddq


def _min_jerk_waypoints(B, t, g, n_ch, lo, hi, seg):
    nseg = int(math.ceil(float(t[-1]) / seg)) + 1
    wp = lo + (hi - lo) * torch.rand(B, n_ch, nseg + 1, generator=g, dtype=D64)
    idx = torch.clamp((t / seg).long(), max=nseg - 1)
    s = (t - idx * seg) / seg
    sh = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
    sd = (30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4) / seg
    sdd = (60 * s - 180 * s ** 2 + 120 * s ** 3) / seg ** 2
    a0 = wp[..., idx]; a1 = wp[..., idx + 1]
    return a0 + (a1 - a0) * sh, (a1 - a0) * sd, (a1 - a0) * sdd


def figure8_refs(B: int, t: torch.Tensor, g: torch.Generator):
    """Figure-8 in x-y with a slow z oscillation; minimum-jerk arm waypoints (the unseen trajectory family, E6)."""
    A = 1.0 + 0.8 * torch.rand(B, 1, generator=g, dtype=D64)
    per = 6.0 + 6.0 * torch.rand(B, 1, generator=g, dtype=D64)
    w = 2 * math.pi / per
    tt = t[None, :]
    x = A * torch.sin(w * tt); vx = A * w * torch.cos(w * tt); ax = -A * w ** 2 * torch.sin(w * tt)
    y = 0.5 * A * torch.sin(2 * w * tt); vy = A * w * torch.cos(2 * w * tt); ay = -2 * A * w ** 2 * torch.sin(2 * w * tt)
    z = 1.5 + 0.3 * torch.sin(0.5 * w * tt); vz = 0.15 * w * torch.cos(0.5 * w * tt); az = -0.075 * w ** 2 * torch.sin(0.5 * w * tt)
    p = torch.stack([x, y, z], 1); v = torch.stack([vx, vy, vz], 1); a = torch.stack([ax, ay, az], 1)
    lo = torch.tensor([-0.4, 0.4], dtype=D64)[None, :, None]; hi = torch.tensor([0.8, 1.5], dtype=D64)[None, :, None]
    q, dq, ddq = _min_jerk_waypoints(B, t, g, 2, lo, hi, seg=2.5)
    return p, v, a, q, dq, ddq


TRAJECTORIES = {"multisine": multisine_refs, "figure8": figure8_refs}


class TrajectoryManager:
    """Pre-computes the whole reference; ref(k) returns the tuple consumed by the controller."""

    def __init__(self, kind: str, B: int, duration: float, dt: float, gen: torch.Generator, arm_speed_max=None):
        N = int(round(duration / dt))
        self.t = torch.arange(N, dtype=D64) * dt
        self.refs = TRAJECTORIES[kind](B, self.t, gen)
        if arm_speed_max is not None:
            p, v, a, q, dq, ddq = self.refs
            f = (arm_speed_max / dq.abs().amax(-1, keepdim=True).clamp_min(1e-9)).clamp(max=1.0)   # (B, 2, 1)
            qm = q.mean(-1, keepdim=True)
            self.refs = (p, v, a, qm + f * (q - qm), f * dq, f * ddq)
        self.N = N

    def ref(self, k: int):
        return tuple(r[:, :, k] for r in self.refs)

    def initial_state(self):
        """Start on the reference, at rest in attitude: x0 (B, 17)."""
        B = self.refs[0].shape[0]
        x = torch.zeros(B, 17, dtype=D64); x[:, 6] = 1.0
        x[:, 0:3] = self.refs[0][:, :, 0]; x[:, 3:6] = self.refs[1][:, :, 0]
        x[:, 13:15] = self.refs[3][:, :, 0]; x[:, 15:17] = self.refs[4][:, :, 0]
        return x


# ============================================================================ wind
class WindModel:
    """World-frame force on the base: per-task steady wind + Ornstein-Uhlenbeck turbulence (std 0.15 N, 0.5 s).
    Draws from the same generator as the references, after them (as in the frozen rollouts)."""

    def __init__(self, steady, dt: float, gen: torch.Generator, ou_sigma: float = 0.15, ou_tc: float = 0.5):
        self.steady = torch.as_tensor(np.asarray(steady), dtype=D64)
        self.gen = gen
        self.a = math.exp(-dt / ou_tc); self.b = ou_sigma * math.sqrt(1 - self.a ** 2)
        self.ou = torch.zeros_like(self.steady)

    def step(self):
        self.ou = self.a * self.ou + self.b * torch.randn(*self.ou.shape, generator=self.gen, dtype=D64)
        return self.steady + self.ou
