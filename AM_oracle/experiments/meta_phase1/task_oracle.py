"""Task-batched oracle for Meta-L Phase-1 theory validation.

Wraps aerial_manip.dynamics.oracle.CoupledOracleDynamics so that every batch
element can carry its own physical parameters (one "task" / environment e).
Nothing in the original package is modified.

Randomised per task (pi_e):
    payload mass m_p, base mass, base inertia (xx, yy, zz), link masses (2),
    linear / quadratic translational drag, angular damping,
    joint viscous / Coulomb friction, steady wind force (3, world frame),
    motor time constant (rollouts only).
"""

from __future__ import annotations

from dataclasses import dataclass, asdict, field
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import torch

from aerial_manip.dynamics.oracle import CoupledOracleDynamics
from aerial_manip.dynamics.parameters import SystemParams

DT = torch.float64

# Single frozen label matrix shared by every stage (sim, Isaac, Gazebo, hardware):
# taken from the URDL hardware controller table.
M_BAR_LABEL = np.array([2.0, 2.0, 2.0, 0.02, 0.02, 0.02, 0.05, 0.05])


@dataclass
class TaskRanges:
    """Sampling ranges. Multiplicative ranges are relative to SystemParams()."""

    payload: Tuple[float, float] = (0.0, 0.30)        # kg (absolute)
    base_mass: Tuple[float, float] = (0.85, 1.15)     # x nominal
    base_inertia: Tuple[float, float] = (0.80, 1.20)  # x nominal, per axis
    link_mass: Tuple[float, float] = (0.80, 1.20)     # x nominal, per link
    lin_drag: Tuple[float, float] = (0.50, 1.50)
    quad_drag: Tuple[float, float] = (0.50, 1.50)
    ang_damp: Tuple[float, float] = (0.70, 1.30)
    joint_fric: Tuple[float, float] = (0.70, 1.30)
    wind_xy: float = 1.0                              # N, |component| <= wind_xy
    wind_z: float = 0.3                               # N
    motor_tau: Tuple[float, float] = (0.02, 0.06)     # s

    def scaled(self, s: float) -> "TaskRanges":
        """Widen every multiplicative range about 1 by factor s (for OOD)."""
        def w(r):
            lo, hi = r
            return (1.0 - s * (1.0 - lo), 1.0 + s * (hi - 1.0))
        return TaskRanges(
            payload=self.payload, base_mass=w(self.base_mass), base_inertia=w(self.base_inertia),
            link_mass=w(self.link_mass), lin_drag=w(self.lin_drag), quad_drag=w(self.quad_drag),
            ang_damp=w(self.ang_damp), joint_fric=w(self.joint_fric),
            wind_xy=self.wind_xy * s, wind_z=self.wind_z * s, motor_tau=self.motor_tau,
        )


def sample_tasks(n: int, ranges: TaskRanges, rng: np.random.Generator) -> Dict[str, np.ndarray]:
    sp = SystemParams()
    U = lambda r, size=None: rng.uniform(r[0], r[1], size=size if size is not None else n)
    return {
        "payload": U(ranges.payload),
        "base_mass": sp.base_mass * U(ranges.base_mass),
        "Ixx": sp.base_inertia_xx * U(ranges.base_inertia),
        "Iyy": sp.base_inertia_yy * U(ranges.base_inertia),
        "Izz": sp.base_inertia_zz * U(ranges.base_inertia),
        "link1_mass": sp.link1_mass * U(ranges.link_mass),
        "link2_mass": sp.link2_mass * U(ranges.link_mass),
        "linear_drag": sp.linear_drag * U(ranges.lin_drag),
        "quadratic_drag": sp.quadratic_drag * U(ranges.quad_drag),
        "angular_damping": sp.angular_damping * U(ranges.ang_damp),
        "joint_viscous_friction": sp.joint_viscous_friction * U(ranges.joint_fric),
        "joint_coulomb_friction": sp.joint_coulomb_friction * U(ranges.joint_fric),
        "wind": np.stack([
            rng.uniform(-ranges.wind_xy, ranges.wind_xy, n),
            rng.uniform(-ranges.wind_xy, ranges.wind_xy, n),
            rng.uniform(-ranges.wind_z, ranges.wind_z, n)], axis=-1),
        "motor_tau": U(ranges.motor_tau),
    }


def repeat_tasks(tp: Dict[str, np.ndarray], k: int) -> Dict[str, np.ndarray]:
    """Repeat each task k times (task-major) so a flat batch is (E*k)."""
    return {key: np.repeat(v, k, axis=0) for key, v in tp.items()}


class TaskBatchOracle(CoupledOracleDynamics):
    """CoupledOracleDynamics with per-batch-element physical parameters."""

    def __init__(self, tp: Dict[str, np.ndarray]):
        base = SystemParams()
        self.device = torch.device("cpu")
        self.dtype = DT
        B = len(tp["payload"])
        self.B = B
        t = lambda a: torch.as_tensor(np.asarray(a), dtype=DT)
        p = SimpleNamespace(**asdict(base))
        p.base_mass = t(tp["base_mass"]).view(B, 1, 1)
        p.link1_mass = t(tp["link1_mass"]).view(B, 1, 1)
        p.link2_mass = t(tp["link2_mass"]).view(B, 1, 1)
        p.linear_drag = t(tp["linear_drag"]).view(B, 1)
        p.quadratic_drag = t(tp["quadratic_drag"]).view(B, 1)
        p.angular_damping = t(tp["angular_damping"]).view(B, 1)
        p.joint_viscous_friction = t(tp["joint_viscous_friction"]).view(B, 1)
        p.joint_coulomb_friction = t(tp["joint_coulomb_friction"]).view(B, 1)
        p.no_payload_mass = None
        self.p = p
        self.payload = t(tp["payload"])
        self.wind = t(tp["wind"])
        self.motor_tau = t(tp["motor_tau"]).view(B, 1)

        m1 = t(tp["link1_mass"]); m2 = t(tp["link2_mass"])
        l1, l2, rr = base.link1_length, base.link2_length, base.link_radius
        self.J0 = torch.diag_embed(torch.stack([t(tp["Ixx"]), t(tp["Iyy"]), t(tp["Izz"])], -1))
        self.J1 = torch.diag_embed(torch.stack([m1 * l1**2 / 12, m1 * l1**2 / 12, 0.5 * m1 * rr**2], -1))
        self.J2 = torch.diag_embed(torch.stack([m2 * l2**2 / 12, m2 * l2**2 / 12, 0.5 * m2 * rr**2], -1))
        self.r_mount = torch.tensor([0.0, 0.0, base.arm_mount_z], dtype=DT)
        self.e_y = torch.tensor([0.0, 1.0, 0.0], dtype=DT)

    # --- generalised force bookkeeping -------------------------------------
    def dissipative(self, x: torch.Tensor) -> torch.Tensor:
        """D_e(nu): drag, angular damping and joint friction (enters as -D in Q)."""
        p = self.p
        v = x[..., 3:6]; w = x[..., 10:13]; dq = x[..., 15:17]
        Dv = p.linear_drag * v + p.quadratic_drag * torch.linalg.norm(v, dim=-1, keepdim=True) * v
        Dw = p.angular_damping * w
        Dq = p.joint_viscous_friction * dq + p.joint_coulomb_friction * torch.tanh(20.0 * dq)
        return torch.cat([Dv, Dw, Dq], dim=-1)

    def wind_gen(self) -> torch.Tensor:
        z = torch.zeros(self.B, 5, dtype=DT)
        return torch.cat([self.wind, z], dim=-1)


def tau_gen_from_u(x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    """Generalised wrench [F_W(3), M_B(3), tau_m(2)] from actuator command u in R^6."""
    from aerial_manip.dynamics.quaternion import quat_to_rotmat_torch
    q = x[..., 6:10]
    q = q / torch.linalg.norm(q, dim=-1, keepdim=True)
    R = quat_to_rotmat_torch(q)
    F = R[..., :, 2] * u[..., 0:1]
    return torch.cat([F, u[..., 1:4], u[..., 4:6]], dim=-1)
