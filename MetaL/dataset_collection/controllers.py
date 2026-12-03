"""Data-collection controllers and the v1 collection loop (moved here from MetaL/harness.py, 2026-11-22).
LeeCollector (the original Lee SE(3) collector, every dataset before 2026-11-22), AerialGymLeeCollector (Aerial Gym's
own Lee controller + trajectory feed-forward), ASMCNominalCollector, collect() (the v1 loop) and _arm_id_rb.
They shape the motions in the data, never the labels (the labels come from the simulator's physics)."""
from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch

from ..config import RobotConfig
from ..controller import ASMC
from ..measurement import SensorModel, quat_to_rotmat
from ..rb import RigidBody
from ..runtime import MetaLFF, OracleModelFF, Runtime
from .sim.adapter import SimAdapter
from .sim.scenario import TaskRanges, TrajectoryManager, WindModel, sample_tasks, task_k, task_pi

D64 = torch.float64


# ============================================================================ data-collection controllers
class LeeCollector:
    """Lee-style SE(3) position/attitude controller + nominal computed-torque arm feed-forward (with integral).
    Uses only a fixed nominal model: it shapes the data, never the labels. Port of rollout.BatchedGeometricController.
    att_id(x, alpha) -> M_b and arm_id(x, ddq) -> tau_arm come from the adapter (nominal model)."""

    def __init__(self, cfg: RobotConfig, B: int, att_id, arm_id):
        self.B, self.dt, self.att_id, self.arm_id = B, cfg.dt, att_id, arm_id
        self.m = 3.0
        self.kp = torch.tensor([5.0, 5.0, 7.0], dtype=D64); self.kd = torch.tensor([4.0, 4.0, 5.0], dtype=D64)
        self.ki = torch.tensor([0.8, 0.8, 2.0], dtype=D64)
        self.kR = torch.tensor([64.0, 64.0, 25.0], dtype=D64); self.kw = torch.tensor([12.0, 12.0, 8.0], dtype=D64)
        self.kiR = torch.tensor([20.0, 20.0, 5.0], dtype=D64); self.ieR = torch.zeros(B, 3, dtype=D64)
        self.kiq = torch.tensor([6.0, 5.0], dtype=D64); self.ieq = torch.zeros(B, 2, dtype=D64)
        self.ie = torch.zeros(B, 3, dtype=D64)
        self.g = cfg.gravity
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)

    def __call__(self, x, ref):
        """Returns u (B,6): [T, M_b] clamped, arm entries = feed-forward (the adapter adds the servo PD)."""
        p, v, a, q_d, dq_d, ddq_d = ref
        R = quat_to_rotmat(x[:, 6:10] / x[:, 6:10].norm(dim=-1, keepdim=True))
        ep = p - x[:, 0:3]; ev = v - x[:, 3:6]
        self.ie = torch.clamp(self.ie + ep * self.dt, -2.0, 2.0)
        F = self.m * (a + self.kp * ep + self.kd * ev + self.ki * self.ie)
        F[:, 2] += self.m * self.g
        b3 = R[:, :, 2]
        T = (F * b3).sum(-1, keepdim=True)
        b3d = F / F.norm(dim=-1, keepdim=True)
        b1c = torch.zeros_like(b3d); b1c[:, 0] = 1.0
        b2d = torch.cross(b3d, b1c, dim=-1); b2d = b2d / b2d.norm(dim=-1, keepdim=True)
        b1d = torch.cross(b2d, b3d, dim=-1)
        Rd = torch.stack([b1d, b2d, b3d], -1)
        E = Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd
        eR = 0.5 * torch.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
        w = x[:, 10:13]
        self.ieR = torch.clamp(self.ieR + eR * self.dt, -0.5, 0.5)
        alpha_cmd = -self.kR * eR - self.kw * w - self.kiR * self.ieR
        Mb = self.att_id(x, alpha_cmd)
        self.ieq = torch.clamp(self.ieq + (q_d - x[:, 13:15]) * self.dt, -0.15, 0.15)
        tau_ff = self.arm_id(x, ddq_d) + self.kiq * self.ieq
        u4 = torch.max(torch.min(torch.cat([T, Mb], -1), self.u_max[:4]), self.u_min[:4])
        return torch.cat([u4, tau_ff], -1)


class AerialGymLeeCollector:
    """Aerial Gym's own Lee controller (aerial_gym/control/controllers/base_lee_controller.py), flying the trajectory.

    The control law is Aerial Gym's: compute_acceleration (position + velocity error, gains, position integral),
    calculate_desired_orientation_for_position_velocity_control (force -> attitude) and compute_body_torque (attitude
    error -> body torque). Its LeePositionController passes a ZERO velocity setpoint and no acceleration; here the
    trajectory's velocity is the setpoint and its acceleration is added as feed-forward -- the only part that is ours,
    besides the arm feed-forward (nominal computed torque + integral, as LeeCollector; Aerial Gym's arm controller is
    a plain joint PD with no feed-forward). Position-loop gains = LeeCollector's (kp 5/5/7, kd 4/4/5, ki 0.8/0.8/2);
    attitude gains = Aerial Gym's from sim_setup.build_x500arm_env (tuned for the x500) x5 for the heavier Tarot (AG_ROT_SCALE).
    ag_controller: the adapter's Aerial Gym controller instance (AerialGymAdapter.ag_controller)."""

    def __init__(self, cfg: RobotConfig, B: int, ag_controller, arm_id):
        from aerial_gym.control.controllers.base_lee_controller import \
            calculate_desired_orientation_for_position_velocity_control as desired_q
        from aerial_gym.utils.math import quat_rotate_inverse, quat_to_rotation_matrix
        self._desired_q, self._qri, self._q2R = desired_q, quat_rotate_inverse, quat_to_rotation_matrix
        self.c, self.B, self.dt, self.arm_id = ag_controller, B, cfg.dt, arm_id
        c, dev = self.c, self.c.device
        import os
        if os.environ.get("AG_POS_GAINS", "ours") == "ours":           # LeeCollector's position loop
            c.K_pos_tensor_current[:] = torch.tensor([5.0, 5.0, 7.0], device=dev)
            c.K_linvel_tensor_current[:] = torch.tensor([4.0, 4.0, 5.0], device=dev)
            c.K_pos_int_tensor_current[:] = torch.tensor([0.8, 0.8, 2.0], device=dev)
            c.pos_int_dt, c.pos_int_limit_mps = cfg.dt, 4.0
        rs = float(os.environ.get("AG_ROT_SCALE", "5.0"))   # attitude gains x5: sim_setup tuned them for the x500; the Tarot
        # has ~1.8x its inertia. 2026-11-23 sweep, 64 drones x 60 s: x1 20/64 kept, x1.8 56, x2.5 64 (81 mm), x3.5 64 (67 mm),
        # x5 64/64, median 58 mm, p99 0.45 m -- vs LeeCollector 61/64, 54 mm, p99 0.51 m.
        c.K_rot_tensor_current[:] = c.K_rot_tensor_current * rs
        c.K_angvel_tensor_current[:] = c.K_angvel_tensor_current * rs
        c.pos_int[:] = 0.0
        self.yaw = torch.zeros(B, device=dev)
        self.kiq = torch.tensor([6.0, 5.0], dtype=D64); self.ieq = torch.zeros(B, 2, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)

    def __call__(self, x, ref):
        """Returns u (B,6): [T, M_b] clamped, arm entries = feed-forward (the adapter adds the servo PD)."""
        p, v, a, q_d, dq_d, ddq_d = ref
        c = self.c
        G = lambda t: t.to(c.device, torch.float32)
        acc = c.compute_acceleration(G(p), self._qri(c.robot_vehicle_orientation, G(v))) + G(a)   # Aerial Gym + feed-forward
        forces = (acc - c.gravity) * c.mass
        T = torch.sum(forces * self._q2R(c.robot_orientation)[:, :, 2], dim=1, keepdim=True)
        c.desired_quat[:] = self._desired_q(forces, self.yaw, c.buffer_tensor)
        c.desired_body_angvel[:] = 0.0
        Mb = c.compute_body_torque(c.desired_quat, c.desired_body_angvel)
        u4 = torch.cat([T, Mb], -1).to("cpu", D64)
        u4 = torch.max(torch.min(u4, self.u_max[:4]), self.u_min[:4])
        self.ieq = torch.clamp(self.ieq + (q_d - x[:, 13:15]) * self.dt, -0.15, 0.15)
        tau_ff = self.arm_id(x, ddq_d) + self.kiq * self.ieq
        return torch.cat([u4, tau_ff], -1)


class ASMCNominalCollector:
    """The closed-loop controller with the nominal URDF feed-forward on the TRUE state, omega_dot = 0 (H4).
    Generates the 'different controller' split (E9)."""

    def __init__(self, cfg: RobotConfig, B: int, Mbar, att_id):
        self.ctrl = ASMC(cfg, B, Mbar, att_id)
        self.rbm = RigidBody(cfg)
        self.pi0 = torch.as_tensor(self.rbm.pi_nominal(), dtype=D64)

    def __call__(self, x, ref):
        s, acc_r, _ = self.ctrl.reference(x, ref)
        R = quat_to_rotmat(x[:, 6:10] / x[:, 6:10].norm(dim=-1, keepdim=True))
        Y = self.rbm.regressor(R, x[:, 10:13], torch.zeros_like(x[:, 10:13]), x[:, 13:15], x[:, 15:17], acc_r[:, :3], acc_r[:, 3:])
        return self.ctrl.command(x, s, Y @ self.pi0)


@torch.no_grad()
def collect(adapter: SimAdapter, cfg: RobotConfig, tasks: Dict, traj: str, seed: int, duration: float = 30.0,
            controller: str = "lee", Mbar=None) -> Dict:
    """One batch of episodes for the dataset (no pick/place). Returns numpy arrays (B, N, ...) ready for
    MetaL.data.builder.build: X, U, TG, TGI, NUD, M55 (or None), refs."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    B = len(tasks["payload"])
    tm = TrajectoryManager(traj, B, duration, cfg.dt, g, cfg.arm_speed_max)
    adapter.reset(tasks, tm.initial_state(), thrust0=(tasks["payload"].mean() + cfg.m_urdf) * cfg.gravity)
    wind = WindModel(tasks["wind"], cfg.dt, g)
    if controller == "lee":
        ctrl = LeeCollector(cfg, B, adapter.attitude_id(), adapter.arm_id() if hasattr(adapter, "arm_id") else _arm_id_rb(cfg))
    elif controller == "asmc_h4":
        Mbar = RigidBody(cfg).mbar() if Mbar is None else Mbar
        ctrl = ASMCNominalCollector(cfg, B, Mbar, adapter.attitude_id())
    else:
        raise ValueError(controller)
    N = tm.N
    X = torch.empty(B, N, 17, dtype=D64); U = torch.empty(B, N, 6, dtype=D64)
    TG = torch.empty(B, N, 8, dtype=D64); TGI = torch.empty(B, N, 8, dtype=D64); NUD = torch.empty(B, N, 8, dtype=D64)
    for k in range(N):
        ref = tm.ref(k)
        x = adapter.state()
        X[:, k] = x
        u = ctrl(x, ref)
        df = wind.step()
        out = adapter.step(u, ref[3], ref[4], df)
        U[:, k] = out["u_first"]; TG[:, k] = out["tg8"]; TGI[:, k] = out["tgi8"]; NUD[:, k] = out["nud"]
        if not torch.isfinite(adapter.state()).all():
            raise FloatingPointError(f"divergence at step {k}")
    M55 = adapter.mass_matrix_rows(X)
    return dict(X=X.numpy(), U=U.numpy(), TG=TG.numpy(), TGI=TGI.numpy(), NUD=NUD.numpy(),
                M55=None if M55 is None else M55.numpy(), refs=[r.permute(0, 2, 1).numpy() for r in tm.refs])


def _arm_id_rb(cfg: RobotConfig):
    """Generic nominal arm inverse dynamics from the regressor: arm rows of Y_rb(p_ddot = 0, w_dot = 0, a_ddot) pi0."""
    rbm = RigidBody(cfg); pi0 = torch.as_tensor(rbm.pi_nominal(), dtype=D64)

    def f(x, ddq):
        R = quat_to_rotmat(x[:, 6:10] / x[:, 6:10].norm(dim=-1, keepdim=True))
        z3 = torch.zeros_like(x[:, :3])
        return (rbm.regressor(R, x[:, 10:13], z3, x[:, 13:15], x[:, 15:17], z3, ddq) @ pi0)[:, 3:5]
    return f


# ============================================================================ closed loop (E5, E10)
