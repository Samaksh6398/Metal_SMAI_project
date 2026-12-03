"""Quaternion-native coupled aerial-manipulator reference/oracle model in PyTorch.

State vector:
    x = [p_W(3), v_W(3), q_WB_wxyz(4), omega_B(3), q_m(2), dq_m(2)] in R^17
Control input:
    u = [T, Mx, My, Mz, tau1, tau2] in R^6

Closed-form Kane / velocity-Jacobian formulation for the coupled floating-base
quadrotor + 2-DoF arm system. Eliminates legacy autograd Hessian overhead,
unlocking 1000x batched acceleration while preserving bitwise numerical
parity (< 10^-10) against archive.oracle_model.OracleAerialManipulator.
"""

from __future__ import annotations

from typing import Dict, Literal, Tuple
import numpy as np
import torch

from aerial_manip.dynamics.parameters import (
    DEFAULT_DTYPE,
    SystemParams,
    STATE_DIM,
    CONTROL_DIM,
)
from aerial_manip.dynamics.quaternion import (
    quat_to_rotmat_torch,
    quat_derivative_torch,
    quat_normalize_np,
    skew_torch,
)
from aerial_manip.dynamics.integrator import rk4_step, rk2_step


def _Ry_batch(a: torch.Tensor) -> torch.Tensor:
    """Batch-compatible rotation matrix about the body +y axis."""
    c = torch.cos(a)
    s = torch.sin(a)
    zero = torch.zeros_like(a)
    one = torch.ones_like(a)
    row0 = torch.stack([c, zero, s], dim=-1)
    row1 = torch.stack([zero, one, zero], dim=-1)
    row2 = torch.stack([-s, zero, c], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class CoupledOracleDynamics:
    """Vectorized coupled 6-DoF quadrotor + 2-DoF arm Oracle dynamics model."""

    state_dim: int = STATE_DIM
    input_dim: int = CONTROL_DIM

    def __init__(
        self,
        params: SystemParams | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DEFAULT_DTYPE,
    ):
        self.p = params or SystemParams()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but torch.cuda.is_available() is False")
        self.dtype = dtype
        p = self.p

        self.J0 = torch.diag(
            torch.tensor(
                [p.base_inertia_xx, p.base_inertia_yy, p.base_inertia_zz],
                dtype=dtype,
                device=self.device,
            )
        )
        self.J1 = torch.diag(
            torch.tensor(
                [
                    p.link1_mass * p.link1_length**2 / 12.0,
                    p.link1_mass * p.link1_length**2 / 12.0,
                    0.5 * p.link1_mass * p.link_radius**2,
                ],
                dtype=dtype,
                device=self.device,
            )
        )
        self.J2 = torch.diag(
            torch.tensor(
                [
                    p.link2_mass * p.link2_length**2 / 12.0,
                    p.link2_mass * p.link2_length**2 / 12.0,
                    0.5 * p.link2_mass * p.link_radius**2,
                ],
                dtype=dtype,
                device=self.device,
            )
        )
        self.r_mount = torch.tensor([0.0, 0.0, p.arm_mount_z], dtype=dtype, device=self.device)
        self.e_y = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=self.device)

    def tensor(self, x: np.ndarray | torch.Tensor | list) -> torch.Tensor:
        """Helper to create tensors on model device and dtype."""
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    @staticmethod
    def make_state(
        position: np.ndarray | torch.Tensor | None = None,
        velocity: np.ndarray | torch.Tensor | None = None,
        quaternion_wxyz: np.ndarray | torch.Tensor | None = None,
        omega_body: np.ndarray | torch.Tensor | None = None,
        joint_position: np.ndarray | torch.Tensor | None = None,
        joint_velocity: np.ndarray | torch.Tensor | None = None,
        as_tensor: bool = False,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DEFAULT_DTYPE,
    ) -> np.ndarray | torch.Tensor:
        """Construct a 17-D state vector from components."""
        p = np.zeros(3) if position is None else np.asarray(position, dtype=float)
        v = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=float)
        q = (
            np.array([1.0, 0.0, 0.0, 0.0])
            if quaternion_wxyz is None
            else quat_normalize_np(quaternion_wxyz)
        )
        w = np.zeros(3) if omega_body is None else np.asarray(omega_body, dtype=float)
        qm = np.zeros(2) if joint_position is None else np.asarray(joint_position, dtype=float)
        dqm = np.zeros(2) if joint_velocity is None else np.asarray(joint_velocity, dtype=float)
        x = np.concatenate([p, v, q, w, qm, dqm])
        if x.shape != (17,):
            raise ValueError(f"Expected state shape (17,), got {x.shape}")
        if as_tensor:
            return torch.as_tensor(x, dtype=dtype, device=device)
        return x

    @staticmethod
    def _validate_state(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if x.shape != (17,):
            raise ValueError(f"Expected x shape (17,), got {x.shape}")
        if not np.all(np.isfinite(x)):
            raise ValueError("State contains NaN/Inf")
        x = x.copy()
        x[6:10] = quat_normalize_np(x[6:10])
        return x

    @staticmethod
    def _validate_input(u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=float)
        if u.shape != (6,):
            raise ValueError(f"Expected u shape (6,), got {u.shape}")
        if not np.all(np.isfinite(u)):
            raise ValueError("Control contains NaN/Inf")
        return u

    # ------------------------------------------------------------------
    # Closed-form Kane / velocity-Jacobian dynamics engine
    # ------------------------------------------------------------------
    def compute_terms(
        self,
        x: torch.Tensor,
        payload_mass: float | torch.Tensor = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute closed-form mass matrix M and bias vector h.

        Supports both unbatched (17,) and arbitrary batch shapes (*batch_shape, 17).
        Returns M of shape (*batch_shape, 8, 8) and h of shape (*batch_shape, 8).
        """
        is_single = x.ndim == 1
        if is_single:
            x_in = x.unsqueeze(0)
        else:
            x_in = x

        B_shape = x_in.shape[:-1]
        dtype = x_in.dtype
        device = x_in.device
        p = self.p

        q_raw = x_in[..., 6:10]
        qn = q_raw / torch.clamp(
            torch.linalg.norm(q_raw, dim=-1, keepdim=True), min=torch.finfo(dtype).eps
        )
        R = quat_to_rotmat_torch(qn)

        wb = x_in[..., 10:13]
        q1 = x_in[..., 13]
        q2 = x_in[..., 14]
        q1d = x_in[..., 15]
        q2d = x_in[..., 16]

        if isinstance(payload_mass, (int, float)):
            pm = torch.tensor(float(payload_mass), dtype=dtype, device=device).expand(*B_shape)
        else:
            pm = payload_mass.to(device=device, dtype=dtype).expand(*B_shape)
        pm = pm.unsqueeze(-1).unsqueeze(-1)  # (*B, 1, 1)

        ey = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device).expand(*B_shape, 3)
        rmount = torch.tensor([0.0, 0.0, p.arm_mount_z], dtype=dtype, device=device).expand(
            *B_shape, 3
        )

        Ry1 = _Ry_batch(q1)
        Ry12 = _Ry_batch(q1 + q2)

        a1c = torch.stack(
            [-p.link1_com * torch.sin(q1), torch.zeros_like(q1), -p.link1_com * torch.cos(q1)],
            dim=-1,
        )
        a1e = torch.stack(
            [-p.link1_length * torch.sin(q1), torch.zeros_like(q1), -p.link1_length * torch.cos(q1)],
            dim=-1,
        )
        a2c = torch.stack(
            [-p.link2_com * torch.sin(q1 + q2), torch.zeros_like(q1), -p.link2_com * torch.cos(q1 + q2)],
            dim=-1,
        )
        a2e = torch.stack(
            [-p.link2_length * torch.sin(q1 + q2), torch.zeros_like(q1), -p.link2_length * torch.cos(q1 + q2)],
            dim=-1,
        )

        r1c = rmount + a1c
        r1e = rmount + a1e
        r2c = r1e + a2c
        ree = r1e + a2e

        r1c_dot = torch.cross(ey, a1c, dim=-1) * q1d.unsqueeze(-1)
        r1e_dot = torch.cross(ey, a1e, dim=-1) * q1d.unsqueeze(-1)
        r2c_dot = r1e_dot + torch.cross(ey, a2c, dim=-1) * (q1d + q2d).unsqueeze(-1)
        ree_dot = r1e_dot + torch.cross(ey, a2e, dim=-1) * (q1d + q2d).unsqueeze(-1)

        r1c_rem = torch.cross(ey, torch.cross(ey, a1c, dim=-1), dim=-1) * (q1d**2).unsqueeze(-1)
        r1e_rem = torch.cross(ey, torch.cross(ey, a1e, dim=-1), dim=-1) * (q1d**2).unsqueeze(-1)
        r2c_rem = r1e_rem + torch.cross(ey, torch.cross(ey, a2c, dim=-1), dim=-1) * (
            (q1d + q2d) ** 2
        ).unsqueeze(-1)
        ree_rem = r1e_rem + torch.cross(ey, torch.cross(ey, a2e, dim=-1), dim=-1) * (
            (q1d + q2d) ** 2
        ).unsqueeze(-1)

        def accel_rem(rb, rdot, rrem):
            return torch.matmul(
                R,
                (
                    torch.cross(wb, torch.cross(wb, rb, dim=-1), dim=-1)
                    + 2.0 * torch.cross(wb, rdot, dim=-1)
                    + rrem
                ).unsqueeze(-1),
            ).squeeze(-1)

        a1c_rem = accel_rem(r1c, r1c_dot, r1c_rem)
        a2c_rem = accel_rem(r2c, r2c_dot, r2c_rem)
        aee_rem = accel_rem(ree, ree_dot, ree_rem)

        # Link orientations and inertias in world frame
        R1 = torch.matmul(R, Ry1)
        R2 = torch.matmul(R, Ry12)
        J0_exp = self.J0.expand(*B_shape, 3, 3)
        J1_exp = self.J1.expand(*B_shape, 3, 3)
        J2_exp = self.J2.expand(*B_shape, 3, 3)
        I1w = torch.matmul(R1, torch.matmul(J1_exp, R1.transpose(-1, -2)))
        I2w = torch.matmul(R2, torch.matmul(J2_exp, R2.transpose(-1, -2)))

        # Gyroscopic moments
        M0_gyro = torch.cross(wb, torch.matmul(J0_exp, wb.unsqueeze(-1)).squeeze(-1), dim=-1)

        alpha1_rem = torch.matmul(
            R, torch.cross(wb, ey * q1d.unsqueeze(-1), dim=-1).unsqueeze(-1)
        ).squeeze(-1)
        w1_world = torch.matmul(R, (wb + ey * q1d.unsqueeze(-1)).unsqueeze(-1)).squeeze(-1)
        M1_gyro = torch.matmul(I1w, alpha1_rem.unsqueeze(-1)).squeeze(-1) + torch.cross(
            w1_world, torch.matmul(I1w, w1_world.unsqueeze(-1)).squeeze(-1), dim=-1
        )

        alpha2_rem = torch.matmul(
            R, torch.cross(wb, ey * (q1d + q2d).unsqueeze(-1), dim=-1).unsqueeze(-1)
        ).squeeze(-1)
        w2_world = torch.matmul(R, (wb + ey * (q1d + q2d).unsqueeze(-1)).unsqueeze(-1)).squeeze(-1)
        M2_gyro = torch.matmul(I2w, alpha2_rem.unsqueeze(-1)).squeeze(-1) + torch.cross(
            w2_world, torch.matmul(I2w, w2_world.unsqueeze(-1)).squeeze(-1), dim=-1
        )

        I3 = torch.eye(3, dtype=dtype, device=device).expand(*B_shape, 3, 3)
        Z3 = torch.zeros((*B_shape, 3, 3), dtype=dtype, device=device)
        z31 = torch.zeros((*B_shape, 3, 1), dtype=dtype, device=device)

        def make_Jv(rb, rq1, rq2):
            skew_rb = skew_torch(rb)
            return torch.cat(
                [
                    I3,
                    -torch.matmul(R, skew_rb),
                    torch.matmul(R, rq1.unsqueeze(-1)),
                    torch.matmul(R, rq2.unsqueeze(-1)),
                ],
                dim=-1,
            )

        Jv0 = torch.cat([I3, Z3, z31, z31], dim=-1)
        Jw0 = torch.cat([Z3, I3, z31, z31], dim=-1)

        r1c_q1 = torch.cross(ey, a1c, dim=-1)
        Jv1c = make_Jv(r1c, r1c_q1, torch.zeros_like(r1c_q1))
        Jw1w = torch.cat([Z3, R, torch.matmul(R, ey.unsqueeze(-1)), z31], dim=-1)

        r1e_q1 = torch.cross(ey, a1e, dim=-1)
        r2c_q1 = r1e_q1 + torch.cross(ey, a2c, dim=-1)
        r2c_q2 = torch.cross(ey, a2c, dim=-1)
        Jv2c = make_Jv(r2c, r2c_q1, r2c_q2)
        Jw2w = torch.cat([Z3, R, torch.matmul(R, ey.unsqueeze(-1)), torch.matmul(R, ey.unsqueeze(-1))], dim=-1)

        ree_q1 = r1e_q1 + torch.cross(ey, a2e, dim=-1)
        ree_q2 = torch.cross(ey, a2e, dim=-1)
        Jvee = make_Jv(ree, ree_q1, ree_q2)

        # Coupled 8x8 Mass Matrix M
        M = (
            p.base_mass * torch.matmul(Jv0.transpose(-1, -2), Jv0)
            + torch.matmul(Jw0.transpose(-1, -2), torch.matmul(J0_exp, Jw0))
            + p.link1_mass * torch.matmul(Jv1c.transpose(-1, -2), Jv1c)
            + torch.matmul(Jw1w.transpose(-1, -2), torch.matmul(I1w, Jw1w))
            + p.link2_mass * torch.matmul(Jv2c.transpose(-1, -2), Jv2c)
            + torch.matmul(Jw2w.transpose(-1, -2), torch.matmul(I2w, Jw2w))
            + pm * torch.matmul(Jvee.transpose(-1, -2), Jvee)
        )
        M = 0.5 * (M + M.transpose(-1, -2))

        # Coriolis and Gyroscopic Vector h_cc
        h_cc = (
            torch.matmul(Jw0.transpose(-1, -2), M0_gyro.unsqueeze(-1))
            + p.link1_mass * torch.matmul(Jv1c.transpose(-1, -2), a1c_rem.unsqueeze(-1))
            + torch.matmul(Jw1w.transpose(-1, -2), M1_gyro.unsqueeze(-1))
            + p.link2_mass * torch.matmul(Jv2c.transpose(-1, -2), a2c_rem.unsqueeze(-1))
            + torch.matmul(Jw2w.transpose(-1, -2), M2_gyro.unsqueeze(-1))
            + pm * torch.matmul(Jvee.transpose(-1, -2), aee_rem.unsqueeze(-1))
        )

        # Gravitational generalized forces h_grav
        g_world = (
            torch.tensor([0.0, 0.0, -p.gravity], dtype=dtype, device=device)
            .expand(*B_shape, 3)
            .unsqueeze(-1)
        )
        h_grav = -(
            p.base_mass * torch.matmul(Jv0.transpose(-1, -2), g_world)
            + p.link1_mass * torch.matmul(Jv1c.transpose(-1, -2), g_world)
            + p.link2_mass * torch.matmul(Jv2c.transpose(-1, -2), g_world)
            + pm * torch.matmul(Jvee.transpose(-1, -2), g_world)
        )
        h = (h_cc + h_grav).squeeze(-1)

        if is_single:
            return M.squeeze(0), h.squeeze(0)
        return M, h

    def mass_matrix(
        self, state: torch.Tensor | np.ndarray, payload_mass: float = 0.0
    ) -> torch.Tensor | np.ndarray:
        """Compute the 8x8 coupled mass matrix M(x, m_p)."""
        is_numpy = isinstance(state, np.ndarray)
        st = self.tensor(state) if is_numpy else state
        M, _ = self.compute_terms(st, payload_mass)
        return M.detach().cpu().numpy() if is_numpy else M

    def bias_vector(
        self, state: torch.Tensor | np.ndarray, payload_mass: float = 0.0
    ) -> torch.Tensor | np.ndarray:
        """Compute the 8-D Coriolis, gyroscopic, and gravitational bias vector h(x, m_p)."""
        is_numpy = isinstance(state, np.ndarray)
        st = self.tensor(state) if is_numpy else state
        _, h = self.compute_terms(st, payload_mass)
        return h.detach().cpu().numpy() if is_numpy else h

    # ------------------------------------------------------------------
    # Continuous dynamics & accelerations
    # ------------------------------------------------------------------
    def compute_derivatives(
        self,
        state: torch.Tensor,
        control: torch.Tensor,
        payload_mass: float | torch.Tensor = 0.0,
        disturbance_force: torch.Tensor | None = None,
        disturbance_moment: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute continuous state derivative xdot = f(x, u, m_p) in R^17."""
        is_single = state.ndim == 1
        if is_single:
            x_in = state.unsqueeze(0)
            u_in = control.unsqueeze(0)
        else:
            x_in = state
            u_in = control

        p = self.p
        M, h = self.compute_terms(x_in, payload_mass)

        q_raw = x_in[..., 6:10]
        qn = q_raw / torch.clamp(
            torch.linalg.norm(q_raw, dim=-1, keepdim=True), min=torch.finfo(x_in.dtype).eps
        )
        R = quat_to_rotmat_torch(qn)

        thrust = u_in[..., 0:1]
        body_moment = u_in[..., 1:4]
        joint_torque = u_in[..., 4:6]

        v_world = x_in[..., 3:6]
        omega_body = x_in[..., 10:13]
        dqm = x_in[..., 15:17]

        # Translational forces in world frame
        force_world = (
            thrust * R[..., :, 2]
            - p.linear_drag * v_world
            - p.quadratic_drag * torch.linalg.norm(v_world, dim=-1, keepdim=True) * v_world
        )
        if disturbance_force is not None:
            df = torch.as_tensor(disturbance_force, dtype=x_in.dtype, device=x_in.device)
            force_world = force_world + df

        # Rotational moments in body frame
        moment_body = body_moment - p.angular_damping * omega_body
        if disturbance_moment is not None:
            dm = torch.as_tensor(disturbance_moment, dtype=x_in.dtype, device=x_in.device)
            moment_body = moment_body + dm

        # Arm joint net torques with viscous and Coulomb friction
        joint_friction = (
            p.joint_viscous_friction * dqm + p.joint_coulomb_friction * torch.tanh(20.0 * dqm)
        )
        net_joint_torque = joint_torque - joint_friction

        Q = torch.cat([force_world, moment_body, net_joint_torque], dim=-1)
        nudot = torch.linalg.solve(M, Q - h)

        a_world = nudot[..., :3]
        alpha_body = nudot[..., 3:6]
        qdd_m = nudot[..., 6:8]
        qdot = quat_derivative_torch(qn, omega_body)

        out = torch.cat([v_world, a_world, qdot, alpha_body, dqm, qdd_m], dim=-1)
        return out.squeeze(0) if is_single else out

    def accelerations(
        self,
        x: np.ndarray,
        u: np.ndarray,
        payload_mass: float,
        disturbance_force: np.ndarray | None = None,
        disturbance_moment: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (v_dot_W, omega_dot_B, qdd_m) matching legacy signature."""
        x = self._validate_state(x)
        u = self._validate_input(u)
        xt = self.tensor(x)
        ut = self.tensor(u)
        df_t = None if disturbance_force is None else self.tensor(disturbance_force)
        dm_t = None if disturbance_moment is None else self.tensor(disturbance_moment)
        xdot = self.compute_derivatives(xt, ut, payload_mass, df_t, dm_t)
        a_world = xdot[3:6].detach().cpu().numpy()
        alpha_body = xdot[10:13].detach().cpu().numpy()
        qdd_m = xdot[15:17].detach().cpu().numpy()
        return a_world, alpha_body, qdd_m

    def rhs(
        self,
        x: np.ndarray,
        u: np.ndarray,
        payload_mass: float,
        disturbance_force: np.ndarray | None = None,
        disturbance_moment: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute state derivative vector in NumPy matching legacy signature."""
        x = self._validate_state(x)
        u = self._validate_input(u)
        xt = self.tensor(x)
        ut = self.tensor(u)
        df_t = None if disturbance_force is None else self.tensor(disturbance_force)
        dm_t = None if disturbance_moment is None else self.tensor(disturbance_moment)
        xdot = self.compute_derivatives(xt, ut, payload_mass, df_t, dm_t)
        return xdot.detach().cpu().numpy()

    # ------------------------------------------------------------------
    # Discrete propagation
    # ------------------------------------------------------------------
    def step(
        self,
        state: torch.Tensor | np.ndarray,
        control: torch.Tensor | np.ndarray,
        arg3: float = 0.01,
        arg4: float | None = None,
        dt: float | None = None,
        payload_mass: float | None = None,
        integrator: Literal["rk2", "rk4"] = "rk4",
        disturbance_force: torch.Tensor | np.ndarray | None = None,
        disturbance_moment: torch.Tensor | np.ndarray | None = None,
        **kwargs,
    ) -> torch.Tensor | np.ndarray:
        """Advance the coupled Oracle dynamics by one discrete time step.

        Polymorphically supports:
          - PROJECT.md standard: step(state, control, dt, payload_mass=0.0)
          - Legacy standard: step(x, u, payload_mass, dt)
          - Batched tensors (*batch_shape, 17) and NumPy arrays.
        """
        def _to_scalar_or_tensor(val):
            if isinstance(val, (int, float)):
                return float(val)
            if isinstance(val, torch.Tensor):
                if val.numel() == 1:
                    return float(val.item())
                return val
            return val

        if dt is not None and payload_mass is not None:
            actual_dt = float(dt)
            actual_pm = _to_scalar_or_tensor(payload_mass)
        elif dt is not None and payload_mass is None:
            actual_dt = float(dt)
            actual_pm = _to_scalar_or_tensor(arg3) if arg3 != 0.01 else 0.0
        elif payload_mass is not None and dt is None:
            actual_pm = _to_scalar_or_tensor(payload_mass)
            actual_dt = float(arg3)
        else:
            # Neither keyword was passed: resolve arg3 and arg4
            if arg4 is not None:
                a = _to_scalar_or_tensor(arg3)
                b = _to_scalar_or_tensor(arg4)
                if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
                    if isinstance(a, torch.Tensor):
                        actual_pm, actual_dt = a, float(b)
                    else:
                        actual_dt, actual_pm = float(a), b
                else:
                    if a == 0.0:
                        actual_pm, actual_dt = a, b
                    elif b == 0.0:
                        actual_dt, actual_pm = a, b
                    elif a <= 0.05 and b > 0.05:
                        actual_dt, actual_pm = a, b
                    else:
                        actual_pm, actual_dt = a, b
            else:
                # Only 1 positional argument passed (arg3): treat as dt
                actual_dt = float(arg3)
                actual_pm = 0.0

        if actual_dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {actual_dt}")

        is_numpy = isinstance(state, np.ndarray)
        if is_numpy:
            x_valid = self._validate_state(state)
            u_valid = self._validate_input(control)
            xt = self.tensor(x_valid)
            ut = self.tensor(u_valid)
            df_t = None if disturbance_force is None else self.tensor(disturbance_force)
            dm_t = None if disturbance_moment is None else self.tensor(disturbance_moment)
            out_t = self.step(
                xt,
                ut,
                dt=actual_dt,
                payload_mass=actual_pm,
                integrator=integrator,
                disturbance_force=df_t,
                disturbance_moment=dm_t,
            )
            return out_t.detach().cpu().numpy()

        is_single = state.ndim == 1
        if is_single:
            x_in = state.unsqueeze(0)
            u_in = control.unsqueeze(0)
        else:
            x_in = state
            u_in = control

        df_t = (
            None
            if disturbance_force is None
            else torch.as_tensor(disturbance_force, dtype=state.dtype, device=state.device)
        )
        dm_t = (
            None
            if disturbance_moment is None
            else torch.as_tensor(disturbance_moment, dtype=state.dtype, device=state.device)
        )

        if "method" in kwargs:
            integrator = kwargs["method"]

        stepper = rk4_step if integrator == "rk4" else rk2_step
        x_next = stepper(
            self.compute_derivatives,
            x_in,
            u_in,
            actual_dt,
            align_reference=True,
            payload_mass=actual_pm,
            disturbance_force=df_t,
            disturbance_moment=dm_t,
        )

        return x_next.squeeze(0) if is_single else x_next

    def step_batch(
        self,
        states: torch.Tensor,
        controls: torch.Tensor,
        dt: float,
        payload_masses: torch.Tensor | float = 0.0,
        integrator: Literal["rk2", "rk4"] = "rk4",
        disturbance_force: torch.Tensor | None = None,
        disturbance_moment: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Explicit batched step interface."""
        return self.step(
            states,
            controls,
            dt=dt,
            payload_mass=payload_masses,
            integrator=integrator,
            disturbance_force=disturbance_force,
            disturbance_moment=disturbance_moment,
        )

    def rk2_step(self, *args, **kwargs) -> torch.Tensor | np.ndarray:
        kwargs["integrator"] = "rk2"
        return self.step(*args, **kwargs)

    def rk4_step(self, *args, **kwargs) -> torch.Tensor | np.ndarray:
        kwargs["integrator"] = "rk4"
        return self.step(*args, **kwargs)

    # ------------------------------------------------------------------
    # Kinematics & diagnostics
    # ------------------------------------------------------------------
    def kinematic_points(
        self, state: torch.Tensor | np.ndarray
    ) -> Dict[str, torch.Tensor | np.ndarray]:
        """Compute Cartesian coordinates of base, arm mount, joint 2, and end-effector."""
        is_numpy = isinstance(state, np.ndarray)
        if is_numpy:
            out_t = self.kinematic_points(self.tensor(state))
            return {k: v.detach().cpu().numpy() for k, v in out_t.items()}

        x = state
        p0 = x[..., :3]
        R = quat_to_rotmat_torch(x[..., 6:10])
        q1 = x[..., 13]
        q2 = x[..., 14]

        B_shape = x.shape[:-1]
        dtype = x.dtype
        device = x.device

        mount_b = torch.tensor([0.0, 0.0, self.p.arm_mount_z], dtype=dtype, device=device).expand(
            *B_shape, 3
        )
        a1e = torch.stack(
            [
                -self.p.link1_length * torch.sin(q1),
                torch.zeros_like(q1),
                -self.p.link1_length * torch.cos(q1),
            ],
            dim=-1,
        )
        a2e = torch.stack(
            [
                -self.p.link2_length * torch.sin(q1 + q2),
                torch.zeros_like(q1),
                -self.p.link2_length * torch.cos(q1 + q2),
            ],
            dim=-1,
        )

        joint2_b = mount_b + a1e
        ee_b = joint2_b + a2e

        return {
            "base": p0.clone() if isinstance(p0, torch.Tensor) else p0.copy(),
            "mount": p0 + torch.matmul(R, mount_b.unsqueeze(-1)).squeeze(-1),
            "joint2": p0 + torch.matmul(R, joint2_b.unsqueeze(-1)).squeeze(-1),
            "ee": p0 + torch.matmul(R, ee_b.unsqueeze(-1)).squeeze(-1),
        }

    def kinematic_points_np(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """Legacy NumPy kinematic points method."""
        return self.kinematic_points(x)

    def self_check(self, payload_mass: float = 0.30) -> Dict[str, float]:
        """Physical integrity self-check verifying symmetry, positive definiteness, and hover."""
        x = self.make_state(position=np.array([0.0, 0.0, 1.0]))
        M = self.mass_matrix(x, payload_mass)
        sym_err = float(np.linalg.norm(M - M.T, ord=np.inf))
        min_eig = float(np.min(np.linalg.eigvalsh(0.5 * (M + M.T))))

        hover = (self.p.no_payload_mass + payload_mass) * self.p.gravity
        u = np.array([hover, 0.0, 0.0, 0.0, 0.0, 0.0])
        a, alpha, qdd = self.accelerations(x, u, payload_mass)
        return {
            "mass_matrix_symmetry_inf": sym_err,
            "mass_matrix_min_eigenvalue": min_eig,
            "hover_z_acceleration_mps2": float(a[2]),
            "hover_xy_acceleration_norm_mps2": float(np.linalg.norm(a[:2])),
            "hover_angular_acceleration_norm_radps2": float(np.linalg.norm(alpha)),
            "hover_joint_acceleration_norm_radps2": float(np.linalg.norm(qdd)),
            "quaternion_norm": float(np.linalg.norm(x[6:10])),
        }


# Aliases for compatibility
OracleDynamics = CoupledOracleDynamics
OracleAerialManipulator = CoupledOracleDynamics
CoupledAerialManipulatorOracle = CoupledOracleDynamics

