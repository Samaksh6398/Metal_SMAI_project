"""Vectorized, decoupled nominal aerial manipulation dynamics model in PyTorch.

Treats the quadrotor base and 2-DoF planar arm as independent subsystems:
  - Quadrotor: constant total mass 3.0 kg, frozen diagonal inertia, linear drag.
  - Arm: planar 2R robot, downward-zero convention, viscous friction, no base reaction.

Guarantees bitwise/float64 parity (< 10^-10) against archive DecoupledNominalModel.
Fully vectorized across single-state (17,) and arbitrary batch shapes (*batch_shape, 17).
"""

from __future__ import annotations

from typing import Dict, Tuple
import numpy as np
import torch

from aerial_manip.dynamics.parameters import (
    DEFAULT_DTYPE,
    NominalParams,
    STATE_DIM,
    CONTROL_DIM,
)
from aerial_manip.dynamics.quaternion import (
    quat_to_rotmat_torch,
    quat_derivative_torch,
    project_state_torch,
    project_state_np,
    add_residual_torch,
    additive_state_residual_np,
)


class DecoupledNominalDynamics:
    """Vectorized decoupled nominal aerial manipulator dynamics model."""

    state_dim: int = STATE_DIM
    input_dim: int = CONTROL_DIM

    def __init__(
        self,
        params: NominalParams | None = None,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = DEFAULT_DTYPE,
    ):
        self.p = params or NominalParams()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("device='cuda' requested but torch.cuda.is_available() is False")
        self.dtype = dtype

        self.J = torch.diag(
            torch.tensor(
                [self.p.inertia_xx, self.p.inertia_yy, self.p.inertia_zz],
                dtype=dtype,
                device=self.device,
            )
        )
        self.e3 = torch.tensor([0.0, 0.0, 1.0], dtype=dtype, device=self.device)

    def tensor(self, x: np.ndarray | torch.Tensor | list) -> torch.Tensor:
        """Helper to create tensors on model device and dtype."""
        return torch.as_tensor(x, dtype=self.dtype, device=self.device)

    # ------------------------------------------------------------------
    # Fixed-base planar 2R arm terms
    # ------------------------------------------------------------------
    def arm_terms(
        self, q: torch.Tensor, dq: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute M(q), c(q, dq), g(q) for the independent planar 2R arm.

        Supports both single (2,) and batched (*batch_shape, 2) inputs.
        Downward-vertical convention: q1 = q2 = 0 is hanging downwards.
        """
        p = self.p
        q1 = q[..., 0]
        q2 = q[..., 1]
        dq1 = dq[..., 0]
        dq2 = dq[..., 1]

        c2, s2 = torch.cos(q2), torch.sin(q2)

        m1, m2, mp = p.link1_mass, p.link2_mass, p.payload_mass_est
        l1, l2 = p.link1_length, p.link2_length
        lc1, lc2, g0 = p.link1_com, p.link2_com, p.gravity

        # Slender-link inertias about link COMs
        I1 = m1 * l1**2 / 12.0
        I2 = m2 * l2**2 / 12.0

        M11 = (
            I1
            + I2
            + m1 * lc1**2
            + m2 * (l1**2 + lc2**2 + 2.0 * l1 * lc2 * c2)
            + mp * (l1**2 + l2**2 + 2.0 * l1 * l2 * c2)
        )
        M12 = I2 + m2 * (lc2**2 + l1 * lc2 * c2) + mp * (l2**2 + l1 * l2 * c2)
        M22 = torch.full_like(M11, I2 + m2 * lc2**2 + mp * l2**2)

        M = torch.stack(
            [
                torch.stack([M11, M12], dim=-1),
                torch.stack([M12, M22], dim=-1),
            ],
            dim=-2,
        )

        h = (m2 * l1 * lc2 + mp * l1 * l2) * s2
        cvec = torch.stack(
            [
                -h * (2.0 * dq1 * dq2 + dq2 * dq2),
                h * dq1 * dq1,
            ],
            dim=-1,
        )

        # Downward-zero convention: potential is minimal at q1=q2=0
        g1 = g0 * (
            (m1 * lc1 + m2 * l1 + mp * l1) * torch.sin(q1)
            + (m2 * lc2 + mp * l2) * torch.sin(q1 + q2)
        )
        g2 = g0 * (m2 * lc2 + mp * l2) * torch.sin(q1 + q2)
        gvec = torch.stack([g1, g2], dim=-1)

        return M, cvec, gvec

    def arm_gravity_torque(self, q: torch.Tensor) -> torch.Tensor:
        """Compute gravity torque g(q)."""
        _, _, g = self.arm_terms(q, torch.zeros_like(q))
        return g

    # ------------------------------------------------------------------
    # Continuous dynamics
    # ------------------------------------------------------------------
    def continuous(self, x: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
        """Compute continuous-time state derivatives xdot = f_nom(x, u).

        Supports both (17,) and (*batch_shape, 17) state tensors.
        """
        is_single = x.ndim == 1
        if is_single:
            if x.shape != (17,):
                raise ValueError(f"Expected state shape (17,), got {tuple(x.shape)}")
            if u.shape != (6,):
                raise ValueError(f"Expected control shape (6,), got {tuple(u.shape)}")
            x = x.unsqueeze(0)
            u = u.unsqueeze(0)
        else:
            if x.shape[-1] != 17:
                raise ValueError(f"Expected state trailing dimension 17, got {x.shape[-1]}")
            if u.shape[-1] != 6:
                raise ValueError(f"Expected control trailing dimension 6, got {u.shape[-1]}")

        x = project_state_torch(x)
        p = self.p

        vel = x[..., 3:6]
        quat = x[..., 6:10]
        omega = x[..., 10:13]
        qarm = x[..., 13:15]
        dqarm = x[..., 15:17]

        thrust = u[..., 0:1]
        moment = u[..., 1:4]
        tau = u[..., 4:6]

        R = quat_to_rotmat_torch(quat)
        mass = p.total_mass
        gravity = p.gravity
        drag = p.linear_drag

        pdot = vel
        # R[:, 2] is column 2
        r_col2 = R[..., :, 2]
        vdot = (thrust / mass) * r_col2 - gravity * self.e3 - (drag / mass) * vel
        qdot = quat_derivative_torch(quat, omega)

        # Angular dynamics: J \dot{omega} = moment - omega x (J omega) - damp * omega
        Jomega = (self.J @ omega.unsqueeze(-1)).squeeze(-1)
        cross_term = torch.cross(omega, Jomega, dim=-1)
        damp = p.angular_damping
        rot_rhs = moment - cross_term - damp * omega

        J_exp = self.J.expand(*rot_rhs.shape[:-1], 3, 3)
        omegadot = torch.linalg.solve(J_exp, rot_rhs)

        # Manipulator dynamics
        M, c, g = self.arm_terms(qarm, dqarm)
        b = p.joint_viscous_friction
        arm_rhs = tau - c - g - b * dqarm
        qdd = torch.linalg.solve(M, arm_rhs)

        out = torch.cat([pdot, vdot, qdot, omegadot, dqarm, qdd], dim=-1)
        return out.squeeze(0) if is_single else out

    def compute_derivatives(
        self, state: torch.Tensor, control: torch.Tensor, payload_mass: float = 0.0
    ) -> torch.Tensor:
        """Standard interface alias for continuous(state, control)."""
        return self.continuous(state, control)

    # ------------------------------------------------------------------
    # Discrete propagation
    # ------------------------------------------------------------------
    def _project_relative(
        self, x: torch.Tensor, qref: torch.Tensor
    ) -> torch.Tensor:
        return project_state_torch(x, quat_reference=qref)

    def step_nominal(
        self,
        x: torch.Tensor,
        u: torch.Tensor,
        dt: float,
        method: str = "rk2",
    ) -> torch.Tensor:
        """Integrate f_nom over one step without a learned residual."""
        is_single = x.ndim == 1
        if is_single:
            x_in = x.unsqueeze(0)
            u_in = u.unsqueeze(0)
        else:
            x_in = x
            u_in = u

        x_in = project_state_torch(x_in)
        qref = x_in[..., 6:10]
        h = torch.as_tensor(float(dt), dtype=x_in.dtype, device=x_in.device)

        if method == "euler":
            xn = x_in + h * self.continuous(x_in, u_in)
        elif method == "rk2":
            k1 = self.continuous(x_in, u_in)
            x2 = self._project_relative(x_in + 0.5 * h * k1, qref)
            k2 = self.continuous(x2, u_in)
            xn = x_in + h * k2
        elif method == "rk4":
            k1 = self.continuous(x_in, u_in)
            x2 = self._project_relative(x_in + 0.5 * h * k1, qref)
            k2 = self.continuous(x2, u_in)
            x3 = self._project_relative(x_in + 0.5 * h * k2, qref)
            k3 = self.continuous(x3, u_in)
            x4 = self._project_relative(x_in + h * k3, qref)
            k4 = self.continuous(x4, u_in)
            xn = x_in + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        else:
            raise ValueError(f"method must be 'euler', 'rk2' or 'rk4', got {method}")

        out = self._project_relative(xn, qref)
        return out.squeeze(0) if is_single else out

    def step(
        self,
        state: torch.Tensor | np.ndarray,
        control: torch.Tensor | np.ndarray,
        dt: float = 0.01,
        payload_mass: float = 0.0,
        method: str = "rk2",
        residual: torch.Tensor | np.ndarray | None = None,
        **kwargs,
    ) -> torch.Tensor | np.ndarray:
        """Advance discrete dynamics over one step.

        Supports both PyTorch and NumPy inputs, single state and batched execution.
        """
        is_numpy = isinstance(state, np.ndarray)
        if is_numpy:
            st = self.tensor(state)
            ct = self.tensor(control)
            rt = None if residual is None else self.tensor(residual)
            out_t = self.step(st, ct, dt=dt, payload_mass=payload_mass, method=method, residual=rt)
            return out_t.detach().cpu().numpy()

        if "integrator" in kwargs:
            method = kwargs["integrator"]

        xn = self.step_nominal(state, control, dt, method=method)
        return add_residual_torch(xn, residual)

    def step_batch(
        self,
        states: torch.Tensor,
        controls: torch.Tensor,
        dt: float,
        payload_masses: torch.Tensor | None = None,
        method: str = "rk2",
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Explicit batched step interface."""
        return self.step(states, controls, dt=dt, method=method, residual=residual)

    def step_np(
        self,
        x: np.ndarray,
        u: np.ndarray,
        dt: float,
        method: str = "rk2",
        residual: np.ndarray | None = None,
    ) -> np.ndarray:
        """Legacy NumPy step method."""
        x = project_state_np(x)
        u = np.asarray(u, dtype=float)
        if u.shape != (6,):
            raise ValueError(f"Expected u shape (6,), got {u.shape}")
        with torch.no_grad():
            xt = self.tensor(x)
            ut = self.tensor(u)
            rt = None if residual is None else self.tensor(residual)
            y = self.step(xt, ut, dt=dt, method=method, residual=rt).detach().cpu().numpy()
        return project_state_np(y, quat_reference=x[6:10])

    def residual_target_np(
        self,
        x_k: np.ndarray,
        u_k: np.ndarray,
        x_k1: np.ndarray,
        dt: float,
        method: str = "rk2",
    ) -> np.ndarray:
        """Construct delta_{k+1}=x_{k+1}-f_nom(x_k,u_k) in R^17."""
        xnom = self.step_np(x_k, u_k, dt, method, residual=None)
        return additive_state_residual_np(x_k1, xnom)

    # ------------------------------------------------------------------
    # Checks / diagnostics
    # ------------------------------------------------------------------
    def self_check(self) -> Dict[str, float]:
        """Verify baseline physical properties and hover equilibrium."""
        x = torch.zeros(17, dtype=self.dtype, device=self.device)
        x[2] = 1.0
        x[6] = 1.0
        qarm = x[13:15]
        tau_g = self.arm_gravity_torque(qarm)
        u = torch.cat(
            [
                torch.tensor(
                    [self.p.total_mass * self.p.gravity],
                    dtype=self.dtype,
                    device=self.device,
                ),
                torch.zeros(3, dtype=self.dtype, device=self.device),
                tau_g,
            ]
        )
        xd = self.continuous(x, u)
        M, _, _ = self.arm_terms(qarm, torch.zeros_like(qarm))
        xn = self.step_nominal(x, u, 0.01, "rk4")
        return {
            "hover_z_acceleration_mps2": float(xd[5].detach().cpu()),
            "hover_omega_dot_norm": float(torch.linalg.norm(xd[10:13]).detach().cpu()),
            "arm_qdd_norm_at_gravity_comp": float(torch.linalg.norm(xd[15:17]).detach().cpu()),
            "arm_mass_min_eig": float(torch.min(torch.linalg.eigvalsh(M)).detach().cpu()),
            "quaternion_norm_error_after_step": float(
                abs(torch.linalg.norm(xn[6:10]).item() - 1.0)
            ),
        }


# Aliases for backwards and interface compatibility
NominalDynamics = DecoupledNominalDynamics
DecoupledNominalModel = DecoupledNominalDynamics
