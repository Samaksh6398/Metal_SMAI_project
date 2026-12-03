"""Vectorized numerical integrators with Riemannian manifold S^3 retraction.

Provides:
- rk4_step: Vectorized 4th-order Runge-Kutta step with S^3 retraction at all substeps.
- rk2_step: Vectorized midpoint (RK2) step with S^3 retraction.
- euler_step: Vectorized forward Euler step with S^3 retraction.
- integrate_rollout: Long-horizon dynamic rollout propagation.
"""

from __future__ import annotations

from typing import Callable
import torch

from aerial_manip.dynamics.quaternion import quat_align_torch, quat_normalize_torch


def _retract_state(
    s: torch.Tensor,
    quat_slice: slice,
    qref: torch.Tensor | None = None,
    align_reference: bool = True,
) -> torch.Tensor:
    """Retract quaternion slice of state onto S^3 and optionally antipodally align."""
    q = s[..., quat_slice]
    qn = quat_normalize_torch(q)
    if align_reference and qref is not None:
        qn = quat_align_torch(qn, qref)
    return torch.cat([s[..., :quat_slice.start], qn, s[..., quat_slice.stop:]], dim=-1)


def rk4_step(
    ode_fn: Callable[..., torch.Tensor],
    state: torch.Tensor,
    control: torch.Tensor,
    dt: float,
    quat_slice: slice = slice(6, 10),
    align_reference: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Vectorized 4th-order Runge-Kutta integration step with S^3 retraction at every substep.

    Guarantees every intermediate stage evaluation of ode_fn operates on a valid
    unit quaternion on the 3-sphere S^3, and the output state satisfies |norm(q) - 1.0| <= eps.

    Args:
        ode_fn: Dynamics ODE function f(x, u, **kwargs) -> dx/dt.
        state: State tensor of shape (..., 17) in torch.float64.
        control: Control tensor of shape (..., 6) in torch.float64.
        dt: Time step in seconds (must be > 0).
        quat_slice: Slice indices of quaternion in state (default: 6:10).
        align_reference: Whether to antipodally align quaternion to initial step quaternion.
        **kwargs: Additional parameters passed to ode_fn (e.g., payload_mass).

    Returns:
        Next state tensor of shape (..., 17) strictly on S^3 manifold.
    """
    if dt <= 0.0:
        raise ValueError(f"Step size dt must be > 0, got {dt}")

    qref = state[..., quat_slice] if align_reference else None
    h = dt

    # Initial state retraction
    s0 = _retract_state(state, quat_slice, qref, align_reference)

    # Stage 1
    k1 = ode_fn(s0, control, **kwargs)

    # Stage 2: midpoint evaluation with retraction
    s2 = _retract_state(s0 + 0.5 * h * k1, quat_slice, qref, align_reference)
    k2 = ode_fn(s2, control, **kwargs)

    # Stage 3: midpoint evaluation with retraction
    s3 = _retract_state(s0 + 0.5 * h * k2, quat_slice, qref, align_reference)
    k3 = ode_fn(s3, control, **kwargs)

    # Stage 4: full step evaluation with retraction
    s4 = _retract_state(s0 + h * k3, quat_slice, qref, align_reference)
    k4 = ode_fn(s4, control, **kwargs)

    # Final accumulation and retraction onto S^3
    s_accum = s0 + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return _retract_state(s_accum, quat_slice, qref, align_reference)


def rk2_step(
    ode_fn: Callable[..., torch.Tensor],
    state: torch.Tensor,
    control: torch.Tensor,
    dt: float,
    quat_slice: slice = slice(6, 10),
    align_reference: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Vectorized midpoint (RK2) step with S^3 retraction."""
    if dt <= 0.0:
        raise ValueError(f"Step size dt must be > 0, got {dt}")

    qref = state[..., quat_slice] if align_reference else None
    h = dt
    s0 = _retract_state(state, quat_slice, qref, align_reference)
    k1 = ode_fn(s0, control, **kwargs)
    s2 = _retract_state(s0 + 0.5 * h * k1, quat_slice, qref, align_reference)
    k2 = ode_fn(s2, control, **kwargs)
    return _retract_state(s0 + h * k2, quat_slice, qref, align_reference)


def euler_step(
    ode_fn: Callable[..., torch.Tensor],
    state: torch.Tensor,
    control: torch.Tensor,
    dt: float,
    quat_slice: slice = slice(6, 10),
    align_reference: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Vectorized forward Euler step with S^3 retraction."""
    if dt <= 0.0:
        raise ValueError(f"Step size dt must be > 0, got {dt}")

    qref = state[..., quat_slice] if align_reference else None
    h = dt
    s0 = _retract_state(state, quat_slice, qref, align_reference)
    k1 = ode_fn(s0, control, **kwargs)
    return _retract_state(s0 + h * k1, quat_slice, qref, align_reference)


def integrate_rollout(
    ode_fn: Callable[..., torch.Tensor],
    initial_state: torch.Tensor,
    controls: torch.Tensor,
    dt: float,
    method: str = "rk4",
    quat_slice: slice = slice(6, 10),
    align_reference: bool = True,
    **kwargs,
) -> torch.Tensor:
    """Long-horizon dynamic rollout integration over T = N * dt.

    Args:
        ode_fn: ODE function f(x, u, **kwargs) -> dx/dt.
        initial_state: Initial state tensor of shape (..., 17).
        controls: Control sequence of shape (..., N, 6) or (N, 6).
        dt: Integration time step.
        method: Integration method ('rk4', 'rk2', 'euler').
        quat_slice: Slice indices of quaternion in state.
        align_reference: Whether to antipodally align quaternion to initial step quaternion.
        **kwargs: Extra parameters passed to ode_fn.

    Returns:
        State trajectory tensor of shape (..., N + 1, 17).
    """
    steppers = {"rk4": rk4_step, "rk2": rk2_step, "euler": euler_step}
    if method not in steppers:
        raise ValueError(f"Unknown integration method: {method}. Must be 'rk4', 'rk2', or 'euler'")
    stepper = steppers[method]

    N = controls.shape[-2]
    states = [initial_state]
    curr_state = initial_state

    for t in range(N):
        u_t = controls[..., t, :]
        curr_state = stepper(
            ode_fn,
            curr_state,
            u_t,
            dt,
            quat_slice=quat_slice,
            align_reference=align_reference,
            **kwargs,
        )
        states.append(curr_state)

    return torch.stack(states, dim=-2)
