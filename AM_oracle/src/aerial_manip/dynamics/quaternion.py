"""Vectorized Hamilton wxyz quaternion and SO(3) Lie group library.

Conventions:
- Scalar-first Hamilton convention: q = [w, x, y, z]^T in R^4.
- Active frame mapping: v_W = R(q_WB) * v_B.
- Kinematic evolution: dq/dt = 0.5 * q * [0, omega_B].
- Supports unbatched (4,), batched (B, 4), and arbitrary leading dimensions (..., 4).
"""

from __future__ import annotations

import numpy as np
import torch

_EPS_FLOAT64: float = 1e-12


# ---------------------------------------------------------------------------
# PyTorch Vectorized Implementations
# ---------------------------------------------------------------------------


def skew_torch(v: torch.Tensor) -> torch.Tensor:
    """Vectorized 3x3 skew-symmetric matrix from 3-vector.

    Supports unbatched (3,) -> (3, 3) and batched (..., 3) -> (..., 3, 3).
    """
    x, y, z = v.unbind(dim=-1)
    zero = torch.zeros_like(x)
    row0 = torch.stack([zero, -z, y], dim=-1)
    row1 = torch.stack([z, zero, -x], dim=-1)
    row2 = torch.stack([-y, x, zero], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def quat_normalize_torch(q: torch.Tensor, eps: float = _EPS_FLOAT64) -> torch.Tensor:
    """Normalize quaternion onto S^3 along trailing dimension. Supports (..., 4)."""
    norm = torch.linalg.norm(q, dim=-1, keepdim=True)
    eps_val = torch.finfo(q.dtype).eps if eps is None else eps
    return q / torch.clamp(norm, min=eps_val)


def quat_conj_torch(q: torch.Tensor) -> torch.Tensor:
    """Quaternion conjugate q* = [w, -x, -y, -z]^T. Supports (..., 4)."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_mul_torch(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Vectorized Hamilton product q1 * q2. Supports (..., 4)."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def quat_derivative_torch(q: torch.Tensor, omega_body: torch.Tensor) -> torch.Tensor:
    """Quaternion time derivative dq/dt = 0.5 * q * [0, omega_B]. Supports (..., 4), (..., 3)."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    zeros = torch.zeros((*omega_body.shape[:-1], 1), dtype=q.dtype, device=q.device)
    omega_q = torch.cat([zeros, omega_body], dim=-1)
    return 0.5 * quat_mul_torch(qn, omega_q)


def quat_align_torch(q: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Normalize q and choose sign minimizing chordal distance to reference. Supports (..., 4)."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    rn = reference / torch.clamp(torch.linalg.norm(reference, dim=-1, keepdim=True), min=eps_val)
    dot = torch.sum(qn * rn, dim=-1, keepdim=True)
    sign = torch.where(dot < 0.0, -torch.ones_like(dot), torch.ones_like(dot))
    return sign * qn


def quat_to_rotmat_torch(q: torch.Tensor) -> torch.Tensor:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix R. Supports (..., 4) -> (..., 3, 3)."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    w, x, y, z = qn.unbind(dim=-1)

    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)

    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)

    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)

    return torch.stack([row0, row1, row2], dim=-2)


def rotvec_to_quat_torch(phi: torch.Tensor) -> torch.Tensor:
    """Quaternion exponential map Exp: so(3) -> S^3. Supports (..., 3) -> (..., 4)."""
    theta2 = torch.sum(phi * phi, dim=-1, keepdim=True)
    is_small = theta2 < 1e-10

    w_small = 1.0 - theta2 / 8.0 + (theta2 * theta2) / 384.0 - (theta2**3) / 46080.0
    scale_small = 0.5 - theta2 / 48.0 + (theta2 * theta2) / 3840.0 - (theta2**3) / 645120.0

    theta_safe = torch.sqrt(torch.clamp(theta2, min=1e-16))
    w_exact = torch.cos(0.5 * theta_safe)
    scale_exact = torch.sin(0.5 * theta_safe) / theta_safe

    w = torch.where(is_small, w_small, w_exact)
    scale = torch.where(is_small, scale_small, scale_exact)

    q = torch.cat([w, scale * phi], dim=-1)
    eps_val = torch.finfo(phi.dtype).eps
    norm = torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    return q / norm


def quat_to_rotvec_torch(q: torch.Tensor) -> torch.Tensor:
    """Quaternion logarithm map Log: S^3 -> so(3). Supports (..., 4) -> (..., 3)."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    w_sign = qn[..., :1].detach()
    sign = torch.where(w_sign < 0.0, -torch.ones_like(w_sign), torch.ones_like(w_sign))
    qn = sign * qn
    w = torch.clamp(qn[..., :1], min=-1.0, max=1.0)
    v = qn[..., 1:]

    nv2 = torch.sum(v * v, dim=-1, keepdim=True)
    eps_tensor = torch.as_tensor(1e-12, dtype=q.dtype, device=q.device)
    nv_safe = torch.sqrt(nv2 + eps_tensor)
    theta = 2.0 * torch.atan2(nv_safe, w)

    scale_exact = theta / nv_safe
    scale_small = 2.0 + nv2 / 3.0
    scale = torch.where(nv2 < 1e-10, scale_small, scale_exact)
    return scale * v


def rotmat_to_quat_torch(R: torch.Tensor) -> torch.Tensor:
    """Convert a rotation matrix to quaternion [w, x, y, z]. Supports (..., 3, 3) -> (..., 4)."""
    shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3)
    quats = []
    for i in range(R_flat.shape[0]):
        r_np = R_flat[i].detach().cpu().numpy()
        q_np = rotmat_to_quat_np(r_np)
        quats.append(torch.as_tensor(q_np, dtype=R.dtype, device=R.device))
    if len(shape) == 0:
        return quats[0]
    return torch.stack(quats).reshape(*shape, 4)


def so3_exp_torch(phi: torch.Tensor) -> torch.Tensor:
    """Rotation matrix Exp(phi^) via the quaternion exponential map."""
    return quat_to_rotmat_torch(rotvec_to_quat_torch(phi))


def so3_right_jacobian_torch(phi: torch.Tensor) -> torch.Tensor:
    """Right Jacobian of SO(3). Supports (..., 3) -> (..., 3, 3)."""
    theta2 = torch.sum(phi * phi, dim=-1, keepdim=True)
    A = skew_torch(phi)
    eye_3 = torch.eye(3, dtype=phi.dtype, device=phi.device).expand(*phi.shape[:-1], 3, 3)
    theta2_exp = theta2.unsqueeze(-1)
    is_small = (theta2 < 1e-10).unsqueeze(-1)

    a_small = 0.5 - theta2_exp / 24.0 + (theta2_exp**2) / 720.0 - (theta2_exp**3) / 40320.0
    b_small = 1.0 / 6.0 - theta2_exp / 120.0 + (theta2_exp**2) / 5040.0 - (theta2_exp**3) / 362880.0

    theta_safe = torch.sqrt(torch.clamp(theta2_exp, min=1e-16))
    a_exact = (1.0 - torch.cos(theta_safe)) / (theta_safe**2)
    b_exact = (theta_safe - torch.sin(theta_safe)) / (theta_safe**3)

    a = torch.where(is_small, a_small, a_exact)
    b = torch.where(is_small, b_small, b_exact)

    return eye_3 - a * A + b * torch.matmul(A, A)


def quat_increment_torch(q: torch.Tensor, delta_theta_body: torch.Tensor) -> torch.Tensor:
    """Right Lie group increment q ⊗ Exp(delta_theta_B). Supports (..., 4), (..., 3)."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    out = quat_mul_torch(qn, rotvec_to_quat_torch(delta_theta_body))
    return out / torch.clamp(torch.linalg.norm(out, dim=-1, keepdim=True), min=eps_val)


def project_state_torch(x: torch.Tensor, quat_reference: torch.Tensor | None = None) -> torch.Tensor:
    """Project state(s) onto R^13 x S^3 with optional hemisphere alignment.

    Supports unbatched (17,) and batched (*batch_shape, 17) tensors.
    """
    if x.shape[-1] != 17:
        raise ValueError(f"project_state_torch expects trailing dimension 17, got {x.shape[-1]}")
    eps = torch.finfo(x.dtype).eps
    q = x[..., 6:10]
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps)
    if quat_reference is not None:
        qn = quat_align_torch(qn, quat_reference)
    return torch.cat([x[..., :6], qn, x[..., 10:]], dim=-1)


def add_residual_torch(x_nom: torch.Tensor, residual: torch.Tensor | None) -> torch.Tensor:
    """Apply an optional 17-D discrete residual, then project quaternion."""
    xn = project_state_torch(x_nom)
    if residual is None:
        return xn
    if residual.shape[-1] != 17:
        raise ValueError(f"residual must have trailing dimension 17, got {residual.shape[-1]}")
    qref = xn[..., 6:10]
    return project_state_torch(xn + residual, quat_reference=qref)


def state_boxplus_torch(x_ref: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    """Lift a 16-D tangent error onto the 17-D quaternion state."""
    xr = project_state_torch(x_ref)
    q = quat_increment_torch(xr[..., 6:10], e[..., 6:9])
    return torch.cat(
        [
            xr[..., 0:3] + e[..., 0:3],
            xr[..., 3:6] + e[..., 3:6],
            q,
            xr[..., 10:13] + e[..., 9:12],
            xr[..., 13:15] + e[..., 12:14],
            xr[..., 15:17] + e[..., 14:16],
        ],
        dim=-1,
    )


def state_boxminus_torch(x: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
    """Return the 16-D local error x ⊖ x_ref."""
    xa = project_state_torch(x)
    xr = project_state_torch(x_ref)
    qa = quat_align_torch(xa[..., 6:10], xr[..., 6:10])
    qerr = quat_mul_torch(quat_conj_torch(xr[..., 6:10]), qa)
    dtheta = quat_to_rotvec_torch(qerr)
    return torch.cat(
        [
            xa[..., 0:3] - xr[..., 0:3],
            xa[..., 3:6] - xr[..., 3:6],
            dtheta,
            xa[..., 10:13] - xr[..., 10:13],
            xa[..., 13:15] - xr[..., 13:15],
            xa[..., 15:17] - xr[..., 15:17],
        ],
        dim=-1,
    )


# ---------------------------------------------------------------------------
# NumPy Interoperability Functions (Preserving Exact Legacy Interfaces)
# ---------------------------------------------------------------------------


def skew_np(v: np.ndarray) -> np.ndarray:
    """3x3 skew-symmetric matrix from 3-vector."""
    x, y, z = np.asarray(v, dtype=float)
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)


def quat_normalize_np(q: np.ndarray) -> np.ndarray:
    """Normalize quaternion onto S^3."""
    q = np.asarray(q, dtype=float)
    n = np.linalg.norm(q)
    if n < _EPS_FLOAT64:
        raise ValueError("Cannot normalize a near-zero quaternion")
    return q / n


def quat_canonicalize_np(q: np.ndarray) -> np.ndarray:
    """Normalize and choose the hemisphere w >= 0 for deterministic logging."""
    qn = quat_normalize_np(q)
    return -qn if qn[0] < 0.0 else qn


def quat_conj_np(q: np.ndarray) -> np.ndarray:
    """Quaternion conjugate q* = [w, -x, -y, -z]^T."""
    q = np.asarray(q, dtype=float)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product q1 * q2."""
    w1, x1, y1, z1 = np.asarray(q1, dtype=float)
    w2, x2, y2, z2 = np.asarray(q2, dtype=float)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=float,
    )


def quat_to_rotmat_np(q: np.ndarray) -> np.ndarray:
    """Convert quaternion [w, x, y, z] to 3x3 rotation matrix R."""
    w, x, y, z = quat_normalize_np(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rotvec_to_quat_np(phi: np.ndarray) -> np.ndarray:
    """Quaternion exponential for a rotation vector."""
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    if theta < 1e-8:
        scale = 0.5 - theta * theta / 48.0
        return quat_normalize_np(np.concatenate([[1.0 - theta * theta / 8.0], scale * phi]))
    half = 0.5 * theta
    return np.concatenate([[np.cos(half)], np.sin(half) * phi / theta])


def quat_to_rotvec_np(q: np.ndarray) -> np.ndarray:
    """Quaternion logarithm, returning a rotation vector."""
    q = quat_canonicalize_np(q)
    w = float(np.clip(q[0], -1.0, 1.0))
    v = q[1:]
    nv = float(np.linalg.norm(v))
    if nv < 1e-10:
        return 2.0 * v
    theta = 2.0 * np.arctan2(nv, w)
    return theta * v / nv


def attitude_error_rotvec_np(q_current: np.ndarray, q_desired: np.ndarray) -> np.ndarray:
    """Body-frame rotation vector taking current attitude to desired attitude."""
    q_err = quat_mul_np(quat_conj_np(quat_normalize_np(q_current)), quat_normalize_np(q_desired))
    return quat_to_rotvec_np(q_err)


def quat_derivative_np(q: np.ndarray, omega_body: np.ndarray) -> np.ndarray:
    """Quaternion derivative dq/dt in NumPy."""
    q = quat_normalize_np(q)
    omega_q = np.concatenate([[0.0], np.asarray(omega_body, dtype=float)])
    return 0.5 * quat_mul_np(q, omega_q)


def quat_increment_np(q: np.ndarray, delta_theta_body: np.ndarray) -> np.ndarray:
    """Apply a right/body-frame SO(3) increment and normalize."""
    return quat_normalize_np(quat_mul_np(q, rotvec_to_quat_np(delta_theta_body)))


def so3_right_jacobian_np(phi: np.ndarray) -> np.ndarray:
    """Right Jacobian of SO(3) in NumPy."""
    phi = np.asarray(phi, dtype=float)
    theta = float(np.linalg.norm(phi))
    A = skew_np(phi)
    eye_3 = np.eye(3)
    if theta < 1e-7:
        return eye_3 - 0.5 * A + (1.0 / 6.0) * (A @ A)
    a = (1.0 - np.cos(theta)) / (theta * theta)
    b = (theta - np.sin(theta)) / (theta**3)
    return eye_3 - a * A + b * (A @ A)


def rotmat_to_quat_np(R: np.ndarray) -> np.ndarray:
    """Convert a proper rotation matrix to body-to-world quaternion [w, x, y, z]."""
    R = np.asarray(R, dtype=float)
    if R.shape != (3, 3):
        raise ValueError(f"Expected R shape (3,3), got {R.shape}")
    tr = float(np.trace(R))
    if tr > 0.0:
        s = np.sqrt(tr + 1.0) * 2.0
        q = np.array([
            0.25 * s,
            (R[2, 1] - R[1, 2]) / s,
            (R[0, 2] - R[2, 0]) / s,
            (R[1, 0] - R[0, 1]) / s,
        ])
    else:
        i = int(np.argmax(np.diag(R)))
        if i == 0:
            s = np.sqrt(max(1.0 + R[0, 0] - R[1, 1] - R[2, 2], 0.0)) * 2.0
            q = np.array([
                (R[2, 1] - R[1, 2]) / max(s, _EPS_FLOAT64),
                0.25 * s,
                (R[0, 1] + R[1, 0]) / max(s, _EPS_FLOAT64),
                (R[0, 2] + R[2, 0]) / max(s, _EPS_FLOAT64),
            ])
        elif i == 1:
            s = np.sqrt(max(1.0 + R[1, 1] - R[0, 0] - R[2, 2], 0.0)) * 2.0
            q = np.array([
                (R[0, 2] - R[2, 0]) / max(s, _EPS_FLOAT64),
                (R[0, 1] + R[1, 0]) / max(s, _EPS_FLOAT64),
                0.25 * s,
                (R[1, 2] + R[2, 1]) / max(s, _EPS_FLOAT64),
            ])
        else:
            s = np.sqrt(max(1.0 + R[2, 2] - R[0, 0] - R[1, 1], 0.0)) * 2.0
            q = np.array([
                (R[1, 0] - R[0, 1]) / max(s, _EPS_FLOAT64),
                (R[0, 2] + R[2, 0]) / max(s, _EPS_FLOAT64),
                (R[1, 2] + R[2, 1]) / max(s, _EPS_FLOAT64),
                0.25 * s,
            ])
    return quat_canonicalize_np(q)


def yaw_from_quat_np(q: np.ndarray) -> float:
    """World Z yaw angle (radians) for logging/metrics."""
    R = quat_to_rotmat_np(q)
    return float(np.arctan2(R[1, 0], R[0, 0]))


def tilt_angle_np(q: np.ndarray) -> float:
    """Coordinate-free angle between body +z and world +z, radians."""
    R = quat_to_rotmat_np(q)
    return float(np.arccos(np.clip(R[2, 2], -1.0, 1.0)))


def quat_align_np(q: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Normalize q and choose the sign closest to reference in NumPy."""
    qn = quat_normalize_np(q)
    rn = quat_normalize_np(reference)
    return -qn if float(np.dot(qn, rn)) < 0.0 else qn


def project_state_np(x: np.ndarray, quat_reference: np.ndarray | None = None) -> np.ndarray:
    """Project a 17-D public state back to R^13 x S^3 in NumPy."""
    x = np.asarray(x, dtype=float).copy()
    if x.shape != (17,):
        raise ValueError(f"project_state_np expects shape (17,), got {x.shape}")
    q = quat_normalize_np(x[6:10])
    if quat_reference is not None:
        q = quat_align_np(q, quat_reference)
    x[6:10] = q
    return x


def additive_state_residual_np(x_true: np.ndarray, x_nom: np.ndarray) -> np.ndarray:
    """Exact 17-D additive manuscript residual with quaternion sign alignment."""
    xt = project_state_np(x_true)
    xn = project_state_np(x_nom)
    xt[6:10] = quat_align_np(xt[6:10], xn[6:10])
    return xt - xn


def add_residual_np(x_nom: np.ndarray, residual: np.ndarray | None) -> np.ndarray:
    """Apply an optional 17-D discrete residual, then project quaternion."""
    xn = project_state_np(x_nom)
    if residual is None:
        return xn
    r = np.asarray(residual, dtype=float)
    if r.shape != (17,):
        raise ValueError(f"residual must have shape (17,), got {r.shape}")
    return project_state_np(xn + r, quat_reference=xn[6:10])


def state_boxplus_np(x_ref: np.ndarray, e: np.ndarray) -> np.ndarray:
    """Lift a 16-D tangent error onto the 17-D quaternion state in NumPy."""
    xr = project_state_np(x_ref)
    e = np.asarray(e, dtype=float)
    if e.shape != (16,):
        raise ValueError(f"state_boxplus_np expects e shape (16,), got {e.shape}")
    x = xr.copy()
    x[0:3] += e[0:3]
    x[3:6] += e[3:6]
    x[6:10] = quat_increment_np(xr[6:10], e[6:9])
    x[10:13] += e[9:12]
    x[13:15] += e[12:14]
    x[15:17] += e[14:16]
    return project_state_np(x, quat_reference=xr[6:10])


def state_boxminus_np(x: np.ndarray, x_ref: np.ndarray) -> np.ndarray:
    """Return the 16-D local error x ⊖ x_ref in NumPy."""
    xa = project_state_np(x)
    xr = project_state_np(x_ref)
    qa = quat_align_np(xa[6:10], xr[6:10])
    qerr = quat_mul_np(quat_conj_np(xr[6:10]), qa)
    dtheta = quat_to_rotvec_np(qerr)
    return np.concatenate([
        xa[0:3] - xr[0:3],
        xa[3:6] - xr[3:6],
        dtheta,
        xa[10:13] - xr[10:13],
        xa[13:15] - xr[13:15],
        xa[15:17] - xr[15:17],
    ])


# Convenient mathematical aliases
quat_to_rot_matrix_torch = quat_to_rotmat_torch
quat_to_rot_matrix_numpy = quat_to_rotmat_np
quat_conjugate_torch = quat_conj_torch
quat_multiply_torch = quat_mul_torch
quat_log_torch = quat_to_rotvec_torch
quat_exp_torch = rotvec_to_quat_torch
