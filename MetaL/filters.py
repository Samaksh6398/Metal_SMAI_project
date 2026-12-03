"""Measurement filters (block B7): EKF2-style 30 Hz low-pass, steady-state kinematic Kalman filter, consistent F_tot.

F_tot = F_LPF o G_KF is applied to the label and to every regressor column, so a constant-parameter linear model
stays exact after filtering. Batch (numpy, for dataset building) and streaming (torch, for deployment) versions
produce identical numbers. Ported from experiments/meta_v04/gen_data_v04.py, meta_v05/gen_data_v05.py and
meta_v05/closed_loop_v05.py.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.linalg import solve_discrete_are
from scipy.signal import butter, lfilter

from .config import RobotConfig

D64 = torch.float64


def kf_gain(sig_meas, sig_j, dt):
    """Steady-state Kalman gain of the constant-acceleration model s = [v, a], measuring v."""
    A = np.array([[1.0, dt], [0.0, 1.0]]); C = np.array([[1.0, 0.0]])
    Q = np.diag([1e-8, sig_j ** 2]); Rm = np.array([[sig_meas ** 2]])
    Pm = solve_discrete_are(A.T, C.T, Q, Rm)
    return A, C, Pm @ C.T @ np.linalg.inv(C @ Pm @ C.T + Rm)


def kalman_acc(vmeas, A, C, K):
    """Run the steady-state KF along axis 1 of vmeas (E, N, ch); return the acceleration estimates."""
    E, N, ch = vmeas.shape
    s = np.zeros((E, ch, 2)); s[..., 0] = vmeas[:, 0]
    out = np.zeros_like(vmeas)
    for k in range(N):
        s = s @ A.T
        innov = vmeas[:, k] - s[..., 0]
        s = s + innov[..., None] * K[:, 0][None, None]
        out[:, k] = s[..., 1]
    return out


def fir(x, g):
    """Causal FIR along axis 1, initial conditions replaced by the edge value."""
    pad = np.repeat(x[:, :1], len(g) - 1, axis=1)
    xp = np.concatenate([pad, x], 1)
    return lfilter(g, [1.0], xp, axis=1)[:, len(g) - 1:]


def design(cfg: RobotConfig):
    """Returns gL (accel low-pass), gJ (Kalman acceleration response), gtot = gL * gJ, and the joint KF (A, C, K).
    One Kalman design for joints and gyro, so they share G_KF."""
    sn, dt, ntap = cfg.sensor, cfg.dt, cfg.fir_taps
    b, a = butter(2, sn["accel_lpf_hz"], fs=1.0 / dt)
    imp = np.zeros(ntap); imp[0] = 1.0
    gL = lfilter(b, a, imp); gL /= gL.sum()
    A, C, K = kf_gain(sn["servo_vel_rad_s"], sn["kf_jerk"], dt)
    v = np.full((1, ntap, 1), dt); v[0, 0, 0] = 0.0
    gJ = kalman_acc(v, A, C, K)[0, :, 0]; gJ /= gJ.sum()
    gtot = np.convolve(gL, gJ)[:ntap]; gtot /= gtot.sum()
    return gL, gJ, gtot, (A, C, K)


class Fir:
    """Streaming causal FIR (newest sample first), replicate-padded at start."""

    def __init__(self, g):
        self.g = torch.as_tensor(np.asarray(g), dtype=D64); self.buf = None

    def __call__(self, x):
        x = x.to(D64)
        if self.buf is None:
            self.buf = x.unsqueeze(0).repeat(len(self.g), *[1] * x.dim()).clone()
        self.buf = torch.cat([x.unsqueeze(0), self.buf[:-1]], 0)
        return torch.tensordot(self.g, self.buf, dims=([0], [0]))


class KF:
    """Streaming steady-state constant-acceleration Kalman filter on a velocity measurement."""

    def __init__(self, A, C, K):
        self.A = torch.as_tensor(A, dtype=D64); self.K = torch.as_tensor(K[:, 0], dtype=D64); self.s = None

    def __call__(self, v):
        v = v.to(D64)
        if self.s is None:
            self.s = torch.stack([v, torch.zeros_like(v)], -1)
        self.s = self.s @ self.A.T
        self.s = self.s + (v - self.s[..., 0]).unsqueeze(-1) * self.K
        return self.s[..., 1].clone()


def fir_t(x, g):
    """Causal FIR along dim 1 of a torch tensor x (B, T, ...) with kernel g, replicate-padded (training)."""
    import torch.nn.functional as Fn
    B, T = x.shape[:2]
    xf = x.reshape(B, T, -1).transpose(1, 2)
    y = Fn.conv1d(Fn.pad(xf, (len(g) - 1, 0), mode="replicate").reshape(-1, 1, T + len(g) - 1), g.flip(0).view(1, 1, -1))
    return y.view(B, -1, T).transpose(1, 2).reshape(x.shape)
