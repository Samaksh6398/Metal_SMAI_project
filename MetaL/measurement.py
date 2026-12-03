"""Sensors (simulation only) and the deployed measurement layer (block B7).

SensorModel adds the noise of the real sensors to a simulator's true state. It exists only in simulation; on hardware
the measured signals arrive already noisy. MeasurementLayer is what runs on the robot: Kalman filters, low-pass,
the consistent filter F_tot and the lagged omega_dot instrument. Together they reproduce
experiments/meta_v05/closed_loop_v05.Pipeline exactly (same random draws in the same order).

Timing convention: the label of step k needs v_{k+1} and the wrench applied over (t_k, t_k+1], so index k is
"finished" at step k+1 (one-step delay on top of the filter delay).
"""
from __future__ import annotations

import numpy as np
import torch

from .config import RobotConfig
from .filters import Fir, KF, design, kf_gain

D64 = torch.float64


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """[w, x, y, z] -> R (body to world). Same formula as aerial_manip.dynamics.quaternion.quat_to_rotmat_torch."""
    eps_val = torch.finfo(q.dtype).eps
    qn = q / torch.clamp(torch.linalg.norm(q, dim=-1, keepdim=True), min=eps_val)
    w, x, y, z = qn.unbind(dim=-1)
    row0 = torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)], dim=-1)
    row1 = torch.stack([2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)], dim=-1)
    row2 = torch.stack([2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


class SensorModel:
    """Noise of mocap (p, v), gyro (w), servo (a, adot) and the EKF2 acceleration. Attitude is passed through."""

    def __init__(self, cfg: RobotConfig, B: int, rng: np.random.Generator):
        self.sn, self.B, self.rng, self.dt = cfg.sensor, B, rng, cfg.dt

    def _n(self, n, sig):
        return torch.as_tensor(self.rng.normal(0, sig, (self.B, n)), dtype=D64)

    def measure(self, x: torch.Tensor) -> torch.Tensor:
        sn = self.sn
        xm = x.clone()
        xm[:, 0:3] += self._n(3, sn["mocap_pos_m"]); xm[:, 3:6] += self._n(3, sn["mocap_vel_m_s"])
        xm[:, 10:13] += self._n(3, sn["gyro_rad_s"]); xm[:, 13:15] += self._n(2, sn["servo_pos_rad"])
        xm[:, 15:17] += self._n(2, sn["servo_vel_rad_s"])
        return xm

    def accel(self, v_prev: torch.Tensor, v_now: torch.Tensor) -> torch.Tensor:
        """Raw base acceleration over (t_{k-1}, t_k]: finite difference of the true velocity plus EKF2 noise."""
        return (v_now - v_prev) / self.dt + self._n(3, self.sn["accel_m_s2"])


class MeasurementLayer:
    """Deployed filters. measure() at every step; finish() closes index k-1 once step k has started."""

    def __init__(self, cfg: RobotConfig, B: int, Mbar):
        gL, gJ, gtot, (A, C, K) = design(cfg)
        Ag, Cg, Kg = kf_gain(cfg.sensor["gyro_rad_s"], cfg.sensor["kf_jerk"], cfg.dt)
        self.B, self.Mbar, self.gtot = B, torch.as_tensor(Mbar, dtype=D64), gtot
        self.f_accL, self.f_accJ, self.f_qL, self.f_wL = Fir(gL), Fir(gJ), Fir(gL), Fir(gL)
        self.f_tau, self.f_accd = Fir(gtot), Fir(gtot)
        self.kfj, self.kfg = KF(A, C, K), KF(Ag, Cg, Kg)
        self.wd_hist = []
        self.L = int(cfg.sensor["wdot_lag_steps"])

    def measure(self, xm: torch.Tensor):
        """Joint accelerations (Kalman on servo rates, then low-pass), omega_dot (Kalman on the gyro, then low-pass)
        and the omega_dot instrument lagged by L steps."""
        a_dd = self.f_qL(self.kfj(xm[:, 15:17]))
        w_d = self.f_wL(self.kfg(xm[:, 10:13]))
        self.wd_hist.append(w_d)
        self.wd_hist = self.wd_hist[-(self.L + 1):]
        w_lag = self.wd_hist[max(0, len(self.wd_hist) - 1 - self.L)]
        return a_dd, w_d, w_lag

    def finish(self, acc_raw, a_dd_prev, tau5_prev, accd_prev):
        """Measured chi_ddot, label H_m = F_tot(tau) - Mbar chi_ddot_m and filtered instrument acceleration for k-1."""
        p_dd = self.f_accJ(self.f_accL(acc_raw))
        acc_m = torch.cat([p_dd, a_dd_prev], -1)
        H_m = self.f_tau(tau5_prev) - acc_m @ self.Mbar.T
        return acc_m, H_m, self.f_accd(accd_prev)
