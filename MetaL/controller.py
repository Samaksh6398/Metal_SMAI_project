"""Closed-loop controller (block B12): Slotine-Li adaptive sliding mode on the translational rows, model feed-forward
on all five rows, servo PD on the arm (run by the actuator at the physics rate), geometric SO(3) attitude loop.

  e = chi - chi_d,  s = e_dot + Lam e,  chi_ddot_r = chi_ddot_d - Lam e_dot,  chi_dot_r = chi_dot_d - Lam e
  tau = ff - Mbar rho,   rho = K_D s + sigma s / (|s| + phi)  (translation),  rho = 0 (arm: servo PD instead)
  ff  = Mbar chi_ddot_r + H_hat(chi_dot_r, chi_ddot_r),  evaluated with omega_dot = 0 (harness fix H4)
  tau[0:3] (world force) -> collective thrust along b3 + desired attitude -> body torque (attitude loop)

Ported from experiments/meta_v05/closed_loop_v05.ASMCController with the v0.6 harness (H4, kiR, clamp) folded in.
The attitude loop's inverse dynamics is pluggable: the oracle adapter supplies the oracle's nominal coupled model
(parity with the frozen runs); BaseInertiaID is a simulator-agnostic default.
"""
from __future__ import annotations

from typing import Callable

import torch

from .config import RobotConfig
from .measurement import quat_to_rotmat

D64 = torch.float64

# x_att (B,17) true or estimated state, alpha (B,3) commanded body angular acceleration -> body torque (B,3)
AttitudeID = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class BaseInertiaID:
    """M_b = J alpha + w x J w with the URDF base inertia. The attitude integrator absorbs the arm reaction."""

    def __init__(self, cfg: RobotConfig):
        self.J = torch.diag(torch.tensor(cfg.base_inertia, dtype=D64))

    def __call__(self, x_att, alpha):
        w = x_att[:, 10:13]
        Jw = w @ self.J.T
        return alpha @ self.J.T + torch.cross(w, Jw, dim=-1)


class ASMC:
    def __init__(self, cfg: RobotConfig, B: int, Mbar, attitude_id: AttitudeID):
        self.cfg, self.B, self.dt = cfg, B, cfg.dt
        self.Mbar = torch.as_tensor(Mbar, dtype=D64)
        self.LAM = torch.tensor(cfg.lam, dtype=D64); self.KD = torch.tensor(cfg.kd, dtype=D64)
        self.kR = torch.tensor(cfg.att_kR, dtype=D64); self.kw = torch.tensor(cfg.att_kw, dtype=D64)
        self.kiR = torch.tensor(cfg.att_kiR, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)
        self.att_id = attitude_id
        self.ieR = torch.zeros(B, 3, dtype=D64)
        self.sig = torch.zeros(B, 2, dtype=D64)
        self.alpha_cmd = torch.zeros(B, 3, dtype=D64)

    def reference(self, xm, ref):
        """Tracking errors from the measured state. ref = (p_d, v_d, a_d, q_d, dq_d, ddq_d)."""
        p, v, a, q_d, dq_d, ddq_d = ref
        LAM = self.LAM
        chi = torch.cat([xm[:, 0:3], xm[:, 13:15]], -1); chid = torch.cat([xm[:, 3:6], xm[:, 15:17]], -1)
        e = chi - torch.cat([p, q_d], -1); ed = chid - torch.cat([v, dq_d], -1)
        s = ed + LAM * e
        acc_r = torch.cat([a - LAM[:3] * ed[:, :3], ddq_d], -1)
        return s, acc_r, e

    def command(self, x_att, s, ff):
        """ff = Mbar chi_ddot_r + H_hat (B,5). Returns the actuator command u (B,6) = [T, M_b, tau_arm_ff]."""
        c = self.cfg
        rho = self.KD * s
        rho[:, 3:5] = 0.0
        sl = slice(0, 3)
        ns = s[:, sl].norm(dim=-1, keepdim=True)
        self.sig[:, 0] = (self.sig[:, 0] + self.dt * (c.asmc_gamma * ns[:, 0] - c.asmc_kappa * self.sig[:, 0])).clamp(0.0, c.asmc_smax)
        rho[:, sl] = rho[:, sl] + self.sig[:, 0:1] * s[:, sl] / (ns + c.asmc_phi)
        tau = ff - rho @ self.Mbar.T
        F = tau[:, 0:3]
        R = quat_to_rotmat(x_att[:, 6:10] / x_att[:, 6:10].norm(dim=-1, keepdim=True))
        b3 = R[:, :, 2]
        T = (F * b3).sum(-1, keepdim=True)
        b3d = F / F.norm(dim=-1, keepdim=True)
        b1c = torch.zeros_like(b3d); b1c[:, 0] = 1.0
        b2d = torch.cross(b3d, b1c, dim=-1); b2d = b2d / b2d.norm(dim=-1, keepdim=True)
        b1d = torch.cross(b2d, b3d, dim=-1)
        Rd = torch.stack([b1d, b2d, b3d], -1)
        E = Rd.transpose(1, 2) @ R - R.transpose(1, 2) @ Rd
        eR = 0.5 * torch.stack([E[:, 2, 1], E[:, 0, 2], E[:, 1, 0]], -1)
        w = x_att[:, 10:13]
        self.ieR = torch.clamp(self.ieR + eR * self.dt, -c.att_i_clamp, c.att_i_clamp)
        self.alpha_cmd = -self.kR * eR - self.kw * w - self.kiR * self.ieR
        Mb = self.att_id(x_att, self.alpha_cmd)
        u = torch.cat([T, Mb, tau[:, 3:5]], -1)
        self.alpha_cmd = torch.zeros_like(self.alpha_cmd)          # H4: the next feed-forward sees omega_dot = 0
        return torch.max(torch.min(u, self.u_max), self.u_min)
