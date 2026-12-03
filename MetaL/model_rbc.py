"""Meta-L variant "rbc" (rigid-body context), 2026-11-13. An ADDITION: metal/model.py is not changed.

Main model: the encoder's context c sets only the dissipation prior k_bar(c); the rigid-body parameters start from one
learned constant theta_bar and the estimator (window IV-ridge in training, IV-Kalman in flight) moves them.

This variant: the same encoder ALSO gives the rigid-body prior, as one physically valid 6x6 spatial inertia per body:
    base    mass + first moment (4; the model has no base attitude rows, so no base inertia)
    link 1  10 numbers -> 4x4 pseudo-inertia J = L L^T (L lower-triangular, diagonal > 0)  <=>  6x6 spatial inertia
    link 2  same (the payload, a point mass at the gripper, belongs to link 2's body)
    theta_bar(c) = [ (pi_rb(c) - pi0) / pis ,  theta_bar_const[24:] ]   (wind, payload, k keep the learned constant)
and the estimator refines around it (prior mean theta_bar(c) instead of the constant). Every J is PSD by
construction, so every prior is a physical body. At initialisation (head output 0) pi_rb(c) = pi0: the main model's
starting point.

Encoder input (27 = 19 + 8): the main model's [R, v, w, arm angle, arm rate] + the thrust, the two arm torques and the
measured acceleration (5) of the last tick (z_rbc: aligned with what the controller has at each tick). Mass is force / acceleration: the main encoder (kinematics only) cannot see
it. The body moments in the data's uprev are NOT used: in rates mode PX4 makes them and the controller never knows them.
No payload adversary (the main model trains c to be payload-blind; here c must carry the payload).
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import nn

from .config import RobotConfig
from .model import (B0, P, Cfg, Encoder, MetaL, Norm, _pseudo, _unpseudo, iv_solve, mlp, relevance,
                    switch_instruments)

DZ_RBC = 27
LINKS = ((4, slice(5, 8), slice(8, 14)), (14, slice(15, 18), slice(18, 24)))   # (mass, first moment, inertia) indices
NRB = 24                                                                        # rigid-body entries of pi / theta
TRIL = torch.tril_indices(4, 4)                                                 # 10 entries of L


def z_rbc(zB, uprev, acc_meas):
    """(B, T, 19), (B, T, 6) [T, M_b(3), tau_arm(2)], (B, T, 5) -> (B, T, 27): zB + thrust + arm torques + measured acc.
    TIMING (as flown): at tick t the controller has the command of tick t-1 (uprev[t] = U[t-1], already so in the data)
    and the measured acceleration of tick t-1 only. The dataset's acc_meas[t] is the forward difference (nu[t+1] -
    nu[t]) / dt, filtered: one step of the future relative to the state at t. So the encoder gets acc_meas[t-1]
    (the first sample repeats; it lies in the burn-in, never used)."""
    acc_prev = torch.cat([acc_meas[..., :1, :], acc_meas[..., :-1, :]], -2)
    return torch.cat([zB, uprev[..., 0:1], uprev[..., 4:6], acc_prev], -1)


class MetaLRBC(MetaL):
    def __init__(self, cfg: Cfg, norm: Norm, Mbar, robot: RobotConfig):
        super().__init__(cfg, norm, Mbar, robot)
        assert self.use_c, "the rbc variant needs the encoder"
        self.enc = Encoder(DZ_RBC, d=cfg.enc_d, nh=cfg.enc_heads, dc=cfg.dc)
        self.rbh = mlp(cfg.dc, 4 + 10 + 10, cfg.rb_h)
        nn.init.zeros_(self.rbh[-1].weight); nn.init.zeros_(self.rbh[-1].bias)
        pi0 = self.pi0.double()
        L0 = []
        for mi, hs, Is in LINKS:
            J0 = _pseudo(pi0[mi], pi0[hs], pi0[Is])
            L0.append(torch.linalg.cholesky(J0 + 1e-10 * torch.eye(4, dtype=J0.dtype)).float())
        self.register_buffer("L0", torch.stack(L0))                             # (2, 4, 4)

    def pi_rb(self, c):
        """c (..., dc) -> the rigid-body part of pi (..., 24), physical by construction."""
        o = self.rbh(c)
        pi0 = self.pi0
        sh = o.shape[:-1]
        base_m = pi0[0] * torch.exp(o[..., 0:1])
        base_h = pi0[1:4] + self.pis[1:4] * o[..., 1:4]
        out = [base_m, base_h]
        for j, (mi, hs, Is) in enumerate(LINKS):
            oj = o[..., 4 + 10 * j:14 + 10 * j]
            L0 = self.L0[j]
            sc = torch.diagonal(L0).abs().mean()
            L = torch.zeros(*sh, 4, 4, dtype=o.dtype)
            L[..., TRIL[0], TRIL[1]] = L0[TRIL[0], TRIL[1]] + sc * oj
            d = torch.arange(4)
            L[..., d, d] = L0[d, d] * torch.exp(oj[..., [0, 2, 5, 9]])         # diagonal entries of the tril order
            J = L @ L.transpose(-1, -2)
            m_, h_, I6 = _unpseudo(J)
            out += [m_.unsqueeze(-1), h_, I6]
        return torch.cat(out, -1)

    def theta_bar_c(self, c):
        """The estimator's prior mean (..., 38) for context c."""
        tb_rb = (self.pi_rb(c) - self.pi0[:NRB]) / self.pis[:NRB]
        rest = self.theta_bar[NRB:].expand(*tb_rb.shape[:-1], -1)
        return torch.cat([tb_rb, rest], -1)


def adapt_rbc(m: MetaLRBC, T, sup, iv=True, switch=True):
    """adapt() with a per-window prior mean theta_bar(c), c taken at the last support sample (causal)."""
    tb = m.theta_bar_c(T["c"][:, sup][:, -1])                                    # (B, 38)
    Phi = m.cols(T["Phi_rb"][:, sup], T["Yd_F"][:, sup])
    Psi = m.cols(T["Psi_rb"][:, sup], T["Yd_iF"][:, sup]) if iv else Phi
    if iv and switch:
        Psi = switch_instruments(Phi, Psi, relevance(T["acc_m"][:, sup], T["accd"][:, sup]))
    prior = ((T["Phi_rb"][:, sup] @ m.pi0) - (T["acc_m"][:, sup] @ m.Mbar.T) + T["Hk_F"][:, sup]
             + (Phi @ tb[:, None, :, None]).squeeze(-1))
    return tb + iv_solve(Phi, Psi, T["Hm"][:, sup] - prior, m.mu_vec(), m.Hs)


def load_any(path, robot: Optional[RobotConfig] = None):
    """Load a main or an rbc checkpoint."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    if robot is None:
        robot = RobotConfig(**ck["robot"]) if "robot" in ck else RobotConfig()
    cls = MetaLRBC if ck["cfg"].get("variant") == "rbc" else MetaL
    m = cls(Cfg(**ck["cfg"]), Norm(**ck["norm"]), torch.zeros(5, 5), robot)
    m.load_state_dict(ck["state"]); m.eval()
    return m
