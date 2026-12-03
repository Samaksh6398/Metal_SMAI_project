"""Online estimator: IV-Kalman (block B10, Fig. 5 of the architecture page). Batched over tasks, float64.

Per step (row-normalized units, R = I):
  predict   P <- P + Q,  Q_g = P0_g dt / tau_g
  relevance r_g = EWMA corr(acc_meas, acc_desired) per row group (tau_r = 2 s); Z rows <- Phi rows if r_g < 0.5
  update    K = P Z^T (Phi P Z^T + I)^-1;  e = r - Phi theta;  s = max(0, 1 - d0/|e|)
            theta += s K e;  P -= s K Phi P
  every 10  cap  P <- D clip_eig(D^-1 sym(P) D^-1, [1e-8, 1]) D,  D = sqrt(P0)
            hard clip of masses / payload, pseudo-inertia >= 0
Ported unchanged from experiments/meta_v071/estimator_v071.py.
"""
from __future__ import annotations

import math

import torch

from .model import GROUPS7, N_REF, R_MIN, ROWGROUPS, MetaL, bound_masses, project_theta

TAU = {"base": 60.0, "link1": 60.0, "link2": 30.0, "wind": 5.0, "payload": 1.0, "k_trans": 10.0, "k_arm": 10.0}
TAU_R, D0 = 2.0, 0.3
D64 = torch.float64


class IVKalman:
    def __init__(self, m: MetaL, B: int, dt: float = 0.01, project_fn=project_theta, tau=None, r_min=R_MIN, d0=D0,
                 use_switch=True, use_cap=True, use_bounds=True):
        self.m, self.B, self.project_fn = m, B, project_fn
        tau = TAU if tau is None else tau
        self.dt = dt
        self.p0 = 1.0 / (m.mu_vec().detach().double() * N_REF)
        q = torch.cat([self.p0[a:b] * dt / tau[g] for g, (a, b) in GROUPS7.items()])
        self.Q = torch.diag(q)
        self.th = m.theta_bar.detach().double().expand(B, -1).clone()
        self.P = torch.diag(self.p0).expand(B, -1, -1).clone()
        self.D = torch.sqrt(self.p0)
        self.ar = math.exp(-dt / TAU_R)
        self.mom = {g: torch.zeros(B, 3, dtype=D64) for g in ROWGROUPS}
        self.r_min, self.d0 = r_min, d0
        self.use_switch, self.use_cap, self.use_bounds = use_switch, use_cap, use_bounds
        self.k = 0
        self.last = {}
        self.p_tol = 1.0 + 10 * dt / min(tau.values())        # E10 reading of "P <= P0 at every step"

    def relevance(self, acc_m, accd):
        out = {}
        for g, sl in ROWGROUPS.items():
            a, z = acc_m[:, sl].double(), accd[:, sl].double()
            new = torch.stack([(a * z).sum(-1), (a * a).sum(-1), (z * z).sum(-1)], -1)
            self.mom[g] = self.ar * self.mom[g] + (1 - self.ar) * new
            M = self.mom[g]
            out[g] = M[:, 0] / torch.sqrt(M[:, 1] * M[:, 2] + 1e-12)
        return out

    def step(self, F, Zi, r, acc_m, accd):
        """F, Zi: (B, 5, 38) row-normalized regressor / instruments; r: (B, 5) row-normalized residual target."""
        F, Zi, r = F.double(), Zi.double(), r.double()
        rel = self.relevance(acc_m, accd)
        Z = Zi.clone()
        if self.use_switch:
            for g, sl in ROWGROUPS.items():
                weak = (rel[g] < self.r_min)[:, None, None]
                Z[:, sl] = torch.where(weak, F[:, sl], Zi[:, sl])
        self.P = self.P + self.Q
        PZt = self.P @ Z.transpose(1, 2)
        S = F @ PZt + torch.eye(5, dtype=D64)
        K = torch.linalg.solve(S.transpose(1, 2), PZt.transpose(1, 2)).transpose(1, 2)
        e = r - (F @ self.th.unsqueeze(-1)).squeeze(-1)
        ne = e.norm(dim=-1, keepdim=True)
        s = (1.0 - self.d0 / (ne + 1e-12)).clamp_min(0.0)
        self.th = self.th + s * (K @ e.unsqueeze(-1)).squeeze(-1)
        self.P = self.P - s[..., None] * (K @ (F @ self.P))
        self.k += 1
        if self.k % 10 == 0:
            self.regularize()
        self.last = dict(rel_force=rel["force"], rel_arm=rel["arm"], s=s[:, 0],
                         trace_ratio=torch.diagonal(self.P, dim1=1, dim2=2).sum(-1) / self.p0.sum())
        return self.th

    def regularize(self):
        if self.use_cap:
            Ps = 0.5 * (self.P + self.P.transpose(1, 2))
            Sn = Ps / self.D[None, :, None] / self.D[None, None, :]
            ev, V = torch.linalg.eigh(Sn)
            Sn = V @ torch.diag_embed(ev.clamp(1e-8, 1.0)) @ V.transpose(1, 2)
            self.P = Sn * self.D[None, :, None] * self.D[None, None, :]
        th = self.th.float()
        if self.use_bounds:
            th = bound_masses(self.m, th)
        self.th = self.project_fn(self.m, th).double()

    def lam_max(self):
        """lambda_max(P0^-1/2 P P0^-1/2) per task: the E10 covariance-boundedness reading."""
        Sn = 0.5 * (self.P + self.P.transpose(1, 2)) / self.D[None, :, None] / self.D[None, None, :]
        return torch.linalg.eigvalsh(Sn)[:, -1]
