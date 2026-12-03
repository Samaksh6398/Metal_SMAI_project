"""Deployment runtime: one call per control step (Fig. 4 of the architecture page).

    rt = Runtime(cfg, residual, Mbar, attitude_id, B)
    u  = rt.step(k, xm, x_att, ref, acc_raw, tau5_prev)

Inputs at step k (all torch float64, batch-first):
  xm        (B,17) measured state [p, v, q_wxyz, w, a, adot] (noisy: mocap, gyro, servos)
  x_att     (B,17) state used by the attitude loop (flight-stack estimate; the oracle harness passes the true state)
  ref       (p_d, v_d, a_d, q_d, dq_d, ddq_d), each (B,3) or (B,2)
  acc_raw   (B,3) raw base acceleration over (t_{k-1}, t_k] (EKF2 output before its low-pass); None at k = 0
  tau5_prev (B,5) generalized force applied on the rows [F_world(3), tau_1, tau_2] over (t_{k-1}, t_k]; None at k = 0
Output: u (B,6) = [T, M_b(3), tau_1_ff, tau_2_ff]; the servo PD on top of tau_ff runs in the actuator (adapter).

Residual models (what differs between methods; the controller is identical):
  NominalFF      Y_rb pi_URDF
  DOBFF          nominal + low-pass lumped disturbance (Q-filter cut-off f_c)
  OracleModelFF  true pi (switching with the payload) + true dissipation: the reference, not a baseline
  MetaLFF        Meta-L v0.7.1: adapt=True (IV-Kalman) or adapt=False (prior theta_bar only, 'ours_fixed')
Ported from experiments/meta_v05/closed_loop_v05.py (rollout loop, Nominal, DOB), meta_v06/closed_loop_v06.py
(OracleModel, OursV06) and meta_v071/closed_loop_v071.py (OursV07); every operation and dtype is kept.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch

from .config import RobotConfig
from .controller import ASMC
from .estimator import IVKalman
from .filters import Fir, design
from .measurement import MeasurementLayer, quat_to_rotmat
from .model import P, MetaL, Yd, project_theta
from .rb import RigidBody

D64 = torch.float64


# ============================================================================ residual models
class NominalFF:
    name = "nominal"

    def __init__(self, cfg: RobotConfig, Mbar):
        self.rbm = RigidBody(cfg)
        self.pi = torch.as_tensor(self.rbm.pi_nominal(), dtype=D64); self.Mbar = Mbar

    def observe(self, k, d):
        pass

    def start_step(self, k, st):
        pass

    def feedforward(self, st, acc_r, wd_r, k):
        Y = self.rbm.regressor(st["R"], st["w"], wd_r, st["a"], st["ad"], acc_r[:, :3], acc_r[:, 3:])
        return Y @ self.pi


class DOBFF(NominalFF):
    name = "dob"

    def __init__(self, cfg: RobotConfig, Mbar, fc: float):
        super().__init__(cfg, Mbar)
        self.alpha = 1.0 - math.exp(-2 * math.pi * fc * cfg.dt); self.d = None
        self.f_Y0 = Fir(design(cfg)[2])

    def observe(self, k, d):
        Y0 = d["Y0"]; Phi = (d["Ym"] - Y0) + self.f_Y0(Y0)
        dist = d["H_m"] - (Phi @ self.pi - d["acc_m"] @ self.Mbar.T)
        self.d = dist if self.d is None else self.d + self.alpha * (dist - self.d)

    def feedforward(self, st, acc_r, wd_r, k):
        ff = super().feedforward(st, acc_r, wd_r, k)
        return ff if self.d is None else ff + self.d


class OracleModelFF(NominalFF):
    """Reference controller: true rigid-body parameters (set by the harness at pick/release) and true dissipation."""
    name = "oracle_model"

    def __init__(self, cfg: RobotConfig, Mbar, k_true):
        super().__init__(cfg, Mbar); self.cur = None; self.k = k_true; self.eps = cfg.eps_fric

    def set_truth(self, pi_true):
        self.cur = pi_true

    def feedforward(self, st, acc_r, wd_r, k):
        Y = self.rbm.regressor(st["R"], st["w"], wd_r, st["a"], st["ad"], acc_r[:, :3], acc_r[:, 3:])
        return (torch.einsum("bik,bk->bi", Y, self.cur)
                + (Yd(st["R"], st["v_r"], st["ad_r"], self.eps) @ self.k.unsqueeze(-1)).squeeze(-1))


class MetaLFF:
    """Meta-L v0.7.1. adapt=True: IV-Kalman from step 100 on. adapt=False: theta = theta_bar (no adaptation)."""

    def __init__(self, m: MetaL, Mbar, adapt=True, name=None, record=True, **est_kw):
        self.m, self.adapt, self.name = m, adapt, name or ("ours" if adapt else "ours_fixed")
        self.Mbar = Mbar
        self.Hs = m.Hs.double(); self.pi0 = m.pi0.double()
        g = design(m.robot)[2]
        self.fY0, self.fY0i, self.fYd, self.fYdi, self.fHk = (Fir(g) for _ in range(5))
        self.zwin = []; self.cache = {}
        self.th = m.theta_bar.detach().double().clone().unsqueeze(0)
        self.est: Optional[IVKalman] = None; self.est_kw = est_kw
        self.record, self.health = record, []
        self.eps = m.robot.eps_fric

    @torch.no_grad()
    def start_step(self, k, st):
        m = self.m
        self.zwin.append(st["zB"].float()); self.zwin = self.zwin[-25:]
        c = m.latent(torch.stack(self.zwin, 1))[:, -1] if m.use_c else None
        kb = m.kbar(c, st["zB"].shape[:-1]).double()
        self.cache[k] = dict(kb=kb, Yd=Yd(st["R"], st["v"], st["ad"], self.eps),
                             Ydi=Yd(st["R"], st["vel_i"][:, :3], st["vel_i"][:, 3:5], self.eps))
        self.cache.pop(k - 3, None)

    def cols(self, Yr, Ydd):
        m = self.m
        return torch.cat([Yr * m.pis.double(), (Yr @ m.vp.double()).unsqueeze(-1) * m.p_scale, Ydd * m.kn.double()], -1)

    @torch.no_grad()
    def observe(self, k, d):
        C = self.cache[k]; B = C["kb"].shape[0]
        Phi_rb = (d["Ym"] - d["Y0"]) + self.fY0(d["Y0"]); Psi_rb = (d["Yi"] - d["Y0i"]) + self.fY0i(d["Y0i"])
        YdF, YdiF = self.fYd(C["Yd"]), self.fYdi(C["Ydi"])
        HkF = self.fHk((C["Yd"] @ C["kb"].unsqueeze(-1)).squeeze(-1))
        if not self.adapt:
            if self.th.shape[0] != B:
                self.th = self.th.expand(B, -1).clone()
            return
        if self.est is None:
            self.est = IVKalman(self.m, B, self.m.robot.dt, project_theta, **self.est_kw); self.th = self.est.th.clone()
        if k < 100:
            return
        F_ = self.cols(Phi_rb, YdF) / self.Hs[:, None]; Z_ = self.cols(Psi_rb, YdiF) / self.Hs[:, None]
        r = (d["H_m"] - (Phi_rb @ self.pi0 - d["acc_m"] @ self.Mbar.T + HkF)) / self.Hs
        self.th = self.est.step(F_, Z_, r, d["acc_m"], d["accd_F"]).clone()
        if self.record:
            self._log(k)

    def _log(self, k):
        th = self.th.float(); pi = self.m.pi_tot(th)
        h = dict(k=k, m_tot=(pi[:, 0] + pi[:, 4] + pi[:, 14]).numpy().copy(), p=(th[:, P] * self.m.p_scale).numpy().copy())
        h.update({kk: v.numpy().copy() for kk, v in self.est.last.items()})
        h["lam_max"] = self.est.lam_max().numpy().copy()
        self.health.append(h)

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k):
        m = self.m; C = self.cache[k]
        th = self.th.expand(st["R"].shape[0], -1)
        Y = m.rbm.regressor(st["R"].float(), st["w"].float(), wd_r.float(), st["a"].float(), st["ad"].float(),
                            acc_r[:, :3].float(), acc_r[:, 3:].float()).double()
        pi = m.pi_tot(th.float()).double()
        kt = (C["kb"] + m.kn.double() * th[:, -10:]).clamp_min(0.0)
        return torch.einsum("bik,bk->bi", Y, pi) + (Yd(st["R"], st["v_r"], st["ad_r"], self.eps) @ kt.unsqueeze(-1)).squeeze(-1)


# ============================================================================ runtime
class Runtime:
    def __init__(self, cfg: RobotConfig, residual, Mbar, attitude_id, B: int):
        self.cfg, self.res, self.B = cfg, residual, B
        self.Mbar = torch.as_tensor(Mbar, dtype=D64)
        self.rbm = RigidBody(cfg)
        self.meas = MeasurementLayer(cfg, B, self.Mbar)
        self.ctrl = ASMC(cfg, B, self.Mbar, attitude_id)
        self.prev = None
        self.LAM = torch.tensor(cfg.lam, dtype=D64)

    def state(self, xm, ref):
        R = quat_to_rotmat(xm[:, 6:10] / xm[:, 6:10].norm(dim=-1, keepdim=True))
        v, w, a, ad = xm[:, 3:6], xm[:, 10:13], xm[:, 13:15], xm[:, 15:17]
        zB = torch.cat([R.reshape(-1, 9), v, w, a, ad], -1)
        return dict(R=R, w=w, a=a, ad=ad, v=v, zB=zB, vel=torch.cat([v, ad, w], -1),
                    vel_i=torch.cat([ref[1], ref[4], w], -1),
                    v_r=ref[1] - self.LAM[:3] * (xm[:, 0:3] - ref[0]), ad_r=ref[4])

    def _Yf(self, ps, wd_, ad_, acc_):
        return self.rbm.regressor(ps["R"].float(), ps["w"].float(), wd_.float(), ps["a"].float(), ad_.float(),
                                  acc_[:, :3].float(), acc_[:, 3:].float()).double()

    @torch.no_grad()
    def step(self, k, xm, x_att, ref, acc_raw=None, tau5_prev=None):
        B = self.B
        a_dd, w_d, w_lag = self.meas.measure(xm)
        st = self.state(xm, ref)
        if self.prev is not None:
            pv = self.prev
            acc_m, H_m, accd_F = self.meas.finish(acc_raw, pv["a_dd"], tau5_prev, pv["accd"])
            ps = pv["st"]; Z3 = torch.zeros(B, 3, dtype=D64); Z5 = torch.zeros(B, 5, dtype=D64)
            adf, adi = ps["ad"], pv["ref"][4]
            d = dict(acc_m=acc_m, H_m=H_m, accd_F=accd_F,
                     Y0=self._Yf(ps, Z3, adf, Z5), Ym=self._Yf(ps, pv["w_d"], adf, acc_m),
                     Y0i=self._Yf(ps, Z3, adi, Z5), Yi=self._Yf(ps, pv["w_lag"], adi, accd_F))
            self.res.observe(k - 1, d)
        self.res.start_step(k, st)
        s, acc_r, e = self.ctrl.reference(xm, ref)
        ff = self.res.feedforward(st, acc_r, self.ctrl.alpha_cmd, k)
        u = self.ctrl.command(x_att, s, ff)
        self.prev = dict(a_dd=a_dd, accd=torch.cat([ref[2], ref[5]], -1), st=st, ref=ref, w_d=w_d, w_lag=w_lag)
        return u
