"""Closed-loop flight engine for the live demo: several drones in one MuJoCo scene, same flight, different feed-forward.

Every drone runs the package's deployment stack (MetaL/runtime.py): sensor noise (SensorModel), the deployed filters
and labels (MeasurementLayer), the adaptive sliding-mode controller (ASMC) and a residual model as feed-forward:
    ff = Mbar chi_ddot_r + H_hat(state, chi_ddot_r)          (Runtime / ASMC convention, omega_dot = 0 as in H4)
Methods (the oracle-trained models of the benchmark, results/oracle_demo/):
    nominal    MetaL.runtime.NominalFF (URDF rigid body, no learning)
    ridge      H_hat = ridge(x)                    (global, never adapts)
    mlp        H_hat = MLP(x)                      (global, never adapts)
    mlp_refit  H_hat = phi(x) W, the output layer W re-fitted by ridge on the last 1 s of MEASURED data every 0.1 s
    metal_v2   theta = adapt_rbc on the last 1 s of measured data every 0.1 s (the benchmark's window solver, then
               the package's physical projection), H_hat = Y_rb pi_tot(theta) + Y_d k(c, theta) - Mbar chi_ddot
    truth      (optional reference) the true parameters, switched at every payload change
Adaptive methods see exactly what the dataset builder gave them in training (measured state, H_meas, filtered
accelerations, the previous command); nothing about the payload or the wind is passed to any method.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

from MetaL.config import RobotConfig
from MetaL.controller import ASMC
from MetaL.measurement import SensorModel
from MetaL.model import Yd, project_theta, stretch_terms
from MetaL.model_rbc import adapt_rbc, load_any
from MetaL.model_training.benchmark.baselines import MLP, NX, Ridge
from MetaL.model_training.shard_windows import KEYS, PRE, WinR
from MetaL.rb import RigidBody
from MetaL.runtime import Runtime
from MetaL.dataset_collection.sim.scenario import nominal_tasks, task_k

from mj_drone import MuJoCoDrones

D64, F32 = torch.float64, torch.float32
LABELS = {"nominal": "0 Nominal physics", "ridge": "1 Ridge regression", "mlp": "2 MLP 2x160",
          "mlp_refit": "5 MLP + refit", "metal_v2": "9 Meta-L v2", "metal_pi": "9+ Meta-L + \u03c0\u0302 attitude",
          "truth": "True model (ref.)"}
COLORS = {"nominal": "#888780", "ridge": "#378ADD", "mlp": "#EF9F27", "mlp_refit": "#D4537E", "metal_v2": "#1D9E75",
          "metal_pi": "#7C4DDB", "truth": "#2C2C2A"}


# ============================================================================ helpers
def row(obj, i):
    """Slice batch row i (keeping the batch dim) out of tensors / tuples / dicts."""
    if torch.is_tensor(obj):
        return obj[i:i + 1]
    if isinstance(obj, tuple):
        return tuple(row(o, i) for o in obj)
    if isinstance(obj, dict):
        return {k: row(v, i) for k, v in obj.items()}
    return obj


def ml_inputs(st, acc, wd):
    """The 27 benchmark inputs [R, v, w, a, adot, chi_ddot (5), w_dot (3)] from a runtime state dict."""
    return torch.cat([st["R"].reshape(-1, 9), st["v"], st["w"], st["a"], st["ad"], acc, wd], -1).float()


class FF:
    """Feed-forward of one drone (batch 1)."""
    name = ""

    def observe(self, k, d):
        pass

    def start_step(self, k, st):
        pass

    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        raise NotImplementedError


class NominalPhysFF(FF):
    """MetaL.runtime.NominalFF (Y_rb(chi_ddot_r) pi_URDF) on the shared regressor."""
    name = "nominal"
    uses_Y = True

    def __init__(self, pi0):
        self.pi = pi0

    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        return Y @ self.pi


class TruthFF(FF):
    """MetaL.runtime.OracleModelFF (true pi incl. payload and steady wind, true dissipation) on the shared regressor."""
    name = "truth"
    uses_Y = True

    def __init__(self, k_true, eps):
        self.k, self.eps, self.cur = k_true, eps, None

    def set_truth(self, pi):
        self.cur = pi

    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        return (torch.einsum("bik,bk->bi", Y, self.cur)
                + (Yd(st["R"], st["v_r"], st["ad_r"], self.eps) @ self.k.unsqueeze(-1)).squeeze(-1))


class GlobalMLFF(FF):
    """Ridge or MLP: H_hat = model(x at the reference acceleration); never adapts."""

    def __init__(self, model, Mbar, name):
        self.model, self.Mbar, self.name = model, Mbar, name

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        return acc_r @ self.Mbar.T + self.model(ml_inputs(st, acc_r, wd_r)).double()


class MLPRefitFF(FF):
    """MLP whose output layer is re-fitted on the last n_sup measured samples every `every` ticks (benchmark method 5)."""
    name = "mlp_refit"

    def __init__(self, net: MLP, lam, filt, gtot, Mbar, n_sup=100, every=10):
        self.net, self.lam, self.filt, self.g, self.Mbar = net, lam, filt, gtot, Mbar
        self.W0 = torch.cat([net.head.weight.T, net.head.bias[None]], 0).detach().double()
        self.W = self.W0.clone(); self.n_sup, self.every = n_sup, every
        self.F, self.Y = [], []

    @torch.no_grad()
    def observe(self, k, d):
        x = ml_inputs(d["st"], d["acc_m"], d["w_d"])
        self.F.append(self.net.features(x)[0]); self.Y.append((d["H_m"][0] / self.net.Hs.double()))
        keep = self.n_sup + (48 if self.filt else 0)
        self.F, self.Y = self.F[-keep:], self.Y[-keep:]
        if len(self.Y) >= keep and k % self.every == 0:
            Fh = torch.stack(self.F)[None]
            if self.filt:
                from MetaL.filters import fir_t
                Fh = fir_t(Fh, self.g)
            Ph = torch.cat([Fh[0, -self.n_sup:], torch.ones(self.n_sup, 1)], -1).double()
            Yt = torch.stack(self.Y[-self.n_sup:]).double()
            A = Ph.T @ Ph / self.n_sup + self.lam * torch.eye(Ph.shape[1], dtype=D64)
            self.W = self.W0 + torch.cholesky_solve(Ph.T @ (Yt - Ph @ self.W0) / self.n_sup, torch.linalg.cholesky(A))

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        f = self.net.features(ml_inputs(st, acc_r, wd_r)).double()
        Hh = (torch.cat([f, torch.ones(1, 1, dtype=D64)], -1) @ self.W) * self.net.Hs.double()
        return acc_r @ self.Mbar.T + Hh


class MetaLv2FF(FF):
    """Meta-L v2 in closed loop: the benchmark's window solver (adapt_rbc) on the last 1 s of measured data, re-run
    every `every` ticks, then the package's physical projection; prior theta_bar(c) before the first full window."""
    name = "metal_v2"

    def __init__(self, m, Mbar, gtot, dt, n_sup=100, every=10):
        self.m, self.Mbar, self.gtot, self.dt = m, Mbar, gtot, dt
        self.n_sup, self.every, self.L = n_sup, every, PRE + n_sup
        self.buf = {k_: [] for k_ in KEYS}
        self.z = []
        self.th = None; self.c = None
        self.mass_est = float("nan"); self.payload_est = float("nan")

    @torch.no_grad()
    def observe(self, k, d):
        st, ref = d["st"], d["ref"]
        u_prev = d["u_prev"] if d.get("u_prev") is not None else d["u"]
        rec = dict(R=st["R"].reshape(1, 9), v=st["v"], w=st["w"], a=st["a"], ad=st["ad"],
                   acc_true=d["acc_m"], wdot_true=d["w_d"], acc_meas=d["acc_m"], wdot_meas=d["w_d"], wdot_lag=d["w_lag"],
                   H_true=d["H_m"], H_meas=d["H_m"], accd_F=d["accd_F"], ad_des=ref[4], v_des=ref[1], uprev=u_prev)
        for k_ in KEYS:
            self.buf[k_].append(rec[k_][0].float())
            self.buf[k_] = self.buf[k_][-self.L:]
        if len(self.buf["v"]) >= self.L and k % self.every == 0:
            arrs = {k_: torch.stack(self.buf[k_])[None] for k_ in KEYS}
            W = WinR(arrs, torch.zeros(1, self.L), self.Mbar.float(), self.gtot, self.dt, rbc=True)
            T = stretch_terms(self.m, W, torch.arange(1), torch.arange(self.L)[None], self.gtot)
            th = adapt_rbc(self.m, T, slice(PRE, self.L))
            self.th = project_theta(self.m, th).double()
            self._log_mass()

    def _log_mass(self):
        pi = self.m.pi_tot(self.th.float())
        self.mass_est = float(pi[0, 0] + pi[0, 4] + pi[0, 14])
        self.payload_est = float(self.th[0, 27]) * self.m.p_scale

    @torch.no_grad()
    def start_step(self, k, st):
        """Encoder input of tick k (z_rbc): measured state + the previous command (thrust, arm torques) + the previous
        measured acceleration; the context c of the last 25 ticks sets the drag prior and theta_bar(c)."""
        last = self.buf["acc_meas"][-1] if self.buf["acc_meas"] else torch.zeros(5)
        up = self.buf["uprev"][-1] if self.buf["uprev"] else torch.zeros(6)
        up = self._u_last if getattr(self, "_u_last", None) is not None else up
        zb = torch.cat([st["R"].reshape(9), st["v"][0], st["w"][0], st["a"][0], st["ad"][0]]).float()
        self.z.append(torch.cat([zb, up[0:1].float(), up[4:6].float(), last.float()]))
        self.z = self.z[-25:]
        c = self.m.latent(torch.stack(self.z)[None])[:, -1]
        self.c = c
        if self.th is None:
            self.th = self.m.theta_bar_c(c).double()
            self._log_mass()

    def set_last_command(self, u):
        self._u_last = u[0].float()

    uses_Y = True

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k, Y=None):
        m = self.m
        pi = m.pi_tot(self.th.float()).double()
        kb = m.kbar(self.c, (1,)).double()
        kt = (kb + m.kn.double() * self.th[:, -10:]).clamp_min(0.0)
        return torch.einsum("bik,bk->bi", Y, pi) + (Yd(st["R"], st["v_r"], st["ad_r"], m.robot.eps_fric) @ kt.unsqueeze(-1)).squeeze(-1)


class MultiFF:
    """The Runtime's residual for B drones with different feed-forwards (row i -> methods[i]). The rigid-body
    regressor at the reference acceleration is built once per tick for all drones and shared."""

    def __init__(self, methods: List[FF], rbm: RigidBody):
        self.methods, self.rbm = methods, rbm
        self.need_Y = any(getattr(f, "uses_Y", False) for f in methods)

    def observe(self, k, d):
        for i, f in enumerate(self.methods):
            f.observe(k, row(d, i))

    def start_step(self, k, st):
        for i, f in enumerate(self.methods):
            f.start_step(k, row(st, i))

    @torch.no_grad()
    def feedforward(self, st, acc_r, wd_r, k):
        Y = None
        if self.need_Y:
            Y = self.rbm.regressor(st["R"].float(), st["w"].float(), wd_r.float(), st["a"].float(), st["ad"].float(),
                                   acc_r[:, :3].float(), acc_r[:, 3:].float()).double()
        out = []
        for i, f in enumerate(self.methods):
            kw = dict(Y=Y[i:i + 1]) if getattr(f, "uses_Y", False) else {}
            out.append(f.feedforward(row(st, i), acc_r[i:i + 1], wd_r[i:i + 1], k, **kw))
        return torch.cat(out, 0)


class LiveRuntime(Runtime):
    """MetaL.runtime.Runtime.step with the extra signals the adaptive methods buffer (state, reference, measured
    omega_dot and its lagged instrument, the previous command) passed to observe(). Same operations otherwise."""

    @torch.no_grad()
    def step(self, k, xm, x_att, ref, acc_raw=None, tau5_prev=None):
        B = self.B
        a_dd, w_d, w_lag = self.meas.measure(xm)
        st = self.state(xm, ref)
        if self.prev is not None:
            pv = self.prev
            acc_m, H_m, accd_F = self.meas.finish(acc_raw, pv["a_dd"], tau5_prev, pv["accd"])
            ps = pv["st"]
            # Y0 / Ym / Y0i / Yi (only the package's IV-Kalman MetaLFF and DOBFF read them) are not built here:
            # the methods of this demo build their own regressors on their windows.
            d = dict(acc_m=acc_m, H_m=H_m, accd_F=accd_F,
                     st=ps, ref=pv["ref"], w_d=pv["w_d"], w_lag=pv["w_lag"], u=pv.get("u"), u_prev=pv.get("u_prev"))
            self.res.observe(k - 1, d)
        self.res.start_step(k, st)
        s, acc_r, e = self.ctrl.reference(xm, ref)
        ff = self.res.feedforward(st, acc_r, self.ctrl.alpha_cmd, k)
        u = self.ctrl.command(x_att, s, ff)
        prev_u = self.prev.get("u") if self.prev is not None else None
        self.prev = dict(a_dd=a_dd, accd=torch.cat([ref[2], ref[5]], -1), st=st, ref=ref, w_d=w_d, w_lag=w_lag,
                         u=u, u_prev=prev_u)
        return u


# ============================================================================ scenario
def demo_reference(T_total: float, dt: float, period: float = 8.0, ax: float = 0.8, az: float = 0.35, z0: float = 1.5):
    """Vertical figure-8 in the x-z plane (seen side-on by the camera) and a slow arm sweep (inside the training
    arm range): (p, v, a, q, dq, ddq), each (1, ch, N)."""
    t = torch.arange(int(round(T_total / dt)), dtype=D64) * dt
    w = 2 * math.pi / period
    x = ax * torch.sin(w * t); vx = ax * w * torch.cos(w * t); axx = -ax * w ** 2 * torch.sin(w * t)
    z = z0 + az * torch.sin(2 * w * t); vz = 2 * az * w * torch.cos(2 * w * t); azz = -4 * az * w ** 2 * torch.sin(2 * w * t)
    zero = torch.zeros_like(t)
    wa = 0.55 * w
    q1 = 0.20 + 0.30 * torch.sin(wa * t); dq1 = 0.30 * wa * torch.cos(wa * t); ddq1 = -0.30 * wa ** 2 * torch.sin(wa * t)
    q2 = 0.90 + 0.35 * torch.sin(wa * t + 1.0); dq2 = 0.35 * wa * torch.cos(wa * t + 1.0); ddq2 = -0.35 * wa ** 2 * torch.sin(wa * t + 1.0)
    st = lambda *c: torch.stack(c, 0)[None]
    return (st(x, zero, z), st(vx, zero, vz), st(axx, zero, azz), st(q1, q2), st(dq1, dq2), st(ddq1, ddq2))


@dataclass
class Events:
    """Scripted payload and wind schedule, repeating every `period` seconds; keys can override it live."""
    period: float = 40.0
    pick: tuple = (6.0, 22.0)          # pick at, drop at (s into the cycle)
    payload_kg: float = 0.6
    wind: tuple = (14.0, 30.0)         # wind on, off
    wind_N: tuple = (2.0, 0.0, 0.0)
    gust_sigma: float = 0.3
    manual_payload: Optional[bool] = None
    manual_wind: Optional[bool] = None

    def payload(self, t):
        if self.manual_payload is not None:
            return self.payload_kg if self.manual_payload else 0.0
        c = t % self.period
        return self.payload_kg if self.pick[0] <= c < self.pick[1] else 0.0

    def wind_on(self, t):
        if self.manual_wind is not None:
            return self.manual_wind
        c = t % self.period
        return self.wind[0] <= c < self.wind[1]


# ============================================================================ the flight
def load_models(results_dir: str, cfg: RobotConfig):
    m = load_any(os.path.join(results_dir, "model_v2_oracle_s0.pt"), cfg); m.eval()
    b = torch.load(os.path.join(results_dir, "baselines.pt"), weights_only=False, map_location="cpu")
    Xd = torch.randn(64, NX); Hs = m.Hs.clone()
    ridge = Ridge(Xd, torch.randn(64, 5), Hs, 1.0); ridge.load_state_dict(b["ridge"]); ridge.eval()
    mlp = MLP(Xd, Hs, b.get("mlp_width", 160)); mlp.load_state_dict(b["mlp"]); mlp.eval()
    return dict(metal=m, ridge=ridge, mlp=mlp, refit_lam=b["refit_lam"], refit_filt=b["refit_filt"])


class Flight:
    def __init__(self, cfg: RobotConfig, models: Dict, methods=("nominal", "ridge", "mlp", "mlp_refit", "metal_v2"),
                 events: Optional[Events] = None, seed: int = 0, T_ref: float = 600.0, spacing: float = 2.2,
                 refit_every: int = 10, diverge_m: float = 2.5):
        self.cfg, self.methods, self.ev = cfg, list(methods), events or Events()
        B = self.B = len(self.methods)
        self.sim = MuJoCoDrones(cfg, B, spacing=spacing, colors=[COLORS[k] for k in self.methods], axis="x")
        rbm = RigidBody(cfg)
        self.Mbar = torch.as_tensor(rbm.mbar(), dtype=D64)
        from MetaL.filters import design
        self.gtot = torch.as_tensor(design(cfg)[2], dtype=F32)
        self.tasks = nominal_tasks(B, cfg, payload=0.0); self.tasks["motor_tau"] = np.full(B, 0.04)
        self.k_true = task_k(self.tasks)
        self.refs = demo_reference(T_ref, cfg.dt)
        self.N = self.refs[0].shape[-1]
        ffs = []
        for k in self.methods:
            if k == "nominal":
                ffs.append(NominalPhysFF(torch.as_tensor(rbm.pi_nominal(), dtype=D64)))
            elif k in ("ridge", "mlp"):
                ffs.append(GlobalMLFF(models[k], self.Mbar, k))
            elif k == "mlp_refit":
                ffs.append(MLPRefitFF(models["mlp"], models["refit_lam"], models["refit_filt"], self.gtot, self.Mbar,
                                      every=refit_every))
            elif k == "metal_v2":
                ffs.append(MetaLv2FF(models["metal"], self.Mbar, self.gtot, cfg.dt, every=refit_every))
            elif k == "metal_pi":                                # Meta-L whose pi-hat also drives its attitude loop
                from pi_attitude import MetaLPiFF
                ffs.append(MetaLPiFF(models["metal"], self.Mbar, self.gtot, cfg.dt, every=refit_every))
            elif k == "truth":
                o = TruthFF(self.k_true[:1], cfg.eps_fric); ffs.append(o); self._truth = o
            else:
                raise ValueError(k)
        self.ffs = ffs
        att = self.sim.attitude_id()
        self.pi_att = None
        if "metal_pi" in self.methods:                           # per-drone attitude models: nominal, except the pi-hat drone
            from pi_attitude import AttitudeBank, AttitudeModel, PiAttitude
            self.i_pi = self.methods.index("metal_pi"); self.pi_att = PiAttitude(cfg, rbm)
            bank = [AttitudeModel(cfg)] * B; bank[self.i_pi] = self.pi_att.model
            att = AttitudeBank(bank).fn()
        self.rt = LiveRuntime(cfg, MultiFF(ffs, rbm), self.Mbar, att, B)
        self.rng = np.random.default_rng(seed); self.gen = torch.Generator().manual_seed(seed)
        self.sensor1 = SensorModel(cfg, 1, self.rng)
        self.rbm = rbm; self.diverge_m = diverge_m; self.spacing = spacing
        self.reset()

    def ref(self, k):
        k = k % self.N
        return tuple(r[:, :, k].expand(self.B, -1).clone() for r in self.refs)

    def reset(self):
        x0 = torch.zeros(self.B, 17, dtype=D64); x0[:, 6] = 1.0
        r0 = self.ref(0)
        x0[:, 0:3] = r0[0]; x0[:, 3:6] = r0[1]; x0[:, 13:15] = r0[3]; x0[:, 15:17] = r0[4]
        self.sim.reset(self.tasks, x0, thrust0=self.cfg.m_urdf * self.cfg.gravity)
        self.rt.prev = None
        if self.pi_att is not None:
            from pi_attitude import MetaLPiFF
            f = self.ffs[self.i_pi]
            if f.n_adapt or f.pi_hat is not None:                # a re-run: fresh Meta-L + pi-hat state
                self.ffs[self.i_pi] = self.rt.res.methods[self.i_pi] = MetaLPiFF(f.m, f.Mbar, f.gtot, f.dt, every=f.every)
            self.pi_att.reset()
        self.k = 0; self.t = 0.0; self.v_prev = None; self.tau5_prev = None
        self.ou = np.zeros(3); self.crashed = np.zeros(self.B, bool)
        self.log = dict(t=[], err=[], p=[], p_ref=[], payload=[], wind=[], mass_est=[], qpos=[], crashed=[])
        self.err2 = np.zeros(self.B); self.n_err = 0

    def _noise(self, x):
        """One sensor-noise draw shared by all drones (same flight, same sensors)."""
        xm1 = self.sensor1.measure(x[:1])
        return x + (xm1 - x[:1])

    @torch.no_grad()
    def step(self):
        cfg, k = self.cfg, self.k
        t = k * cfg.dt
        pay = self.ev.payload(t)
        self.sim.set_payload(torch.full((self.B,), pay, dtype=D64))
        if hasattr(self, "_truth"):
            pt = torch.as_tensor(self.rbm.pi_task(cfg.base_mass, cfg.link1_mass, cfg.link2_mass, pay,
                                                  self._wind_steady(t)), dtype=D64)[None]
            self._truth.set_truth(pt)
        ref = self.ref(k)
        x = self.sim.state()
        xm = self._noise(x)
        acc_raw = None
        if self.v_prev is not None:
            n = torch.as_tensor(self.rng.normal(0, cfg.sensor["accel_m_s2"], (1, 3)), dtype=D64)
            acc_raw = (x[:, 3:6] - self.v_prev) / cfg.dt + n
        u = self.rt.step(k, xm, x, ref, acc_raw, self.tau5_prev)
        u = torch.where(torch.isfinite(u), u, torch.zeros_like(u))
        wind = self._wind(t)
        x_k = x.clone()
        out = self.sim.step(u, ref[3], ref[4], torch.as_tensor(wind, dtype=D64)[None].expand(self.B, -1))
        self.rt.prev["u"] = out["u_first"]                       # the dataset's U (servo PD included)
        for i, f in enumerate(self.ffs):
            if isinstance(f, MetaLv2FF):
                f.set_last_command(out["u_first"][i:i + 1])
        if self.pi_att is not None:
            self.pi_att.update(self.ffs[self.i_pi])
        self.v_prev, self.tau5_prev = x_k[:, 3:6], out["tau5"]
        err = (x_k[:, 0:3] - ref[0]).norm(dim=-1).numpy()
        bad = (~np.isfinite(err)) | (err > self.diverge_m)
        new = bad & ~self.crashed
        if new.any():
            self.crashed |= new
            for i in np.where(new)[0]:
                self.sim.park(int(i))
        err = np.where(self.crashed, np.nan, err)
        if t >= 2.0:
            ok = ~self.crashed
            self.err2[ok] += err[ok] ** 2; self.n_err += 1
        mv = next((f for f in self.ffs if isinstance(f, MetaLv2FF)), None)
        L = self.log
        L["t"].append(t); L["err"].append(err); L["p"].append(x_k[:, 0:3].numpy() + self.sim.origin)
        L["p_ref"].append(ref[0][0].numpy()); L["payload"].append(pay); L["wind"].append(wind.copy())
        L["mass_est"].append(mv.mass_est if mv else np.nan); L["qpos"].append(self.sim.d.qpos.astype(np.float32).copy())
        L["crashed"].append(self.crashed.copy())
        self.k += 1; self.t = self.k * cfg.dt
        return err

    def _wind_steady(self, t):
        return np.asarray(self.ev.wind_N) if self.ev.wind_on(t) else np.zeros(3)

    def _wind(self, t):
        a = math.exp(-self.cfg.dt / 0.5); b = self.ev.gust_sigma * math.sqrt(1 - a * a)
        self.ou = a * self.ou + b * self.rng.normal(size=3)
        return self._wind_steady(t) + (self.ou if self.ev.wind_on(t) else 0.0)

    def rmse_cm(self):
        return 100 * np.sqrt(self.err2 / max(self.n_err, 1))

    def true_mass(self, t=None):
        t = self.t if t is None else t
        return self.cfg.m_urdf + self.ev.payload(t)

    def arrays(self):
        return {k: np.asarray(v) for k, v in self.log.items()}
