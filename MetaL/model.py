"""Meta-L v0.7.1 model, window solver, projection and meta-training (blocks B3-B6, B9, B11).

    H = tau - Mbar chi_ddot = Y_rb pi_tot + Y_d(R, v, adot) k
    pi_tot = pi_URDF + S_pi theta_pi + v_p p_scale theta_p                (27 + 1 adapted)
    k      = k_bar(c) + K_nom theta_k,   k_bar(c) = K_nom softplus(g(c) + b0) >= 0     (10 adapted)
    theta  = theta_bar + Delta,  Delta by IV-ridge (Bayesian scaling n_ref = 100, 7 meta-learned prior strengths)

Ported from experiments/meta_v04..meta_v071 without changing any operation. Parameter names match the frozen
checkpoints (results/model_<variant>_s<seed>.pt), which load directly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn

from .config import RobotConfig
from .filters import fir_t
from .rb import P, RigidBody

F32 = torch.float32
NK = 10
NTH = P + 1 + NK                      # 38
BURN_C = 24                           # encoder history (25-step window)
N_REF = 100.0
B0 = math.log(math.e - 1.0)           # softplus(B0) = 1
GROUPS7 = {"base": (0, 4), "link1": (4, 14), "link2": (14, 24), "wind": (24, 27), "payload": (27, 28),
           "k_trans": (28, 34), "k_arm": (34, 38)}
R_MIN = 0.5
ROWGROUPS = {"force": slice(0, 3), "arm": slice(3, 5)}


# ============================================================================ dissipation regressor (B4)
def Yd(R, v, ad, eps_fric=0.05):
    """(..., 5, 10): columns multiply k = [lin(3), quad(3), visc(2), coul(2)]; body-frame drag rotated to world."""
    vb = (R.transpose(-1, -2) @ v.unsqueeze(-1)).squeeze(-1)
    nv = v.norm(dim=-1, keepdim=True)
    sh = v.shape[:-1]
    Y = torch.zeros(*sh, 5, NK, dtype=v.dtype)
    Y[..., :3, 0:3] = R * vb.unsqueeze(-2)
    Y[..., :3, 3:6] = R * (vb * nv).unsqueeze(-2)
    Y[..., 3, 6] = ad[..., 0]; Y[..., 4, 7] = ad[..., 1]
    Y[..., 3, 8] = torch.tanh(ad[..., 0] / eps_fric); Y[..., 4, 9] = torch.tanh(ad[..., 1] / eps_fric)
    return Y


# ============================================================================ encoder (B5)
class BandedAttention(nn.Module):
    def __init__(self, d, nh, win):
        super().__init__()
        self.nh, self.win, self.dh = nh, win, d // nh
        self.qkv = nn.Linear(d, 3 * d); self.o = nn.Linear(d, d)
        self.rel = nn.Parameter(torch.zeros(nh, win))

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.nh, self.dh).permute(2, 0, 3, 1, 4)
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dh)
        i = torch.arange(T)
        delta = i[:, None] - i[None, :]
        valid = (delta >= 0) & (delta < self.win)
        bias = torch.zeros(self.nh, T, T)
        bias[:, valid] = self.rel[:, delta[valid]]
        s = s + bias
        s = s.masked_fill(~valid, float("-inf"))
        a = torch.softmax(s, -1)
        y = (a @ v).transpose(1, 2).reshape(B, T, d)
        return self.o(y)


class Encoder(nn.Module):
    """Causal transformer whose receptive field is exactly 25 steps (2 layers x window 13)."""

    def __init__(self, dz, d=32, nh=2, layers=2, win=13, dc=6):
        super().__init__()
        self.inp = nn.Linear(dz, d)
        self.att = nn.ModuleList([BandedAttention(d, nh, win) for _ in range(layers)])
        self.ff = nn.ModuleList([nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d)) for _ in range(layers)])
        self.n1 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.n2 = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.out = nn.Linear(d, dc)

    def forward(self, z):
        h = self.inp(z)
        for att, ff, n1, n2 in zip(self.att, self.ff, self.n1, self.n2):
            h = h + att(n1(h)); h = h + ff(n2(h))
        return torch.tanh(self.out(h))


def mlp(i, o, h=96):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


# ============================================================================ data
class Split:
    """One dataset split (npz written by metal.data.builder or the frozen experiments)."""
    KEYS = ["R", "v", "w", "a", "ad", "acc_true", "wdot_true", "acc_meas", "wdot_meas", "wdot_lag", "H_true", "H_meas",
            "accd_F", "ad_des", "v_des", "uprev"]

    def __init__(self, path):
        d = np.load(path); self.raw = d
        g = lambda k: torch.as_tensor(d[k], dtype=F32)
        for k in self.KEYS:
            setattr(self, k, g(k))
        self.Rm = self.R.view(*self.R.shape[:-1], 3, 3)
        self.payload = torch.as_tensor(d["task_payload"], dtype=F32)
        self.Mbar = torch.as_tensor(d["Mbar"], dtype=F32); self.gtot = torch.as_tensor(d["gtot"], dtype=F32)
        self.dt = float(d["dt"]); self.E, self.T = self.v.shape[:2]
        self.zB = torch.cat([self.R, self.v, self.w, self.a, self.ad], -1)
        self.vel = torch.cat([self.v, self.ad, self.w], -1)
        self.vel_inst = torch.cat([self.v_des, self.ad_des, self.w], -1)
        self.pi_true = torch.as_tensor(d["pi_true"], dtype=F32) if "pi_true" in d.files else None
        self._rb_ready = False

    @torch.no_grad()
    def prep_rb(self, rbm: RigidBody, chunk=8):
        """Rigid-body regressors over whole trajectories (no weights): Yq (exact), Phi_rb (measured, consistently
        filtered), Psi_rb (instruments)."""
        if self._rb_ready:
            return
        Yq, Phi, Psi = [], [], []
        for i in range(0, self.E, chunk):
            s = slice(i, i + chunk)
            R, w, a, ad = self.Rm[s], self.w[s], self.a[s], self.ad[s]
            Zw = torch.zeros_like(self.w[s]); Z0 = torch.zeros_like(self.acc_true[s])
            Yq.append(rbm.regressor(R, w, self.wdot_true[s], a, ad, self.acc_true[s][..., :3], self.acc_true[s][..., 3:]))
            Y0 = rbm.regressor(R, w, Zw, a, ad, Z0[..., :3], Z0[..., 3:])
            Ym = rbm.regressor(R, w, self.wdot_meas[s], a, ad, self.acc_meas[s][..., :3], self.acc_meas[s][..., 3:])
            Phi.append((Ym - Y0) + fir_t(Y0, self.gtot))
            adi = self.ad_des[s]
            Y0i = rbm.regressor(R, w, Zw, a, adi, Z0[..., :3], Z0[..., 3:])
            Yi = rbm.regressor(R, w, self.wdot_lag[s], a, adi, self.accd_F[s][..., :3], self.accd_F[s][..., 3:])
            Psi.append((Yi - Y0i) + fir_t(Y0i, self.gtot))
        self.Yq, self.Phi_rb, self.Psi_rb = torch.cat(Yq), torch.cat(Phi), torch.cat(Psi)
        self._rb_ready = True


@dataclass
class Norm:
    zm: torch.Tensor; zs: torch.Tensor; Hs: torch.Tensor; vs: torch.Tensor; pm: float; ps: float

    @staticmethod
    def fit(S: Split):
        z = S.zB.reshape(-1, 19)
        return Norm(z.mean(0), z.std(0) + 1e-4, S.H_true.reshape(-1, 5).std(0) + 1e-6, S.vel.reshape(-1, 8).std(0) + 1e-4,
                    float(S.payload.mean()), float(S.payload.std()))


@dataclass
class Cfg:
    variant: str = "main"            # main | noc (no encoder: k_bar constant)
    dc: int = 6
    steps: int = 1500
    batch: int = 12
    lr: float = 2e-3
    ts_choices: tuple = (0.5, 1.0, 2.0)
    tq: float = 0.5
    lam_tv: float = 0.02
    lam_adv: float = 0.5
    seed: int = 0
    n_tasks: int = 128
    # capacity (2026-11-30, the capacity sweep; used by the rbc variant only). The defaults are the sizes every earlier
    # checkpoint was trained with, so checkpoints without these keys load unchanged. Width only: 2 layers x window 13
    # (the 25-step receptive field, BURN_C) stay fixed.
    enc_d: int = 32                  # encoder width
    enc_heads: int = 2               # attention heads (enc_d must divide by it)
    rb_h: int = 64                   # rigid-body head hidden width


# ============================================================================ model
class MetaL(nn.Module):
    def __init__(self, cfg: Cfg, norm: Norm, Mbar, robot: RobotConfig):
        super().__init__()
        self.cfg, self.n, self.robot = cfg, norm, robot
        self.rbm = RigidBody(robot)
        self.use_c = cfg.variant != "noc"
        dc = cfg.dc if self.use_c else 0
        if self.use_c:
            self.enc = Encoder(19, dc=dc); self.adv = mlp(dc, 1, 32)
        self.g = mlp(max(dc, 1), NK, 64)
        nn.init.zeros_(self.g[-1].weight); nn.init.zeros_(self.g[-1].bias)
        self.theta_bar = nn.Parameter(torch.zeros(NTH))
        self.log_mu = nn.Parameter(torch.zeros(len(GROUPS7)))
        self.register_buffer("Mbar", torch.as_tensor(Mbar, dtype=F32))
        self.register_buffer("pi0", torch.as_tensor(self.rbm.pi_nominal(), dtype=F32))
        self.register_buffer("pis", torch.as_tensor(self.rbm.pi_scale(), dtype=F32))
        self.register_buffer("vp", torch.as_tensor(self.rbm.payload_direction(), dtype=F32))
        self.register_buffer("kn", torch.as_tensor(robot.k_nom, dtype=F32))
        self.register_buffer("Hs", norm.Hs); self.register_buffer("zm", norm.zm); self.register_buffer("zs", norm.zs)
        self.p_scale = robot.p_scale

    def latent(self, zB):
        return self.enc((zB - self.zm) / self.zs) if self.use_c else None

    def kbar(self, c, sh):
        x = c if c is not None else torch.ones(*sh, 1)
        return self.kn * nn.functional.softplus(self.g(x) + B0)

    def mu_vec(self):
        mu = torch.exp(self.log_mu)
        return torch.cat([mu[i].expand(b - a) for i, (a, b) in enumerate(GROUPS7.values())])

    def cols(self, Yr, Ydiss):
        """Regressor of theta (..., 5, 38)."""
        return torch.cat([Yr * self.pis, (Yr @ self.vp).unsqueeze(-1) * self.p_scale, Ydiss * self.kn], -1)

    def pi_tot(self, th):
        return self.pi0 + self.pis * th[..., :P] + self.vp * self.p_scale * th[..., P:P + 1]

    def k_tot(self, kb, th):
        return (kb + self.kn * th[:, None, P + 1:]).clamp_min(0.0)

    def total_mass(self, th):
        pi = self.pi_tot(th)
        return pi[..., 0] + pi[..., 4] + pi[..., 14]


def save_checkpoint(m: MetaL, path, hist=None):
    torch.save({"state": m.state_dict(), "cfg": m.cfg.__dict__, "norm": m.n.__dict__, "hist": hist or [],
                "robot": m.robot.__dict__}, path)


def load_checkpoint(path, robot: Optional[RobotConfig] = None) -> MetaL:
    """Loads package checkpoints and the frozen experiment checkpoints (which carry no robot config: pass it)."""
    ck = torch.load(path, weights_only=False, map_location="cpu")
    if robot is None:
        robot = RobotConfig(**ck["robot"]) if "robot" in ck else RobotConfig()
    m = MetaL(Cfg(**ck["cfg"]), Norm(**ck["norm"]), torch.zeros(5, 5), robot)
    m.load_state_dict(ck["state"]); m.eval()
    return m


# ============================================================================ projection (B11)
def sym6(v):
    xx, xy, xz, yy, yz, zz = v.unbind(-1)
    return torch.stack([torch.stack([xx, xy, xz], -1), torch.stack([xy, yy, yz], -1), torch.stack([xz, yz, zz], -1)], -2)


def _pseudo(m, h, I6):
    I = sym6(I6)
    Sig = 0.5 * torch.diagonal(I, dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3, dtype=I.dtype) - I
    top = torch.cat([Sig, h.unsqueeze(-1)], -1)
    bot = torch.cat([h.unsqueeze(-2), m[..., None, None]], -1)
    return torch.cat([top, bot], -2)


def _unpseudo(J):
    Sig, h, m = J[..., :3, :3], J[..., :3, 3], J[..., 3, 3]
    I = torch.diagonal(Sig, dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3, dtype=J.dtype) - Sig
    I6 = torch.stack([I[..., 0, 0], I[..., 0, 1], I[..., 0, 2], I[..., 1, 1], I[..., 1, 2], I[..., 2, 2]], -1)
    return m, h, I6


def project_pi(pi, eps=1e-6):
    """Physical consistency (Wensing, Kim & Slotine, RA-L 2018): pseudo-inertia of each link PSD, base mass > 0."""
    pi = pi.clone().double()
    pi[..., 0] = pi[..., 0].clamp_min(1e-3)
    for mi, hs, Is in ((4, slice(5, 8), slice(8, 14)), (14, slice(15, 18), slice(18, 24))):
        J = _pseudo(pi[..., mi], pi[..., hs], pi[..., Is])
        J = torch.nan_to_num(0.5 * (J + J.transpose(-1, -2)), nan=0.0, posinf=1e3, neginf=-1e3)
        ev, V = torch.linalg.eigh(J + 1e-12 * torch.eye(4, dtype=J.dtype))
        J = V @ torch.diag_embed(ev.clamp_min(eps)) @ V.transpose(-1, -2)
        m_, h_, I6 = _unpseudo(J)
        pi[..., mi], pi[..., hs], pi[..., Is] = m_, h_, I6
    return pi.float()


def bound_masses(m: MetaL, th):
    """Hard clip (v0.7.1): total-mass excess is removed through the payload, the payload is clipped to
    [0, payload_max], and anything left over is discarded. No other state is changed."""
    th = th.clone()
    lo, hi = m.robot.mass_bounds
    pi = m.pi_tot(th)
    mt = pi[..., 0] + pi[..., 4] + pi[..., 14]
    excess = mt - mt.clamp(lo, hi)
    p = (th[..., P] * m.p_scale - excess).clamp(0.0, m.robot.payload_max)
    th[..., P] = p / m.p_scale
    return th


def project_theta(m: MetaL, th):
    th = bound_masses(m, th)
    pi = project_pi(m.pi_tot(th))
    th = th.clone()
    th[..., :P] = (pi - m.pi0 - m.vp * m.p_scale * th[..., P:P + 1]) / m.pis
    return th


# ============================================================================ window solver (B8, B9)
def iv_solve(Phi, Psi, r, mu, Hs, n_ref=N_REF):
    """Row-normalized IV ridge with Bayesian scaling: theta = (Psi^T Phi / n_ref + diag mu)^-1 Psi^T r / n_ref."""
    Phi = Phi / Hs[:, None]; Psi = Psi / Hs[:, None]; r = r / Hs
    A = torch.einsum("bnik,bnil->bkl", Psi, Phi) / n_ref + torch.diag_embed(mu.expand(Phi.shape[0], -1))
    b = torch.einsum("bnik,bni->bk", Psi, r) / n_ref
    return torch.linalg.solve(A, b)


def relevance(acc_m, accd):
    """Per row group: r = <a_meas, a_d> / (|a_meas| |a_d|) over the window. (B, n, 5) -> dict of (B,)."""
    return {g: (acc_m[..., sl] * accd[..., sl]).sum((1, 2)) /
            torch.sqrt((acc_m[..., sl] ** 2).sum((1, 2)) * (accd[..., sl] ** 2).sum((1, 2)) + 1e-12)
            for g, sl in ROWGROUPS.items()}


def switch_instruments(Phi, Psi, rel, r_min=R_MIN):
    """Rows of a group with weak instruments use their own regressor (plain LS)."""
    Psi = Psi.clone()
    for g, sl in ROWGROUPS.items():
        weak = (rel[g] < r_min)[:, None, None, None]
        Psi[:, :, sl] = torch.where(weak, Phi[:, :, sl], Psi[:, :, sl])
    return Psi


def stretch_terms(m: MetaL, S: Split, e, idx, g, need_support=True):
    sel = lambda X: X[e[:, None], idx]
    S.prep_rb(m.rbm)
    zB = sel(S.zB); Rm = sel(S.Rm); v = sel(S.v); ad = sel(S.ad)
    c = m.latent(zB)
    kb = m.kbar(c, zB.shape[:-1])
    eps = m.robot.eps_fric
    out = dict(c=c, kb=kb, Yq=sel(S.Yq), acc_t=sel(S.acc_true), H=sel(S.H_true))
    out["Yd"] = Yd(Rm, v, ad, eps)
    if need_support:
        out["Phi_rb"], out["Psi_rb"] = sel(S.Phi_rb), sel(S.Psi_rb)
        Ydi = Yd(Rm, sel(S.v_des), sel(S.ad_des), eps)
        out["Yd_F"], out["Yd_iF"] = fir_t(out["Yd"], g), fir_t(Ydi, g)
        out["Hk_F"] = fir_t((out["Yd"] @ kb.unsqueeze(-1)).squeeze(-1), g)
        out["acc_m"], out["Hm"] = sel(S.acc_meas), sel(S.H_meas)
        out["accd"] = S.accd_F[e[:, None], idx]
    return out


def adapt(m: MetaL, T, sup, iv=True, mu=None, theta_bar=None, switch=True):
    tb = m.theta_bar if theta_bar is None else theta_bar
    Phi = m.cols(T["Phi_rb"][:, sup], T["Yd_F"][:, sup])
    Psi = m.cols(T["Psi_rb"][:, sup], T["Yd_iF"][:, sup]) if iv else Phi
    if iv and switch:
        Psi = switch_instruments(Phi, Psi, relevance(T["acc_m"][:, sup], T["accd"][:, sup]))
    prior = (T["Phi_rb"][:, sup] @ m.pi0) - (T["acc_m"][:, sup] @ m.Mbar.T) + T["Hk_F"][:, sup] + Phi @ tb
    return tb + iv_solve(Phi, Psi, T["Hm"][:, sup] - prior, m.mu_vec() if mu is None else mu, m.Hs)


def predict(m: MetaL, T, th, q, Yq=None, acc=None):
    Yq = T["Yq"][:, q] if Yq is None else Yq[:, q]
    acc = T["acc_t"][:, q] if acc is None else acc[:, q]
    pi = m.pi_tot(th)
    k = m.k_tot(T["kb"][:, q], th)
    return (torch.einsum("btik,bk->bti", Yq, pi) - acc @ m.Mbar.T
            + torch.einsum("btik,btk->bti", T["Yd"][:, q], k))


# ============================================================================ meta-training (Fig. 3)
def train(m: MetaL, S: Split, cfg: Cfg, log=print):
    gen = torch.Generator().manual_seed(cfg.seed); torch.manual_seed(cfg.seed)
    params = [p for n_, p in m.named_parameters() if not n_.startswith("adv")]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    opt_adv = torch.optim.Adam(m.adv.parameters(), lr=cfg.lr) if m.use_c else None
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps)
    g = S.gtot; pre = BURN_C + 48; hist = []
    for it in range(cfg.steps):
        Ts = cfg.ts_choices[int(torch.randint(0, len(cfg.ts_choices), (1,), generator=gen))]
        ns, nq = int(Ts / S.dt), int(cfg.tq / S.dt)
        L = pre + ns + nq
        e = torch.randint(0, S.E, (cfg.batch,), generator=gen)
        t0 = torch.randint(100, S.T - L - 2, (cfg.batch,), generator=gen)
        idx = t0[:, None] + torch.arange(L)[None]
        sup, qry = slice(pre, pre + ns), slice(pre + ns, L)
        T = stretch_terms(m, S, e, idx, g)
        th = adapt(m, T, sup)
        loss = (((predict(m, T, th, qry) - T["H"][:, qry]) / m.Hs) ** 2).mean()
        total = loss
        if m.use_c:
            c = T["c"][:, BURN_C:]
            pay = ((S.payload[e] - m.n.pm) / m.n.ps)[:, None, None].expand(-1, c.shape[1], 1)
            total = total + cfg.lam_tv * (c[:, 1:] - c[:, :-1]).abs().mean()
            total = total + ((m.adv(GradRev.apply(c, cfg.lam_adv)) - pay) ** 2).mean()
        opt.zero_grad()
        if opt_adv: opt_adv.zero_grad()
        total.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); sched.step()
        if opt_adv: opt_adv.step()
        hist.append(float(loss.detach()))
        if (it + 1) % 100 == 0:
            mu = dict(zip(GROUPS7, torch.exp(m.log_mu.detach()).numpy().round(3).tolist()))
            log(f"  [{cfg.variant}] it {it + 1} loss {np.mean(hist[-100:]):.4f} mu {mu} "
                f"p_bar {float(m.theta_bar[P]) * m.p_scale:.3f} kg")
    return hist
