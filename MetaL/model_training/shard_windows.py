"""The data path shared by training, validation and testing on the SHARDED datasets (datasets/drone_30k_pickdrop):
shards -> fixed-length windows -> the window loss. Extracted unchanged from train_model_v1_sharded.py / train_model_v2.py
(2026-11-22) so the three stages use one copy.

Why windows. Loading a whole split and precomputing the rigid-body regressors for every sample (Split.prep_rb) needs
~12 GB per 1,000-drone x 60 s shard. A step only ever uses windows of pre + Ts + Tq <= 3.22 s, so windows are cut out
and the regressors computed on the windows alone. Exact: everything filtered (fir_t, 48-tap causal) is used only from
index PRE on, where a window's filter output equals the full trajectory's (train_model_v1_sharded.py --selftest checks it).
  * KEEP list (keep_episodes_tilt60_err2m.json): drones that tilted > 60 deg or drifted > 2 m are left out
  * windows whose support + query span a pick or a drop are re-drawn (adaptation assumes one payload per window)
  * rbc=True (model v2 and later): the encoder input is the 27-wide one (z_rbc) and adaptation uses adapt_rbc
"""
import os

import numpy as np
import torch

from MetaL.model import BURN_C, Cfg, Norm, Split, adapt, predict, stretch_terms
from MetaL.model_rbc import adapt_rbc, z_rbc

KEYS = Split.KEYS
PRE = BURN_C + 48
LMAX = PRE + int(max(Cfg.ts_choices) / 0.01) + int(Cfg.tq / 0.01)


class Win(Split):
    """A Split made of cut-out windows (E = windows, T = their length): what stretch_terms / prep_rb need, nothing more."""

    def __init__(self, arrs, payload, Mbar, gtot, dt):
        for k in KEYS:
            setattr(self, k, arrs[k])
        self.Rm = self.R.view(*self.R.shape[:-1], 3, 3)
        self.payload = payload                                  # (E, T): payload at each sample
        self.Mbar, self.gtot, self.dt = Mbar, gtot, dt
        self.E, self.T = self.v.shape[:2]
        self.zB = torch.cat([self.R, self.v, self.w, self.a, self.ad], -1)
        self.vel = torch.cat([self.v, self.ad, self.w], -1)
        self.vel_inst = torch.cat([self.v_des, self.ad_des, self.w], -1)
        self.pi_true, self._rb_ready = None, False


class WinR(Win):
    """A window set whose encoder input is the rbc one (27) when rbc=True."""

    def __init__(self, arrs, payload, Mbar, gtot, dt, rbc=True):
        super().__init__(arrs, payload, Mbar, gtot, dt)
        if rbc:
            self.zB = z_rbc(self.zB, self.uprev, self.acc_meas)


class Shard:
    def __init__(self, path, keep):
        z = np.load(path)
        self.a = {k: torch.from_numpy(np.ascontiguousarray(z[k], dtype=np.float32)) for k in KEYS}
        p = np.load(path.replace(".npz", "_payload.npz"))
        self.pay = torch.from_numpy(p["payload_t"].astype(np.float32))
        self.keep = np.asarray(keep, dtype=np.int64)
        self.T = self.a["v"].shape[1]
        self.name = os.path.basename(path)


def cut(shards, picks, L):
    """picks = [(shard_idx, episode, t0)] -> Win arrays of length L."""
    arrs = {k: torch.stack([shards[s].a[k][e, t0:t0 + L] for s, e, t0 in picks]) for k in KEYS}
    pay = torch.stack([shards[s].pay[e, t0:t0 + L] for s, e, t0 in picks])
    return arrs, pay


def draw(shards, rng, n, L, pre):
    """n windows of length L: kept episodes only, one payload over support + query."""
    picks = []
    while len(picks) < n:
        s = int(rng.integers(len(shards))); sh = shards[s]
        e = int(sh.keep[rng.integers(len(sh.keep))]); t0 = int(rng.integers(100, sh.T - L - 2))
        seg = sh.pay[e, t0 + pre:t0 + L]
        if float(seg.max() - seg.min()) == 0.0:
            picks.append((s, e, t0))
    return picks


def fixed_windows(paths, keep, n_per, seed, Mbar, gtot, dt):
    """Fixed (seeded) evaluation windows, n_per from each shard: Ts = 1.0 s support, Tq = 0.5 s query.
    Used by validation (val shards, seed 1234: the windows every training run has scored) and testing (test_id shards)."""
    rng = np.random.default_rng(seed); arrs, pays = [], []
    L = PRE + 100 + 50
    for p in paths:
        sh = Shard(p, keep[os.path.basename(p)])
        a, pay = cut([sh], draw([sh], rng, n_per, L, PRE), L); arrs.append(a); pays.append(pay)
        del sh
    return Win({k: torch.cat([a[k] for a in arrs]) for k in KEYS}, torch.cat(pays), Mbar, gtot, dt)


def window_loss(m, W, Ts, tq, rbc=False):
    """Adapt on the support, predict the query: returns (terms, prediction error (E, nq, 5))."""
    ns, nq = int(Ts / W.dt), int(tq / W.dt); L = PRE + ns + nq
    e = torch.arange(W.E); idx = torch.arange(L)[None].expand(W.E, -1)
    sup, qry = slice(PRE, PRE + ns), slice(PRE + ns, L)
    T = stretch_terms(m, W, e, idx, W.gtot)
    th = adapt_rbc(m, T, sup) if rbc else adapt(m, T, sup)
    return T, predict(m, T, th, qry) - T["H"][:, qry]


@torch.no_grad()
def score(m, W, rbc=False, chunk=100):
    """Normalised loss (as training: MSE / label std per row) and RMSE per row (N, N, N, N m, N m) on fixed windows."""
    tot, sq, n = 0.0, torch.zeros(5), 0
    for i in range(0, W.E, chunk):
        sl = slice(i, min(i + chunk, W.E))
        sub = WinR({k: getattr(W, k)[sl] for k in KEYS}, W.payload[sl], W.Mbar, W.gtot, W.dt, rbc=rbc)
        _, err = window_loss(m, sub, 1.0, 0.5, rbc)
        tot += float(((err / m.Hs) ** 2).mean()) * err.shape[0]; sq += (err ** 2).mean((0, 1)) * err.shape[0]
        n += err.shape[0]
    return tot / n, (sq / n).sqrt().numpy()


def fit_norm(shards):
    """As Norm.fit, on the kept episodes of the loaded shards (payload stats over time, as the adversary sees it)."""
    zs, Hs, vs, ps = [], [], [], []
    for sh in shards:
        e = torch.as_tensor(sh.keep)
        a = {k: sh.a[k][e] for k in ("R", "v", "w", "a", "ad", "H_true")}
        zs.append(torch.cat([a["R"], a["v"], a["w"], a["a"], a["ad"]], -1).reshape(-1, 19)[::7])
        Hs.append(a["H_true"].reshape(-1, 5)[::7]); vs.append(torch.cat([a["v"], a["ad"], a["w"]], -1).reshape(-1, 8)[::7])
        ps.append(sh.pay[e].reshape(-1)[::7])
    z, H, v, p = torch.cat(zs), torch.cat(Hs), torch.cat(vs), torch.cat(ps)
    return Norm(z.mean(0), z.std(0) + 1e-4, H.std(0) + 1e-6, v.std(0) + 1e-4, float(p.mean()), float(p.std()))


def fit_norm_rbc(shards):
    """fit_norm with the 27-wide encoder input (model v2 and later)."""
    base = fit_norm(shards)
    zs = []
    for sh in shards:
        e = torch.as_tensor(sh.keep)
        a = {k: sh.a[k][e] for k in ("R", "v", "w", "a", "ad", "uprev", "acc_meas")}
        zB = torch.cat([a["R"], a["v"], a["w"], a["a"], a["ad"]], -1)
        zs.append(z_rbc(zB, a["uprev"], a["acc_meas"]).reshape(-1, 27)[::7])
    z = torch.cat(zs)
    return Norm(z.mean(0), z.std(0) + 1e-4, base.Hs, base.vs, base.pm, base.ps)
