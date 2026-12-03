"""Meta-L's identified parameters -> the attitude loop.

The learned residual covers the five model rows chi = [x, y, z, a1, a2]; the base moments (rows 3:6) are handled by the
attitude loop's own inverse dynamics, which the deployed controller computes from a nominal model (URDF masses + a
fixed payload guess, cfg.att_payload_guess). Meta-L already identifies the rigid-body parameters pi (27 numbers,
MetaL/rb.py): base mass and first moment; link 1 and link 2 (+ payload) mass, first moment and inertia about their
joints in link frames. This module writes pi-hat into a one-drone MuJoCo copy, so MuJoCo computes the three base-moment
rows of the identified multibody exactly. pi has no base rotational inertia (the five rows cannot observe it): that
part stays the URDF value.

    pi_to_bodies / bodies_to_pi   the conversion and its inverse (round trip is exact for physically consistent pi)
    AttitudeModel                 one-drone copy: set(...) nominal masses, set_pi(pi) identified parameters, row(x, alpha)
    AttitudeBank                  per-drone attitude models behind the Runtime's attitude_id(x_att, alpha) interface
    PiGate                        when to trust pi-hat: low-pass, and fall back to the nominal model while pi-hat moves
"""
from __future__ import annotations

from typing import List, Optional

import mujoco
import numpy as np
import torch

from MetaL.config import RobotConfig

D64 = torch.float64
PAY_MIN = 1e-4


def _sym(v6):
    xx, xy, xz, yy, yz, zz = v6
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], float)


def _shift(m, c):
    """Parallel-axis term: inertia about a point minus inertia about the CoM, for mass m at offset c."""
    c = np.asarray(c, float)
    return m * (c @ c * np.eye(3) - np.outer(c, c))


def pi_to_bodies(pi) -> dict:
    """pi (27) -> {'base': (m, com), 'l1' / 'l2': (m, com, iquat, principal inertia)} in MuJoCo body frames.
    Link bodies have their origin at the joint, so pi's 'about the joint point, link frame' maps directly."""
    pi = np.asarray(pi, float)
    out = {}
    mb = max(pi[0], 1e-3)
    out["base"] = (mb, pi[1:4] / mb)
    for name, i0 in (("l1", 4), ("l2", 14)):
        m = max(pi[i0], PAY_MIN)
        c = pi[i0 + 1:i0 + 4] / m
        Ic = _sym(pi[i0 + 4:i0 + 10]) - _shift(m, c)
        Ic = 0.5 * (Ic + Ic.T)
        lam, V = np.linalg.eigh(Ic)
        lam = np.maximum(lam, 1e-9)
        if np.linalg.det(V) < 0:
            V[:, 0] = -V[:, 0]
        q = np.zeros(4); mujoco.mju_mat2Quat(q, V.flatten())
        out[name] = (m, c, q, lam)
    return out


def bodies_to_pi(m: mujoco.MjModel, b_base: int, b_l1: int, b_l2: int, b_pay: int) -> np.ndarray:
    """Inverse map (payload body lumped into link 2 at its frame origin); wind = 0. For the round-trip test."""
    pi = np.zeros(27)
    pi[0] = m.body_mass[b_base]; pi[1:4] = m.body_mass[b_base] * m.body_ipos[b_base]
    for b, i0, extra in ((b_l1, 4, None), (b_l2, 14, b_pay)):
        mass = m.body_mass[b]; c = m.body_ipos[b].copy()
        R = np.zeros(9); mujoco.mju_quat2Mat(R, m.body_iquat[b]); R = R.reshape(3, 3)
        I = R @ np.diag(m.body_inertia[b]) @ R.T + _shift(mass, c)
        h = mass * c
        if extra is not None:
            mp, pe = m.body_mass[extra], m.body_pos[extra]
            mass += mp; h = h + mp * pe; I = I + _shift(mp, pe)
        pi[i0] = mass; pi[i0 + 1:i0 + 4] = h
        pi[i0 + 4:i0 + 10] = [I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2]]
    return pi


Y_ODD = [2, 6, 16, 9, 12, 19, 22]          # pi entries that flip sign under the mirror y -> -y: h_y (base, link 1, link 2)
#                                            and the products of inertia I_xy, I_yz (links 1 and 2)


def symmetrize_pi(pi) -> np.ndarray:
    """Average pi with its mirror image about the arm plane (x-z). The robot is left-right symmetric by design (URDF),
    and the 2R arm moves in that plane, so the five model rows barely observe the y-couplings; pi-hat picks up spurious
    lateral offsets there, which become roll moments. The average of two physically consistent bodies is physically
    consistent (the pseudo-inertia is linear in pi), so this projection never leaves the feasible set."""
    pi = np.asarray(pi, float).copy()
    pi[Y_ODD] = 0.0
    return pi


class AttitudeModel:
    """Coupled inverse dynamics of one drone for the attitude loop: tau_base = M[3:6, 3:6] alpha + bias[3:6] at the
    measured state (the deployed controller's convention). set(...) = nominal masses + a payload guess (the
    deployed controller); set_pi(pi) = Meta-L's identified parameters."""

    FIELDS = ("body_mass", "body_ipos", "body_iquat", "body_inertia")

    def __init__(self, cfg: RobotConfig):
        from mj_drone import MuJoCoDrones
        self.cfg = cfg
        self.one = MuJoCoDrones(cfg, 1, floor=False)
        o = self.one
        self.ids = (o.b_base[0], o.b_l1[0], o.b_l2[0], o.b_pay[0])
        # MuJoCo marks bodies whose inertial frame coincides with the body frame at compile time and then skips
        # body_ipos / body_iquat; set_pi writes both at runtime, so force the general path on these bodies.
        for b in self.ids:
            o.m.body_sameframe[b] = 0
            if hasattr(o.m, "body_simple"):
                o.m.body_simple[b] = 0
        if hasattr(o.m, "dof_simplenum"):
            o.m.dof_simplenum[:] = 0
        self.nom = {f: getattr(o.m, f)[list(self.ids)].copy() for f in self.FIELDS}
        self.d = mujoco.MjData(o.m)
        self.M = np.zeros((o.m.nv, o.m.nv)); self.key = None; self.source = "nominal"
        self.set(cfg.base_mass, cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess)

    def _restore(self):
        for f in self.FIELDS:
            getattr(self.one.m, f)[list(self.ids)] = self.nom[f]

    def set(self, base_mass, m1, m2, payload):
        key = ("nom", round(base_mass, 4), round(m1, 4), round(m2, 4), round(payload, 4))
        if key != self.key:
            self._restore()
            self.one.set_masses([0], base_mass, m1, m2)
            self.one.m.body_mass[self.ids[3]] = max(payload, PAY_MIN)
            self.key = key; self.source = "nominal"

    def set_pi(self, pi, base_inertia=None):
        """Write identified parameters. base_inertia (3,): the base's principal inertia, not in pi (URDF by default)."""
        pi = np.asarray(pi, float)
        key = ("pi",) + tuple(np.round(pi[:24], 7))
        if key == self.key:
            return
        b = pi_to_bodies(pi); m = self.one.m
        ib, i1, i2, ip = self.ids
        m.body_mass[ib], m.body_ipos[ib] = b["base"]
        m.body_iquat[ib] = [1, 0, 0, 0]
        m.body_inertia[ib] = self.cfg.base_inertia if base_inertia is None else base_inertia
        for bid, (mass, c, q, lam) in ((i1, b["l1"]), (i2, b["l2"])):
            m.body_mass[bid], m.body_ipos[bid], m.body_iquat[bid], m.body_inertia[bid] = mass, c, q, lam
        m.body_mass[ip] = 1e-9; m.body_inertia[ip] = 1e-12             # payload is lumped into link 2
        self.key = key; self.source = "pi-hat"

    def row(self, x: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        m, d, M = self.one.m, self.d, self.M
        from mj_drone import full_inertia
        d.qpos[0:3] = x[0:3]; d.qpos[3:7] = x[6:10] / np.linalg.norm(x[6:10]); d.qpos[7:9] = x[13:15]
        d.qvel[0:3] = x[3:6]; d.qvel[3:6] = x[10:13]; d.qvel[6:8] = x[15:17]
        mujoco.mj_forward(m, d); full_inertia(m, d, M)
        return M[3:6, 3:6] @ alpha + d.qfrc_bias[3:6]

    def inverse(self, qpos, qvel, qacc) -> np.ndarray:
        """Full inverse dynamics (all 8 rows) at a state and generalised acceleration: for the open-loop checks."""
        m, d = self.one.m, self.d
        d.qpos[:] = qpos; d.qvel[:] = qvel; d.qacc[:] = qacc
        mujoco.mj_inverse(m, d)
        return d.qfrc_inverse.copy()

    def fn(self):
        def f(x_att, alpha):
            x = x_att.detach().double().numpy(); a = alpha.detach().double().numpy()
            return torch.as_tensor(np.stack([self.row(x[i], a[i]) for i in range(x.shape[0])]), dtype=D64)
        return f


def _metal_ff_base():
    from flight import MetaLv2FF
    return MetaLv2FF


class MetaLPiFF(_metal_ff_base()):
    """Meta-L v2 with the identical feed-forward; additionally exposes pi-hat after every adaptation (n_adapt counts
    the full support windows), so its drone's attitude loop can use it."""
    name = "metal_pi"

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.n_adapt, self.pi_hat = 0, None

    def observe(self, k, d):
        super().observe(k, d)
        if len(self.buf["v"]) >= self.L and k % self.every == 0:
            self.n_adapt += 1

    def _log_mass(self):
        super()._log_mass()
        self.pi_hat = self.m.pi_tot(self.th.float())[0].double().numpy()


def payload_part(pi_hat, pi_nominal) -> np.ndarray:
    """Default: only link 2 (+ payload) from pi-hat; base and link 1 from the (possibly updated) URDF.
    Why: in a 80 s live flight with wind gusts and repeated pick / drop, the full pi-hat drone degraded after ~40 s
    (RMSE 29.6 cm in 40-80 s vs 10.6 for Meta-L with the nominal attitude model): its base / link-1 estimates drifted in
    its own closed loop (base mass 1.9 vs 2.2 kg, traded against link 2) while the moments stayed right. With link 2 +
    payload only: 5.1 cm. The payload is what changes; the URDF already knows the rest."""
    pi_nominal = np.asarray(pi_nominal, float)
    return np.concatenate([pi_nominal[:14], np.asarray(pi_hat, float)[14:]])


class PiAttitude:
    """The pi-hat drone's attitude model, kept in sync with its MetaLPiFF: call update(ff) after every control tick."""

    def __init__(self, cfg: RobotConfig, rbm, gate: "PiGate" = None, use="payload"):
        self.cfg, self.rbm, self.use = cfg, rbm, use
        self.model = AttitudeModel(cfg); self.gate = gate or PiGate(); self.n_seen = -1
        self.masses = (cfg.base_mass, cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess)

    def pi_nominal(self):
        bm, m1, m2, pay = self.masses
        return self.rbm.pi_task(bm, m1, m2, pay, [0, 0, 0], self.cfg.base_com_body)

    def base_inertia(self):
        return np.asarray(self.cfg.base_inertia) * self.masses[0] / self.cfg.base_mass

    def reset(self):
        self.gate.reset(self.pi_nominal()); self.n_seen = -1
        self.model.set_pi(self.gate.update(None, self.pi_nominal(), False), self.base_inertia())

    def update(self, ff: "MetaLPiFF", force=False):
        if force or ff.n_adapt != self.n_seen:
            self.n_seen = ff.n_adapt
            ph = None if ff.pi_hat is None else symmetrize_pi(ff.pi_hat)
            if ph is not None and self.use == "payload":          # only link 2 (+ payload) from pi-hat
                ph = payload_part(ph, self.pi_nominal())
            self.model.set_pi(self.gate.update(ph, self.pi_nominal(), full_window=ff.n_adapt > 0), self.base_inertia())


class AttitudeBank:
    """attitude_id for B drones where some drones have their own model (row i -> models[i])."""

    def __init__(self, models: List[AttitudeModel]):
        self.models = models

    def fn(self):
        def f(x_att, alpha):
            x = x_att.detach().double().numpy(); a = alpha.detach().double().numpy()
            return torch.as_tensor(np.stack([self.models[i].row(x[i], a[i]) for i in range(x.shape[0])]), dtype=D64)
        return f


class PiGate:
    """Which parameters the attitude model of the pi-hat drone uses.

    Default (decided by ablation on dev seeds 100-102, transient pick 1.2 kg at 6 s, drop at 12 s; RMSE of the
    pi-hat drone, plain Meta-L 16.1 cm): pi-hat as soon as the first support window is full, the nominal parameters
    before that.  Variants kept for the record:
      * fallback  - nominal while the identified mass moves faster than rate_kg_s, until still for settle_s:  11.8 cm
      * low-pass  - first-order filter, time constant tau_s = 0.3 s:                                         8.8 cm
      * raw       - (default) no filter, no fallback:                                                         8.4 cm
    Expected: pi-hat is wrong for ~1 s after a change (benchmark streaming), but here its mid-change values already
    point the right way, and holding them back only delays the correction.
    Blending happens on pi itself: a convex combination of physically consistent parameters is physically consistent
    (the pseudo-inertia is linear in pi), so every intermediate model is a valid rigid body."""

    def __init__(self, tau_s=0.0, rate_kg_s=np.inf, settle_s=0.0, dt_update=0.1):
        self.tau_s, self.rate, self.settle_s, self.dt = tau_s, rate_kg_s, settle_s, dt_update
        self.reset()

    def reset(self, pi_nominal: Optional[np.ndarray] = None):
        self.pi = None if pi_nominal is None else np.asarray(pi_nominal, float).copy()
        self.m_prev = None; self.still_for = 0.0; self.trusted = False; self.n = 0

    def update(self, pi_hat: Optional[np.ndarray], pi_nominal: np.ndarray, full_window: bool) -> np.ndarray:
        pi_nominal = np.asarray(pi_nominal, float)
        if self.pi is None:
            self.pi = pi_nominal.copy()
        target = pi_nominal
        if pi_hat is not None and full_window:
            pi_hat = np.asarray(pi_hat, float)
            m = pi_hat[0] + pi_hat[4] + pi_hat[14]
            moving = self.m_prev is not None and np.isfinite(self.rate) and abs(m - self.m_prev) / self.dt > self.rate
            self.m_prev = m
            self.still_for = 0.0 if moving else self.still_for + self.dt
            self.trusted = self.still_for >= self.settle_s
            if self.trusted:
                target = pi_hat
        else:
            self.trusted = False
        beta = 1.0 if self.tau_s <= 0 else 1.0 - np.exp(-self.dt / self.tau_s)
        self.pi = self.pi + beta * (target - self.pi)
        self.n += 1
        return self.pi
