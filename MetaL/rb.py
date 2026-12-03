"""Rigid-body regressor Y_rb of the five model rows chi = [x, y, z, a1, a2] (block B2 of the architecture page).

    tau_rows = Y_rb(R, w, wdot, a, adot, p_ddot, a_ddot) @ pi           (exactly linear in pi)

pi (27) = [ m_b, h_b(3),                       base: mass, first moment (body frame)
            m_1, h_1(3), I_1(xx,xy,xz,yy,yz,zz) link 1 about the joint-1 point, link frame
            m_2, h_2(3), I_2(6)                 link 2 (+ payload) about the elbow, link frame
            F_wind(3) ]                         constant world-frame force (enters with a minus sign)
Attitude (R, w, wdot) is an exogenous input. Code ported from experiments/meta_v05/rb_v05.py (same operations, so
results are bit-identical for the oracle configuration).
"""
from __future__ import annotations

import numpy as np
import torch

from .config import RobotConfig

P = 27
IDX = {"mb": 0, "hb": slice(1, 4), "m1": 4, "h1": slice(5, 8), "I1": slice(8, 14), "m2": 14, "h2": slice(15, 18),
       "I2": slice(18, 24), "wind": slice(24, 27)}
G_W = torch.tensor([0.0, 0.0, -9.81])


def Ry(a):
    c, s = torch.cos(a), torch.sin(a)
    z, o = torch.zeros_like(a), torch.ones_like(a)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def mv(M, v):
    return (M @ v.unsqueeze(-1)).squeeze(-1)


def _skew(v):
    z = torch.zeros_like(v[..., 0])
    return torch.stack([torch.stack([z, -v[..., 2], v[..., 1]], -1), torch.stack([v[..., 2], z, -v[..., 0]], -1),
                        torch.stack([-v[..., 1], v[..., 0], z], -1)], -2)


def _cross(a, b):
    return torch.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                        a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], -1)


def _bilin(u, v):
    """Coefficients of u^T I v with respect to (xx, xy, xz, yy, yz, zz)."""
    return torch.stack([u[..., 0] * v[..., 0], u[..., 0] * v[..., 1] + u[..., 1] * v[..., 0],
                        u[..., 0] * v[..., 2] + u[..., 2] * v[..., 0], u[..., 1] * v[..., 1],
                        u[..., 1] * v[..., 2] + u[..., 2] * v[..., 1], u[..., 2] * v[..., 2]], -1)


class RigidBody:
    """Regressor and nominal parameters for one robot configuration."""

    def __init__(self, cfg: RobotConfig):
        self.cfg = cfg
        if abs(cfg.joint_axis_body[1]) != 1.0 or cfg.joint_axis_body[0] != 0.0 or cfg.joint_axis_body[2] != 0.0:
            raise NotImplementedError("Y_rb assumes both joints rotate about body y (Ry); see config.py")
        self.g_w = torch.tensor([0.0, 0.0, -cfg.gravity])

    # ------------------------------------------------------------------ regressor
    def regressor(self, R, w, wd, a, ad, pdd, add):
        """Y_rb (..., 5, 27). Inputs: R (...,3,3) body->world, w, wd (...,3) body, a, ad, add (...,2), pdd (...,3) world."""
        cfg = self.cfg
        dt = R.dtype; sh = w.shape[:-1]
        ey = torch.tensor(cfg.joint_axis_body, dtype=dt).expand(w.shape)
        rm = torch.tensor(cfg.arm_mount_body, dtype=dt).expand(w.shape)
        l1 = cfg.link1_length
        RT = R.transpose(-1, -2)
        gB = mv(RT, self.g_w.to(dt).expand(w.shape)); pB = mv(RT, pdd)
        acc_pt = lambda r, rd, rdd: pB + _cross(wd, r) + _cross(w, _cross(w, r)) + 2 * _cross(w, rd) + rdd
        Q1, Q2 = Ry(a[..., 0]), Ry(a[..., 0] + a[..., 1])
        ao1 = acc_pt(rm, torch.zeros_like(rm), torch.zeros_like(rm))
        W1 = w + ey * ad[..., :1]; A1 = wd + ey * add[..., :1] + _cross(w, ey * ad[..., :1])
        rho1 = mv(Q1, torch.tensor([0.0, 0.0, -l1], dtype=dt).expand(w.shape)); t1 = _cross(ey, rho1)
        red = t1 * ad[..., :1]; redd = t1 * add[..., :1] + _cross(ey, t1) * ad[..., :1] ** 2
        ao2 = acc_pt(rm + rho1, red, redd)
        s12 = ad[..., :1] + ad[..., 1:2]
        W2 = w + ey * s12; A2 = wd + ey * (add[..., :1] + add[..., 1:2]) + _cross(w, ey * s12)
        Mb_ = _skew(wd) + _skew(w) @ _skew(w)
        M1 = _skew(A1) + _skew(W1) @ _skew(W1)
        M2 = _skew(A2) + _skew(W2) @ _skew(W2)
        Y = torch.zeros(*sh, 5, P, dtype=dt)
        Y[..., :3, 0] = mv(R, pB - gB)
        Y[..., :3, 1:4] = R @ Mb_
        Y[..., :3, 4] = mv(R, ao1 - gB)
        Y[..., :3, 5:8] = R @ M1 @ Q1
        Y[..., :3, 14] = mv(R, ao2 - gB)
        Y[..., :3, 15:18] = R @ M2 @ Q2
        Y[..., :3, 24:27] = -torch.eye(3, dtype=dt).expand(*sh, 3, 3)

        def Ncoef(Q, A, W, ao):
            QT = Q.transpose(-1, -2)
            cI = _bilin(mv(QT, ey), mv(QT, A)) + _bilin(mv(QT, _cross(ey, W)), mv(QT, W))
            ch = mv(QT, _cross(ao - gB, ey))
            return cI, ch
        cI1, ch1 = Ncoef(Q1, A1, W1, ao1)
        cI2, ch2 = Ncoef(Q2, A2, W2, ao2)
        ch2_t1 = mv((M2 @ Q2).transpose(-1, -2), t1)
        Y[..., 3, 5:8] = ch1; Y[..., 3, 8:14] = cI1
        Y[..., 3, 14] = (t1 * (ao2 - gB)).sum(-1)
        Y[..., 3, 15:18] = ch2 + ch2_t1; Y[..., 3, 18:24] = cI2
        Y[..., 4, 15:18] = ch2; Y[..., 4, 18:24] = cI2
        return Y

    # ------------------------------------------------------------------ parameters
    def pi_from(self, base_mass, base_com, m1, c1, I1c, m2, c2, I2c, payload, wind):
        """Standard parameters from masses, CoM positions (link frame, about the joint point) and CoM inertias."""
        def shift(I, m, c):
            c = np.asarray(c, float)
            return I + m * (c @ c * np.eye(3) - np.outer(c, c))
        pe = np.array([0.0, 0.0, -self.cfg.link2_length])
        I1 = shift(np.asarray(I1c, float), m1, c1)
        I2 = shift(np.asarray(I2c, float), m2, c2) + shift(np.zeros((3, 3)), payload, pe)
        v6 = lambda I: [I[0, 0], I[0, 1], I[0, 2], I[1, 1], I[1, 2], I[2, 2]]
        return np.array([base_mass, *(base_mass * np.asarray(base_com)), m1, *(m1 * np.asarray(c1)), *v6(I1),
                         m2 + payload, *(m2 * np.asarray(c2) + payload * pe), *v6(I2), *np.asarray(wind)])

    def link_inertia(self, m, length):
        r = self.cfg.link_radius
        return np.diag([m * length ** 2 / 12, m * length ** 2 / 12, 0.5 * m * r ** 2])

    def link_params(self, i, m):
        """CoM (link frame, about the joint point) and CoM inertia of link i (1 or 2) at mass m."""
        c = self.cfg
        vec, I6, m_nom = ((c.link1_com_vec, c.link1_inertia_com, c.link1_mass) if i == 1 else
                          (c.link2_com_vec, c.link2_inertia_com, c.link2_mass))
        if vec is None:
            com, length = (c.link1_com, c.link1_length) if i == 1 else (c.link2_com, c.link2_length)
            return [0, 0, -com], self.link_inertia(m, length)
        xx, xy, xz, yy, yz, zz = I6
        return list(vec), np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]) * (m / m_nom)

    def pi_task(self, base_mass, m1, m2, payload, wind, base_com=(0.0, 0.0, 0.0)):
        c1, I1 = self.link_params(1, m1)
        c2, I2 = self.link_params(2, m2)
        return self.pi_from(base_mass, base_com, m1, c1, I1, m2, c2, I2, payload, wind)

    def pi_nominal(self):
        c = self.cfg
        return self.pi_task(c.base_mass, c.link1_mass, c.link2_mass, 0.0, [0, 0, 0], c.base_com_body)

    def pi_scale(self):
        s = self.cfg.pi_scale
        return np.array([s["mass"]] + [s["first_moment"]] * 3 + [s["mass"]] + [s["first_moment"]] * 3 + [s["inertia"]] * 6
                        + [s["mass"]] + [s["first_moment"]] * 3 + [s["inertia"]] * 6 + [s["wind"]] * 3)

    def payload_direction(self):
        """d pi / d m_payload for a point mass at the gripper (link-2 frame [0, 0, -l2])."""
        l2 = self.cfg.link2_length
        v = np.zeros(P); v[14] = 1.0; v[17] = -l2; v[18] = l2 ** 2; v[21] = l2 ** 2
        return v

    def mbar(self, a0=(0.0, 0.0)):
        """5x5 inertia of the model rows at the neutral pose (R = I, w = 0, a = a0), nominal parameters, no payload."""
        pi = torch.as_tensor(self.pi_nominal(), dtype=torch.float64)
        R = torch.eye(3, dtype=torch.float64).expand(5, 3, 3)
        z3 = torch.zeros(5, 3, dtype=torch.float64); a = torch.tensor(a0, dtype=torch.float64).expand(5, 2)
        E = torch.eye(5, dtype=torch.float64)
        Y = self.regressor(R, z3, z3, a, torch.zeros(5, 2, dtype=torch.float64), E[:, :3], E[:, 3:])
        Y0 = self.regressor(R, z3, z3, a, torch.zeros(5, 2, dtype=torch.float64), z3, torch.zeros(5, 2, dtype=torch.float64))
        return ((Y - Y0) @ pi).T.numpy()          # column j = response to chi_ddot = e_j
