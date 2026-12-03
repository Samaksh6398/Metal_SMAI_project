"""MuJoCo model of the Meta-L aerial manipulator (the AM_oracle / RobotConfig robot) and a SimAdapter for it.

Several drones live in ONE MuJoCo model (no collisions between them), side by side along world y, so different
controllers fly the same flight at the same time. Each drone is
    base   free joint; mass / CoM / diagonal inertia from the task (RobotConfig.base_*), x-frame visual
    link 1 hinge about +y_body at arm_mount_body; a = 0 hangs along -z_body; positive a swings toward -x_body
    link 2 hinge about +y at the elbow (link1_length below joint 1)
    payload  point mass welded at the gripper (link2_length below the elbow); its mass is changed in flight
which is exactly the body rb.py's regressor Y_rb describes (thin-cylinder links, CoM on the link axis).
Forces the oracle applies and MuJoCo does not do by itself are applied here, as the oracle adapter does:
    thrust along +z_body and body moments with first-order rotor lag (per substep), translational drag
    -(k_lin v + k_quad |v| v), angular damping -c w, joint friction -(c_v adot + c_c tanh(adot / eps)), servo PD on the
    arm at every substep, steady wind + gusts as a world force on the base.
MuJoCo integrates with RK4 at dt / substeps (the oracle's RK4 step). The adapter follows the package conventions
(MetaL/dataset_collection/sim/adapter.py); MetaL.checks.convention_check verifies it (check_mujoco.py).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import mujoco
import numpy as np
import torch

from MetaL.config import RobotConfig
from MetaL.dataset_collection.sim.adapter import SimAdapter
from MetaL.dataset_collection.sim.scenario import drag_xyz, nominal_tasks
from MetaL.measurement import quat_to_rotmat

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]
PAY_MIN = 1e-7                                   # MuJoCo needs a positive mass; 0.1 mg is "no payload"


def full_inertia(m, d, M):
    """Dense mass matrix into M, for MuJoCo 4.x (mj_fullM(m, d, dst)) and 3.x (mj_fullM(m, dst, d.qM))."""
    try:
        mujoco.mj_fullM(m, d, M)
    except TypeError:
        mujoco.mj_fullM(m, M, d.qM)


def _hex_rgba(h: str, a: float = 1.0) -> str:
    h = h.lstrip("#")
    return " ".join(f"{int(h[i:i + 2], 16) / 255:.3f}" for i in (0, 2, 4)) + f" {a:g}"


def drone_xml(cfg: RobotConfig, n: int, spacing: float = 3.0, colors: Optional[Sequence[str]] = None,
              floor: bool = True, axis: str = "y", origins: Optional[Sequence[Sequence[float]]] = None) -> str:
    """MJCF of n drones. Drone i's world origin is offset by i * spacing - (n-1) spacing / 2 along `axis` (x or y),
    or given explicitly by origins[i] = (x, y)."""
    colors = list(colors or ["#1D9E75"] * n)
    l1, l2, r = cfg.link1_length, cfg.link2_length, cfg.link_radius
    mx, my, mz = cfg.arm_mount_body
    h = cfg.dt / cfg.substeps
    bodies = []
    for i in range(n):
        o = i * spacing - (n - 1) * spacing / 2
        pos = f"{o:.3f} 0 1.5" if axis == "x" else f"0 {o:.3f} 1.5"
        if origins is not None:
            pos = f"{origins[i][0]:.3f} {origins[i][1]:.3f} 1.5"
        c = _hex_rgba(colors[i]); c_dim = _hex_rgba(colors[i], 0.35)
        arms = "".join(
            f'<geom type="capsule" fromto="0 0 0 {0.24 * np.cos(t):.4f} {0.24 * np.sin(t):.4f} 0" size="0.012" rgba="0.15 0.15 0.15 1"/>'
            f'<geom type="cylinder" pos="{0.24 * np.cos(t):.4f} {0.24 * np.sin(t):.4f} 0.018" size="0.085 0.004" rgba="{c_dim}"/>'
            for t in np.deg2rad([45, 135, 225, 315]))
        bodies.append(f"""
    <body name="base{i}" pos="{pos}">
      <freejoint name="free{i}"/>
      <inertial pos="0 0 0" mass="{cfg.base_mass}" diaginertia="{' '.join(str(v) for v in cfg.base_inertia)}"/>
      <geom type="box" size="0.07 0.07 0.03" rgba="{c}"/>
      <geom type="sphere" pos="0.075 0 0.0" size="0.018" rgba="1 1 1 1"/>
      {arms}
      <site name="top{i}" pos="0 0 0.25" size="0.035" rgba="{c}"/>
      <body name="link1_{i}" pos="{mx} {my} {mz}">
        <joint name="j1_{i}" type="hinge" axis="0 1 0"/>
        <inertial pos="0 0 {-cfg.link1_com}" mass="{cfg.link1_mass}"
                  diaginertia="{cfg.link1_mass * l1 ** 2 / 12} {cfg.link1_mass * l1 ** 2 / 12} {0.5 * cfg.link1_mass * r ** 2}"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-l1}" size="{r}" rgba="0.55 0.55 0.55 1"/>
        <body name="link2_{i}" pos="0 0 {-l1}">
          <joint name="j2_{i}" type="hinge" axis="0 1 0"/>
          <inertial pos="0 0 {-cfg.link2_com}" mass="{cfg.link2_mass}"
                    diaginertia="{cfg.link2_mass * l2 ** 2 / 12} {cfg.link2_mass * l2 ** 2 / 12} {0.5 * cfg.link2_mass * r ** 2}"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-l2}" size="{r * 0.85}" rgba="0.7 0.7 0.7 1"/>
          <geom type="box" pos="0 0 {-l2}" size="0.03 0.012 0.008" rgba="0.2 0.2 0.2 1"/>
          <body name="payload{i}" pos="0 0 {-l2}">
            <inertial pos="0 0 0" mass="{PAY_MIN}" diaginertia="1e-10 1e-10 1e-10"/>
            <geom name="paygeom{i}" type="sphere" pos="0 0 -0.045" size="0.045" rgba="0.94 0.62 0.15 0"/>
          </body>
        </body>
      </body>
    </body>""")
    fl = ('<geom name="floor" type="plane" size="30 30 0.1" material="grid"/>' if floor else "")
    return f"""<mujoco model="metal_drones">
  <option timestep="{h}" gravity="0 0 {-cfg.gravity}" integrator="RK4"/>
  <compiler angle="radian" inertiafromgeom="false"/>
  <default><geom contype="0" conaffinity="0" mass="0"/></default>
  <visual><global offwidth="1920" offheight="1080"/><quality shadowsize="2048"/><headlight ambient="0.45 0.45 0.45"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.42 0.44 0.47" rgb2="0.36 0.38 0.41"/>
    <material name="grid" texture="grid" texrepeat="30 30" reflectance="0.02"/>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.30 0.34 0.40" rgb2="0.10 0.11 0.14" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="0 -4 10" dir="0 0.35 -1" diffuse="0.75 0.75 0.75" castshadow="true"/>
    <light pos="0 6 6" dir="0 -1 -0.6" diffuse="0.25 0.25 0.25" castshadow="false"/>
    {fl}{''.join(bodies)}
  </worldbody>
</mujoco>"""


class MuJoCoDrones(SimAdapter):
    """B drones in one MuJoCo model, behind the package's SimAdapter interface (batched over drones)."""

    def __init__(self, cfg: RobotConfig, B: int, spacing: float = 3.0, colors=None, floor: bool = True, axis: str = "y",
                 origins=None):
        self.cfg, self.B = cfg, B
        self.m = mujoco.MjModel.from_xml_string(drone_xml(cfg, B, spacing, colors, floor, axis, origins))
        self.d = mujoco.MjData(self.m)
        bid = lambda nm: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, nm)
        jid = lambda nm: mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, nm)
        self.b_base = [bid(f"base{i}") for i in range(B)]; self.b_l1 = [bid(f"link1_{i}") for i in range(B)]
        self.b_l2 = [bid(f"link2_{i}") for i in range(B)]; self.b_pay = [bid(f"payload{i}") for i in range(B)]
        self.g_pay = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_GEOM, f"paygeom{i}") for i in range(B)]
        self.qa = np.array([self.m.jnt_qposadr[jid(f"free{i}")] for i in range(B)])
        self.va = np.array([self.m.jnt_dofadr[jid(f"free{i}")] for i in range(B)])
        self.qa_j = np.array([[self.m.jnt_qposadr[jid(f"j1_{i}")], self.m.jnt_qposadr[jid(f"j2_{i}")]] for i in range(B)])
        self.va_j = np.array([[self.m.jnt_dofadr[jid(f"j1_{i}")], self.m.jnt_dofadr[jid(f"j2_{i}")]] for i in range(B)])
        self.origin = np.array([self.m.body_pos[b] for b in self.b_base]); self.origin[:, 2] = 0.0
        self.i_p = self.qa[:, None] + np.arange(3); self.i_q = self.qa[:, None] + 3 + np.arange(4)
        self.i_v = self.va[:, None] + np.arange(3); self.i_w = self.va[:, None] + 3 + np.arange(3)
        self.i_base = np.array(self.b_base)
        self.kp = torch.tensor(cfg.servo_kp, dtype=D64); self.kd = torch.tensor(cfg.servo_kd, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)
        self.frozen = np.zeros(B, bool)
        self._nominal = None

    # ------------------------------------------------------------------ task parameters
    def _apply_tasks(self, tp: Dict):
        cfg, m = self.cfg, self.m
        l1, l2, r = cfg.link1_length, cfg.link2_length, cfg.link_radius
        for i in range(self.B):
            m.body_mass[self.b_base[i]] = tp["base_mass"][i]
            m.body_inertia[self.b_base[i]] = [tp["Ixx"][i], tp["Iyy"][i], tp["Izz"][i]]
            m1, m2 = tp["link1_mass"][i], tp["link2_mass"][i]
            m.body_mass[self.b_l1[i]] = m1; m.body_inertia[self.b_l1[i]] = [m1 * l1 ** 2 / 12, m1 * l1 ** 2 / 12, 0.5 * m1 * r ** 2]
            m.body_mass[self.b_l2[i]] = m2; m.body_inertia[self.b_l2[i]] = [m2 * l2 ** 2 / 12, m2 * l2 ** 2 / 12, 0.5 * m2 * r ** 2]
        self.k_lin = torch.as_tensor(drag_xyz(tp["linear_drag"])[:, 0], dtype=D64)[:, None]      # isotropic (oracle)
        self.k_quad = torch.as_tensor(drag_xyz(tp["quadratic_drag"])[:, 0], dtype=D64)[:, None]
        self.c_ang = torch.as_tensor(np.asarray(tp["angular_damping"]), dtype=D64)[:, None]
        self.cv = torch.as_tensor(np.asarray(tp["joint_viscous_friction"]), dtype=D64)[:, None]
        self.cc = torch.as_tensor(np.asarray(tp["joint_coulomb_friction"]), dtype=D64)[:, None]
        self.motor_tau = torch.as_tensor(np.asarray(tp["motor_tau"]), dtype=D64)[:, None]

    def reset(self, tasks: Dict, x0: torch.Tensor, thrust0: Optional[float] = None) -> None:
        mujoco.mj_resetData(self.m, self.d)
        self._apply_tasks(tasks)
        self.set_payload(torch.as_tensor(np.asarray(tasks["payload"]), dtype=D64))
        self.frozen[:] = False
        self.set_state(x0)
        self.u_act = torch.zeros(self.B, 6, dtype=D64)
        self.u_act[:, 0] = self.cfg.m_urdf * self.cfg.gravity if thrust0 is None else thrust0
        h = self.cfg.dt / self.cfg.substeps
        self.alpha_s = torch.ones(self.B, 6, dtype=D64)
        self.alpha_s[:, :4] = (1.0 - torch.exp(-h / self.motor_tau)).expand(self.B, 4)
        mujoco.mj_forward(self.m, self.d)

    # ------------------------------------------------------------------ state
    def set_state(self, x: torch.Tensor, rows=None):
        x = x.detach().cpu().double().numpy()
        rows = range(self.B) if rows is None else rows
        for j, i in enumerate(rows):
            xi = x[j] if x.shape[0] != self.B else x[i]
            q, v = self.qa[i], self.va[i]
            self.d.qpos[q:q + 3] = xi[0:3] + self.origin[i]
            self.d.qpos[q + 3:q + 7] = xi[6:10] / np.linalg.norm(xi[6:10])
            self.d.qvel[v:v + 3] = xi[3:6]; self.d.qvel[v + 3:v + 6] = xi[10:13]
            self.d.qpos[self.qa_j[i]] = xi[13:15]; self.d.qvel[self.va_j[i]] = xi[15:17]

    def state(self) -> torch.Tensor:
        qp, qv = self.d.qpos, self.d.qvel
        x = np.concatenate([qp[self.i_p] - self.origin, qv[self.i_v], qp[self.i_q], qv[self.i_w], qp[self.qa_j], qv[self.va_j]], 1)
        return torch.as_tensor(x, dtype=D64)

    def set_payload(self, payload: torch.Tensor) -> None:
        p = torch.as_tensor(payload, dtype=D64).numpy()
        self.pay = torch.as_tensor(p, dtype=D64)
        for i in range(self.B):
            self.m.body_mass[self.b_pay[i]] = max(float(p[i]), PAY_MIN)
            self.m.geom_rgba[self.g_pay[i], 3] = 1.0 if p[i] > 1e-4 else 0.0
            self.m.geom_size[self.g_pay[i], 0] = 0.03 + 0.03 * min(float(p[i]) / 0.8, 1.0)

    # ------------------------------------------------------------------ forces
    def _tau_gen(self, x, u):
        R = quat_to_rotmat(x[:, 6:10])
        return torch.cat([R[:, :, 2] * u[:, 0:1], u[:, 1:4], u[:, 4:6]], -1)

    def _apply(self, x, u_act, u_arm, ext_force):
        """Write all forces of one substep into qfrc_applied / xfrc_applied."""
        R = quat_to_rotmat(x[:, 6:10]); v = x[:, 3:6]; w = x[:, 10:13]; ad = x[:, 15:17]
        F = R[:, :, 2] * u_act[:, 0:1] - (self.k_lin * v + self.k_quad * v.norm(dim=-1, keepdim=True) * v) + ext_force
        Tb = u_act[:, 1:4] - self.c_ang * w
        Tw = (R @ Tb.unsqueeze(-1)).squeeze(-1)
        tq = u_arm - self.cv * ad - self.cc * torch.tanh(ad / self.cfg.eps_fric)
        self.d.xfrc_applied[:] = 0.0; self.d.qfrc_applied[:] = 0.0
        live = ~self.frozen
        W6 = np.concatenate([F.numpy(), Tw.numpy()], 1)
        self.d.xfrc_applied[self.i_base[live]] = W6[live]
        self.d.qfrc_applied[self.va_j[live]] = tq.numpy()[live]

    # ------------------------------------------------------------------ runtime changes (OOD lab)
    def set_masses(self, rows, base_mass: float, m1: float, m2: float):
        """Change the drones' base mass (inertia scaled with it) and link masses (thin-cylinder inertia) mid-flight."""
        cfg = self.cfg; l1, l2, r = cfg.link1_length, cfg.link2_length, cfg.link_radius
        for i in rows:
            self.m.body_mass[self.b_base[i]] = base_mass
            self.m.body_inertia[self.b_base[i]] = np.asarray(cfg.base_inertia) * base_mass / cfg.base_mass
            self.m.body_mass[self.b_l1[i]] = m1; self.m.body_inertia[self.b_l1[i]] = [m1 * l1 ** 2 / 12, m1 * l1 ** 2 / 12, 0.5 * m1 * r ** 2]
            self.m.body_mass[self.b_l2[i]] = m2; self.m.body_inertia[self.b_l2[i]] = [m2 * l2 ** 2 / 12, m2 * l2 ** 2 / 12, 0.5 * m2 * r ** 2]

    def reset_rows(self, rows, x0: torch.Tensor, thrust0: float):
        """Reset only these drones (state, rotor states), leaving the others untouched."""
        self.set_state(x0, rows)
        for i in rows:
            self.frozen[i] = False
            self.u_act[i] = 0.0; self.u_act[i, 0] = thrust0
        mujoco.mj_forward(self.m, self.d)

    def hide_rows(self, rows):
        """Park drones far below the floor (invisible, frozen): the inactive group of the OOD lab."""
        for i in rows:
            q, v = self.qa[i], self.va[i]
            self.d.qpos[q:q + 3] = self.origin[i] + [0.0, 0.0, -6.0]; self.d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
            self.d.qpos[self.qa_j[i]] = 0.0; self.d.qvel[v:v + 6] = 0.0; self.d.qvel[self.va_j[i]] = 0.0
            self.frozen[i] = True

    def park(self, i: int, height: float = 0.42):
        """Put drone i (crashed) down upright in its lane, arm hanging, at rest."""
        q, v = self.qa[i], self.va[i]
        self.d.qpos[q:q + 3] = self.origin[i] + [0.0, 0.0, height]; self.d.qpos[q + 3:q + 7] = [1, 0, 0, 0]
        self.d.qpos[self.qa_j[i]] = 0.0; self.d.qvel[v:v + 6] = 0.0; self.d.qvel[self.va_j[i]] = 0.0
        self.frozen[i] = True

    def _hold_frozen(self, xf):
        for i in np.where(self.frozen)[0]:
            q, v = self.qa[i], self.va[i]
            self.d.qpos[q:q + 7] = xf[i][0]; self.d.qpos[self.qa_j[i]] = xf[i][1]
            self.d.qvel[v:v + 6] = 0.0; self.d.qvel[self.va_j[i]] = 0.0

    def step(self, u_cmd, q_d, dq_d, ext_force):
        sub = self.cfg.substeps
        ext = torch.as_tensor(ext_force, dtype=D64)
        x = self.state(); x_k = x.clone()
        u_avg = torch.zeros(self.B, 6, dtype=D64); out = {}
        xf = {i: (self.d.qpos[self.qa[i]:self.qa[i] + 7].copy(), self.d.qpos[self.qa_j[i]].copy()) for i in np.where(self.frozen)[0]}
        for s_ in range(sub):
            u_s = u_cmd.clone()
            u_s[:, 4:6] = torch.max(torch.min(u_cmd[:, 4:6] + self.kp * (q_d - x[:, 13:15]) + self.kd * (dq_d - x[:, 15:17]),
                                              self.u_max[4:]), self.u_min[4:])
            self.u_act = self.u_act + self.alpha_s * (u_s - self.u_act)
            u_avg += u_s / sub
            self._apply(x, self.u_act, u_s[:, 4:6], ext)
            if s_ == 0:
                mujoco.mj_forward(self.m, self.d)
                qa = self.d.qacc
                nud = np.concatenate([qa[self.i_v], qa[self.i_w], qa[self.va_j]], 1)
                out["u_first"] = u_s.clone(); out["tg8"] = self._tau_gen(x, u_s)
                out["tg8_applied"] = self._tau_gen(x, self.u_act)
                out["nud"] = torch.as_tensor(nud, dtype=D64)
            mujoco.mj_step(self.m, self.d)
            if xf:
                self._hold_frozen(xf)
            x = self.state()
        tgi8 = self._tau_gen(x_k, u_avg)
        out["tgi8"] = tgi8; out["tau5"] = tgi8[:, SEL]
        return out

    # ------------------------------------------------------------------ nominal inverse dynamics (controllers)
    def _nominal_model(self):
        """One nominal drone (URDF numbers, payload guess cfg.att_payload_guess) for the controllers' inverse dynamics,
        the role the oracle adapter's nominal coupled model plays."""
        if self._nominal is None:
            m = mujoco.MjModel.from_xml_string(drone_xml(self.cfg, 1, floor=False))
            pb = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "payload0")
            m.body_mass[pb] = max(self.cfg.att_payload_guess, PAY_MIN)
            self._nominal = (m, mujoco.MjData(m), np.zeros((m.nv, m.nv)))
        return self._nominal

    def _terms(self, x):
        m, d, M = self._nominal_model()
        x = x.detach().double().numpy(); Ms, hs = [], []
        for i in range(x.shape[0]):
            d.qpos[0:3] = x[i, 0:3]; d.qpos[3:7] = x[i, 6:10] / np.linalg.norm(x[i, 6:10]); d.qpos[7:9] = x[i, 13:15]
            d.qvel[0:3] = x[i, 3:6]; d.qvel[3:6] = x[i, 10:13]; d.qvel[6:8] = x[i, 15:17]
            mujoco.mj_forward(m, d); full_inertia(m, d, M)
            Ms.append(M.copy()); hs.append(d.qfrc_bias.copy())
        return torch.as_tensor(np.stack(Ms), dtype=D64), torch.as_tensor(np.stack(hs), dtype=D64)

    def attitude_id(self):
        def f(x_att, alpha):
            M, h = self._terms(x_att)
            return (M[:, 3:6, 3:6] @ alpha.unsqueeze(-1)).squeeze(-1) + h[:, 3:6]
        return f

    def arm_id(self):
        def f(x, ddq):
            M, h = self._terms(x)
            return (M[:, 6:8, 6:8] @ ddq.unsqueeze(-1)).squeeze(-1) + h[:, 6:8]
        return f

    def mass_matrix_rows(self, X):
        return None


def nominal_drones(cfg: RobotConfig, B: int) -> Dict:
    return nominal_tasks(B, cfg, payload=0.0)
