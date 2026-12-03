"""Aerial Gym (Isaac Gym Preview 4) adapter: Aerial Gym builds and steps the simulation (sim_setup.build_x500arm_env:
its x500arm robot with OUR URDF; EnvManager.simulate for every 2 ms substep; its disturbance hook for the wind). Our
code is only what Aerial Gym does not do (slimmed 2026-11-23; same seed -> bit-identical X, U, TG, TGI, NUD as before):
  1. a DIFFERENT drone per env            _set_tasks: masses, inertia, drag, friction, motor lag (Aerial Gym assumes one robot)
  2. mid-flight payload                   set_payload + _write_props_keep_state (a plain property write teleports the drone)
  3. EXACT force labels                   step: our wrench / servo PD / friction applied as commanded, tau_gen recorded
  4. no hidden forces                     PhysX body damping and joint springs set to 0
  5. conventions + wind                   state() (wxyz quaternion, arm zero = hanging); _install_wind_hook (steady wind)

Aerial Gym (Isaac Gym Preview 4) adapter for the x500arm: the completed version of isaac_adapter.py's template.

The env is built exactly as every collector here builds it (data_collection/isaac_gym/sim_setup.build_x500arm_env:
base_sim_2ms, EnvCfg2Ms, no ground plane, random force disturbances off), then three Aerial Gym internals are
replaced on the robot instance so the package drives the robot directly:
  * robot.controller      -> _Wrench: returns the commanded BODY wrench [0, 0, T, M_b]; Aerial Gym's control
                             allocation and motor model (lag 12.5 ms up / 25 ms down, 0-20 N per motor) still apply,
                             so the applied thrust lags the command as on a real ESC
  * robot.clip_actions    -> no-op (Aerial Gym clips actions to +-10, below the ~30 N hover thrust)
  * robot.call_arm_controller -> no-op: the arm runs in effort mode and this adapter writes the efforts
  * wind (world force on the base): added to the base force tensor in _physics, after the robot has computed its
    forces and before the simulator applies them. NOT through robot.apply_disturbance: the x500arm robot calls
    super().apply_disturbance(), which bypasses an instance override -- the first version did that, so no wind was
    ever applied (found 2026-10-26: the true-parameter model left exactly the wind RMS, 0.58 N, on the x/y rows)
One control step = cfg.substeps (5) physics steps of 2 ms; the servo PD runs at every physics step.

Conventions (sim/adapter.py), all conversions here:
  * root quaternion xyzw -> wxyz; root angular velocity world -> body
  * arm angle a = q_urdf - JOINT_OFFSET (sign +1): a = 0 is the hanging pose, both joints about +y_body
  * joint 3 (L3_to_L4, gripper roll about the link axis) is not a model row: held at 0 by a stiff PD
Physics the model rows describe exactly, set per task: base / link masses and inertias, payload point mass at the
gripper (l4_link origin), body drag (linear + quadratic per body axis, the Y_d form), joint viscous + Coulomb
friction, rotor lag (motor model time constants). PhysX's own rigid-body damping and the effort-mode joint drive
(robot_manager.py leaves stiffness = damping = 0.01, i.e. a spring toward angle 0 that is ~70 % of joint 2's whole
torque range at its working angle, measured) are set to exactly 0, so no unmodelled force acts on the model rows.

Every rigid-body property write goes through _write_props_keep_state: in this pipeline
set_actor_rigid_body_properties teleports the actor on the next simulate (measured 2026-10-21, see
architecture_v2_data_collection/run_collection_v2.py).

Use: get_adapter("aerialgym", cfg, B), or METAL_ISAAC_FACTORY=MetaL.sim.aerialgym_adapter:make_adapter.
Isaac Gym must be imported before torch: _common.py (model_training/) does it.
"""
from __future__ import annotations

import hashlib
import os
import sys
from typing import Dict, Optional

import numpy as np
import torch

from ...config import RobotConfig
from .adapter import SimAdapter
from .isaac_adapter import quat_xyzw_to_wxyz, tau_gen, w_world_to_body
from .scenario import drag_xyz

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]
JOINT_OFFSET = (-1.6960, 0.1260)        # rad; must match robots/robot_setup/make_tarot_config.py
GRIP_KP, GRIP_KD = 2.0, 0.05            # joint-3 hold (chatter-free, sim_setup.DEMO_JOINT_DAMPING note)
MODEL_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))   # model_training/
COLLECT_DIR = os.path.dirname(os.path.abspath(__file__))   # sim_setup.py (build_x500arm_env) lives next to this file since 2026-11-22


def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def check_source(cfg: RobotConfig, urdf_path: str) -> None:
    """A generated config (robots/robot_setup/make_tarot_config.py) records the hash of the URDF its robot numbers came from.
    Refuse to run it against a different URDF: the masses and geometry in the config would no longer be the sim's."""
    src = cfg.source or {}
    want = src.get("urdf_sha256")
    if want is None:
        return                                                 # hand-written / pre-provenance config
    got = file_sha256(urdf_path)
    if got != want:
        raise RuntimeError(
            f"config '{cfg.name}' was generated from a URDF with sha256 {want[:12]}, but the sim loads {urdf_path} "
            f"(sha256 {got[:12]}). The robot changed: re-run robots/robot_setup/make_tarot_config.py and retrain.")


class _Wrench:
    """Stands in for robot.controller: returns the commanded body wrench, set by the adapter before each step."""

    def __init__(self, B, device):
        self.wrench = torch.zeros(B, 6, device=device)

    def __call__(self, *args, **kwargs):
        return self.wrench

    def randomize_params(self, env_ids=None):
        pass

    def reset_idx(self, env_ids=None):
        pass

    def reset_commands(self):
        pass


class AerialGymAdapter(SimAdapter):
    def __init__(self, cfg: RobotConfig, B: int, headless: bool = True, env_cfg_cls=None):
        """env_cfg_cls: optional env config for display (e.g. a viewer env with a visual-only floor and
        payload box, no collision geometry). Default: EnvCfg2Ms, as in data collection."""
        self.cfg, self.B = cfg, B
        if COLLECT_DIR not in sys.path:
            sys.path.insert(0, COLLECT_DIR)
        from aerial_gym.config.robot_config.x500arm_config import X500ArmCfg
        if cfg.urdf:                                           # the robot this config describes (see RobotConfig.urdf)
            up = cfg.urdf if os.path.isabs(cfg.urdf) else os.path.join(MODEL_ROOT, cfg.urdf)
            X500ArmCfg.robot_asset.asset_folder, X500ArmCfg.robot_asset.file = os.path.split(up)
        check_source(cfg, os.path.join(X500ArmCfg.robot_asset.asset_folder, X500ArmCfg.robot_asset.file))
        X500ArmCfg.robot_asset.linear_damping = 0.0          # PhysX body damping: not in the model
        X500ArmCfg.robot_asset.angular_damping = 0.0
        from sim_setup import build_x500arm_env              # noqa: E402 (path set above)
        from aerial_gym.utils.math import quat_rotate_inverse
        self._qri = quat_rotate_inverse
        argv, sys.argv = sys.argv, sys.argv[:1]     # build_x500arm_env parses sys.argv (Aerial Gym get_args)
        try:
            self.em, self.robot = build_x500arm_env(B, headless=headless, env_name_suffix=f"metal_{B}",
                                                    env_cfg_cls=env_cfg_cls)
        finally:
            sys.argv = argv
        r, self.ige = self.robot, self.em.IGE_env
        self.gym, self.gtd, self.dev = self.ige.gym, self.em.global_tensor_dict, r.device
        h = float(self.ige.sim_config.sim.dt)                  # base_sim_2ms: 0.002 s
        self.sub = int(round(cfg.dt / h)); self.h = cfg.dt / self.sub
        if self.sub != cfg.substeps:
            raise ValueError(f"config substeps {cfg.substeps} != dt / physics dt = {self.sub}")
        self.ctrl = _Wrench(B, self.dev)
        self.ag_controller = r.controller      # Aerial Gym's own Lee controller (lee_position_control, gains from sim_setup):
        r.controller = self.ctrl               # kept for harness.AerialGymLeeCollector; the robot itself applies OUR wrench
        r.clip_actions = lambda: None
        r.call_arm_controller = lambda: None
        self.actions = torch.zeros(B, self.em.num_robot_actions, device=self.dev)
        self.wind = torch.zeros(B, 3, device=self.dev)
        self._install_wind_hook()
        self.jo = torch.tensor(JOINT_OFFSET, dtype=D64)
        self.kp = torch.tensor(cfg.servo_kp, dtype=D64); self.kd = torch.tensor(cfg.servo_kd, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)
        # rigid-body handles and the URDF properties every task is built from
        self.envs = self.ige.env_handles
        self.actors = self.em.robot_manager.robot_handles
        bd = self.gym.get_actor_rigid_body_dict(self.envs[0], self.actors[0])
        self.idx = {n: bd[n] for n in ("base_link", "l2_link", "l3_link", "l4_link")}
        p0 = self.gym.get_actor_rigid_body_properties(self.envs[0], self.actors[0])
        self.m_nom = {n: float(p0[i].mass) for n, i in self.idx.items()}
        self.I_nom = {n: self._I(p0[i]) for n, i in self.idx.items()}
        self.base_extra_m = cfg.base_mass - self.m_nom["base_link"]                     # props + l1_link
        self.base_extra_I = np.asarray(cfg.base_inertia) - np.diag(self.I_nom["base_link"])
        self.pay = torch.zeros(B, dtype=D64)
        self.cv = torch.zeros(B, 2, dtype=D64); self.cc = torch.zeros(B, 2, dtype=D64)
        for env, act in zip(self.envs, self.actors):                                   # pure effort joints
            dp = self.gym.get_actor_dof_properties(env, act)
            dp["stiffness"][:] = 0.0; dp["damping"][:] = 0.0
            self.gym.set_actor_dof_properties(env, act, dp)

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _I(p):
        I = p.inertia
        return np.array([[I.x.x, I.x.y, I.x.z], [I.y.x, I.y.y, I.y.z], [I.z.x, I.z.y, I.z.z]])

    @staticmethod
    def _set_I(p, M):
        p.inertia.x.x, p.inertia.x.y, p.inertia.x.z = (float(v) for v in M[0])
        p.inertia.y.x, p.inertia.y.y, p.inertia.y.z = (float(v) for v in M[1])
        p.inertia.z.x, p.inertia.z.y, p.inertia.z.z = (float(v) for v in M[2])

    def _write_props_keep_state(self, write_fn):
        """Property writes without the teleport: snapshot, write, absorb the queued reset in one throwaway physics
        step, restore. Sim time does not advance and no controller runs."""
        root = self.gtd["unfolded_env_asset_state_tensor"].clone()
        dof = self.gtd["unfolded_dof_state_tensor"].clone()
        write_fn()
        self.ige.physics_step(); self.ige.post_physics_step()
        self.gtd["unfolded_env_asset_state_tensor"][:] = root
        self.gtd["unfolded_dof_state_tensor"][:] = dof
        self.ige.write_to_sim()

    def _install_wind_hook(self):
        """HELPER (wind): Aerial Gym calls robot.apply_disturbance() inside every robot step, right after the drag (its
        own disturbance is random kicks, not a wind, and is off in sim_setup). The x500arm robot calls it through
        super(), which bypasses an instance override (the first adapter's wind silently did nothing, found 2026-10-26),
        so the CLASS method is replaced: a steady world-frame wind per drone, rotated into the base frame (Aerial Gym
        applies forces in LOCAL_SPACE). Checked 2026-11-23: 3 N gives 3 N / m in the right world direction at yaw 0 / 90."""
        from aerial_gym.robots.base_multirotor import BaseMultirotor
        ad = self

        def apply_disturbance(robot):
            if robot is ad.robot:
                robot.robot_force_tensors[:, 0, 0:3] += ad._qri(robot.robot_orientation, ad.wind)
        BaseMultirotor.apply_disturbance = apply_disturbance

    # ------------------------------------------------------------------ tasks and payload
    def _set_tasks(self, tasks: Dict):
        B = self.B

        def write():
            for e in range(B):
                env, act = self.envs[e], self.actors[e]
                props = self.gym.get_actor_rigid_body_properties(env, act)
                pb = props[self.idx["base_link"]]
                pb.mass = float(tasks["base_mass"][e] - self.base_extra_m)
                Ib = np.diag([tasks["Ixx"][e], tasks["Iyy"][e], tasks["Izz"][e]]) - np.diag(self.base_extra_I)
                self._set_I(pb, Ib)
                for name, m in (("l2_link", tasks["link1_mass"][e]), ("l3_link", tasks["link2_mass"][e] - self.m_nom["l4_link"])):
                    p = props[self.idx[name]]
                    p.mass = float(m)
                    self._set_I(p, self.I_nom[name] * (float(m) / self.m_nom[name]))
                props[self.idx["l4_link"]].mass = float(self.m_nom["l4_link"] + tasks["payload"][e])
                ok = self.gym.set_actor_rigid_body_properties(env, act, props, recomputeInertia=False)
                if not ok:
                    raise RuntimeError(f"set_actor_rigid_body_properties failed for env {e}")
        self._write_props_keep_state(write)
        dv = lambda k: torch.as_tensor(np.asarray(tasks[k]), dtype=torch.float32, device=self.dev)
        r = self.robot
        r.body_vel_linear_damping_coefficient = torch.as_tensor(drag_xyz(tasks["linear_drag"]), dtype=torch.float32,
                                                                device=self.dev)
        r.body_vel_quadratic_damping_coefficient = torch.as_tensor(drag_xyz(tasks["quadratic_drag"]),
                                                                   dtype=torch.float32, device=self.dev)
        r.angvel_linear_damping_coefficient = dv("angular_damping")[:, None].repeat(1, 3)
        mm = r.control_allocator.motor_model
        tau = dv("motor_tau")[:, None].expand_as(mm.motor_time_constants_increasing)
        mm.motor_time_constants_increasing[:] = tau
        mm.motor_time_constants_decreasing[:] = tau                # symmetric first-order lag, the task's meaning
                                                                   # (2x for decreasing gave up to 120 ms: 68 deg tilts)
        self.cv = torch.as_tensor(np.asarray(tasks["joint_viscous_friction"]), dtype=D64)[:, None].repeat(1, 2)
        self.cc = torch.as_tensor(np.asarray(tasks["joint_coulomb_friction"]), dtype=D64)[:, None].repeat(1, 2)
        self.pay = torch.as_tensor(np.asarray(tasks["payload"]), dtype=D64).clone()

    def set_payload(self, payload: torch.Tensor) -> None:
        payload = torch.as_tensor(payload, dtype=D64).expand(self.B)
        ch = torch.nonzero(payload != self.pay).flatten().tolist()
        if not ch:
            return

        def write():
            for e in ch:
                env, act = self.envs[e], self.actors[e]
                props = self.gym.get_actor_rigid_body_properties(env, act)
                props[self.idx["l4_link"]].mass = float(self.m_nom["l4_link"] + payload[e])
                self.gym.set_actor_rigid_body_properties(env, act, props, recomputeInertia=False)
        self._write_props_keep_state(write)
        self.pay = payload.clone()

    # ------------------------------------------------------------------ SimAdapter
    def reset(self, tasks: Dict, x0: torch.Tensor, thrust0: Optional[float] = None) -> None:
        self._set_tasks(tasks)
        rs = self.gtd["robot_state_tensor"]; dof = self.gtd["dof_state_tensor"]
        x0 = x0.to(D64)
        q = x0[:, 6:10]
        f = lambda t: t.to(self.dev, torch.float32)
        rs[:, 0:3] = f(x0[:, 0:3]); rs[:, 3:7] = f(torch.cat([q[:, 1:4], q[:, 0:1]], -1))
        rs[:, 7:10] = f(x0[:, 3:6])
        R = torch.as_tensor(np.asarray(_rotmat(q)), dtype=D64)
        rs[:, 10:13] = f((R @ x0[:, 10:13].unsqueeze(-1)).squeeze(-1))          # body -> world rate
        dof[:, 0:2, 0] = f(x0[:, 13:15] + self.jo); dof[:, 0:2, 1] = f(x0[:, 15:17])
        dof[:, 2, :] = 0.0
        self.ige.write_to_sim()
        mm = self.robot.control_allocator.motor_model
        T0 = self.cfg.m_urdf * self.cfg.gravity if thrust0 is None else float(thrust0)
        mm.current_motor_thrust[:] = T0 / mm.current_motor_thrust.shape[1]
        self.robot.dof_effort_tensor[:] = 0.0
        self.ctrl.wrench[:] = 0.0

    def attitude_id(self):
        return CoupledAttitudeID(self.cfg)

    def state(self) -> torch.Tensor:
        rs = self.gtd["robot_state_tensor"].to("cpu", D64); dof = self.gtd["dof_state_tensor"].to("cpu", D64)
        q = quat_xyzw_to_wxyz(rs[:, 3:7]); q = q / q.norm(dim=-1, keepdim=True)
        return torch.cat([rs[:, 0:3], rs[:, 7:10], q, w_world_to_body(q, rs[:, 10:13]),
                          dof[:, 0:2, 0] - self.jo, dof[:, 0:2, 1]], -1)

    def _physics(self, T, Mb, tau_arm):
        """One 2 ms physics substep through Aerial Gym's own EnvManager.simulate (robot step -> controller (our wrench)
        -> drag -> apply_disturbance (= our wind, see _install_wind_hook) -> IGE physics). Not EnvManager.step: that one
        draws a RANDOM number of physics steps per call (Gaussian), and the labels need exactly cfg.substeps."""
        self.ctrl.wrench[:, 2] = T.to(self.dev, torch.float32)
        self.ctrl.wrench[:, 3:6] = Mb.to(self.dev, torch.float32)
        dof = self.gtd["dof_state_tensor"]
        eff = self.robot.dof_effort_tensor
        eff[:, 0:2] = tau_arm.to(self.dev, torch.float32)
        eff[:, 2] = -GRIP_KP * dof[:, 2, 0] - GRIP_KD * dof[:, 2, 1]
        self.em.simulate(self.actions, None)

    def step(self, u_cmd, q_d, dq_d, ext_force):
        x = self.state(); x_k = x.clone()
        self.wind[:] = torch.as_tensor(ext_force).to(self.dev, torch.float32)
        u_avg = torch.zeros(self.B, 6, dtype=D64); out = {}
        for s in range(self.sub):
            u_s = u_cmd.to(D64).clone()
            u_s[:, 4:6] = torch.max(torch.min(u_cmd[:, 4:6] + self.kp * (q_d - x[:, 13:15]) + self.kd * (dq_d - x[:, 15:17]),
                                              self.u_max[4:]), self.u_min[4:])
            ad = x[:, 15:17]
            fric = -self.cv * ad - self.cc * torch.tanh(ad / self.cfg.eps_fric)
            u_avg += u_s / self.sub
            self._physics(u_s[:, 0], u_s[:, 1:4], u_s[:, 4:6] + fric)
            x1 = self.state()
            if s == 0:
                out["u_first"] = u_s.clone(); out["tg8"] = tau_gen(x_k, u_s)
                ow = self.robot.control_allocator.output_wrench.to("cpu", D64)       # after motor lag, body frame
                out["tg8_applied"] = tau_gen(x_k, torch.cat([ow[:, 2:3], ow[:, 3:6], u_s[:, 4:6]], -1))
                out["nud"] = torch.cat([(x1[:, 3:6] - x_k[:, 3:6]) / self.h, (x1[:, 10:13] - x_k[:, 10:13]) / self.h,
                                        (x1[:, 15:17] - x_k[:, 15:17]) / self.h], -1)
            x = x1
        tgi8 = tau_gen(x_k, u_avg)
        out["tgi8"] = tgi8; out["tau5"] = tgi8[:, SEL]
        return out


class CoupledAttitudeID:
    """Nominal base-rotation inverse dynamics WITH the arm (the role the oracle adapter's coupled nominal model plays):
        M_b = J_tot alpha + w x J_tot w + sum_i m_i r_i x (R^T g_up)
    J_tot = base inertia + arm links + an assumed payload (cfg.att_payload_guess) at the gripper, about the base CoM,
    at the current arm angles; the last term is the arm's gravity moment (quasi-static: specific force = g along
    world up). Without it the attitude integrator must hold the arm's weight alone; its clamp (0.5 * kiR * J ~ 0.23 N m)
    is below the ~0.5-1.2 N m needed, and the smoke collection tilted to 47-76 deg on references asking for <= 10."""

    def __init__(self, cfg: RobotConfig):
        from ...rb import RigidBody
        rbm = RigidBody(cfg)
        self.cfg = cfg
        self.Jb = torch.diag(torch.tensor(cfg.base_inertia, dtype=D64))
        self.cb = torch.tensor(cfg.base_com_body, dtype=D64)
        self.rm = torch.tensor(cfg.arm_mount_body, dtype=D64)
        (c1, I1), (c2, I2) = rbm.link_params(1, cfg.link1_mass), rbm.link_params(2, cfg.link2_mass)
        self.c1, self.c2 = torch.tensor(c1, dtype=D64), torch.tensor(c2, dtype=D64)
        self.I1, self.I2 = torch.as_tensor(I1, dtype=D64), torch.as_tensor(I2, dtype=D64)
        self.m = (cfg.link1_mass, cfg.link2_mass, cfg.att_payload_guess)

    def __call__(self, x_att, alpha):
        from ...rb import Ry
        from ...measurement import quat_to_rotmat
        a = x_att[:, 13:15]; w = x_att[:, 10:13]
        Q1, Q2 = Ry(a[:, 0]), Ry(a[:, 0] + a[:, 1])
        mv = lambda M, v: (M @ v.unsqueeze(-1)).squeeze(-1)
        e1 = self.rm + mv(Q1, torch.tensor([0.0, 0.0, -self.cfg.link1_length], dtype=D64).expand_as(w))
        pts = [self.rm + mv(Q1, self.c1.expand_as(w)), e1 + mv(Q2, self.c2.expand_as(w)),
               e1 + mv(Q2, torch.tensor([0.0, 0.0, -self.cfg.link2_length], dtype=D64).expand_as(w))]
        Ic = [Q1 @ self.I1 @ Q1.transpose(1, 2), Q2 @ self.I2 @ Q2.transpose(1, 2), torch.zeros_like(Q1)]
        J = self.Jb.expand(w.shape[0], 3, 3).clone()
        R = quat_to_rotmat(x_att[:, 6:10] / x_att[:, 6:10].norm(dim=-1, keepdim=True))
        g_up = mv(R.transpose(1, 2), torch.tensor([0.0, 0.0, self.cfg.gravity], dtype=D64).expand_as(w))
        Mg = torch.zeros_like(w)
        eye = torch.eye(3, dtype=D64)
        for m, p, I in zip(self.m, pts, Ic):
            r = p - self.cb
            J = J + I + m * ((r * r).sum(-1)[:, None, None] * eye - r.unsqueeze(-1) * r.unsqueeze(-2))
            Mg = Mg + m * torch.cross(r, g_up, dim=-1)
        return mv(J, alpha) + torch.cross(w, mv(J, w), dim=-1) + Mg


def _rotmat(q_wxyz):
    from ...measurement import quat_to_rotmat
    return quat_to_rotmat(q_wxyz)


_SHARED = {}


def make_adapter(cfg: RobotConfig, B: int, **kw) -> AerialGymAdapter:
    """One simulation per process (Isaac Gym cannot host a second sim): later calls with the same batch size reuse
    it, with the new config. reset() rewrites every per-task property and the full state, so runs do not leak."""
    ad = _SHARED.get(B)
    if ad is None:
        ad = _SHARED[B] = AerialGymAdapter(cfg, B, **kw)
    elif cfg is not ad.cfg:
        ad.cfg = cfg
        ad.kp = torch.tensor(cfg.servo_kp, dtype=D64); ad.kd = torch.tensor(cfg.servo_kd, dtype=D64)
        ad.u_min = torch.tensor(cfg.u_min, dtype=D64); ad.u_max = torch.tensor(cfg.u_max, dtype=D64)
    return ad
