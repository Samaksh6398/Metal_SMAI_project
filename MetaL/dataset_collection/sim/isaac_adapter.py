"""Isaac Gym / Aerial Gym adapter: TEMPLATE, to be completed and verified on the Isaac server.

What is done here: the interface, every frame and sign conversion the package needs, the servo PD and rotor-lag
bookkeeping, and the label (tau5) computed exactly as the oracle adapter does. What is left (marked TODO-ISAAC):
the calls into your simulator object. Each is a few lines; the names below follow Isaac Gym Preview 4 as used by
Aerial Gym (gym.acquire_* tensors, apply_rigid_body_force_tensors, set_dof_actuation_force_tensor).

Order of work on the server (README, "Isaac checklist"):
  1. fill the TODO-ISAAC methods;  2. robots/robot_setup/check_conventions.py until it passes;  3. MetaL/dataset_collection/collect_pickdrop_v1.py;
  4. MetaL/dataset_collection/build_dataset.py;  5. MetaL/model_training/train/train_model_v1.py;  6. MetaL/model_training/validation/validate.py + test/run_test.py.

Conventions the conversions below enforce (see sim/adapter.py):
  * Isaac Gym root quaternion is (x, y, z, w); the package uses (w, x, y, z).           -> quat_xyzw_to_wxyz
  * Isaac Gym root angular velocity is in the WORLD frame; the package needs BODY rates. -> w_world_to_body
  * The URDF joint zero and axis may differ from the package's (hanging pose, +y_body).  -> joint_sign / joint_offset
  * Forces: thrust along +z_body and the body torque are applied in the base LOCAL frame; wind in the ENV frame.
  * The label uses the COMMANDED rotor thrust averaged over the physics sub-steps (as on hardware, where the ESC
    command is known and the rotor state is not). Log the applied forces as well, for the convention check.
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from ...config import RobotConfig
from .adapter import SimAdapter

D64 = torch.float64
SEL = [0, 1, 2, 6, 7]


# ============================================================================ conversions (tested on the oracle side)
def quat_xyzw_to_wxyz(q):
    return torch.cat([q[..., 3:4], q[..., 0:3]], -1)


def quat_wxyz_to_xyzw(q):
    return torch.cat([q[..., 1:4], q[..., 0:1]], -1)


def rotmat_wxyz(q):
    from ...measurement import quat_to_rotmat
    return quat_to_rotmat(q)


def w_world_to_body(q_wxyz, w_world):
    R = rotmat_wxyz(q_wxyz)
    return (R.transpose(-1, -2) @ w_world.unsqueeze(-1)).squeeze(-1)


def tau_gen(x, u):
    """Generalized wrench [F_world (3), M_body (3), tau_arm (2)] of a command u = [T, M_b, tau_1, tau_2] at state x."""
    R = rotmat_wxyz(x[..., 6:10])
    return torch.cat([R[..., :, 2] * u[..., 0:1], u[..., 1:4], u[..., 4:6]], -1)


class IsaacAdapter(SimAdapter):
    """Template. `env` is your Aerial Gym environment (or a thin wrapper around gym/sim handles)."""

    def __init__(self, cfg: RobotConfig, B: int, env=None, joint_sign=(1.0, 1.0), joint_offset=(0.0, 0.0),
                 physics_dt: Optional[float] = None, device: str = "cpu"):
        self.cfg, self.B, self.env, self.device = cfg, B, env, device
        self.sub = cfg.substeps if physics_dt is None else int(round(cfg.dt / physics_dt))
        self.h = cfg.dt / self.sub
        self.js = torch.tensor(joint_sign, dtype=D64); self.jo = torch.tensor(joint_offset, dtype=D64)
        self.kp = torch.tensor(cfg.servo_kp, dtype=D64); self.kd = torch.tensor(cfg.servo_kd, dtype=D64)
        self.u_min = torch.tensor(cfg.u_min, dtype=D64); self.u_max = torch.tensor(cfg.u_max, dtype=D64)
        self._x = None

    # ------------------------------------------------------------------ TODO-ISAAC: simulator calls
    def _read_raw(self) -> Dict[str, torch.Tensor]:
        """Return the simulator's raw tensors for the B robots (any device; converted below):
            root_pos (B,3) world, root_quat_xyzw (B,4), root_linvel (B,3) world, root_angvel (B,3) WORLD,
            dof_pos (B,2), dof_vel (B,2) in the URDF's joint convention.
        Aerial Gym: gym.refresh_actor_root_state_tensor(sim); gym.refresh_dof_state_tensor(sim); then slice
        robot_state_tensor [:, 0:3], [:, 3:7], [:, 7:10], [:, 10:13] and dof_state_tensor[..., 0], [..., 1]."""
        raise NotImplementedError("TODO-ISAAC: read root and dof state tensors")

    def _apply(self, thrust: torch.Tensor, body_torque: torch.Tensor, joint_effort_urdf: torch.Tensor, wind: torch.Tensor):
        """Apply for ONE physics sub-step: thrust (B,) along +z of the base (LOCAL), body_torque (B,3) LOCAL,
        joint efforts (B,2) in the URDF convention, wind (B,3) world force on the base (ENV_SPACE).
        Aerial Gym: write robot_force_tensor / robot_torque_tensor for the base link and call
        gym.apply_rigid_body_force_tensors(sim, forces, torques, gymapi.LOCAL_SPACE) (wind separately in ENV_SPACE,
        or rotate it into the base frame first), and gym.set_dof_actuation_force_tensor(sim, efforts) with the
        arm joints in effort drive mode (stiffness = damping = 0 in the asset options).
        If your robot model applies per-rotor forces, allocate [T, M_b] to rotors with the mixer and log both.
        Rotor lag: if the simulator has a motor model, apply the COMMANDED values and let it lag; otherwise apply the
        first-order lag here (alpha = 1 - exp(-h / motor_tau)) as the oracle adapter does."""
        raise NotImplementedError("TODO-ISAAC: apply forces, torques, efforts")

    def _physics_step(self):
        """gym.simulate(sim); gym.fetch_results(sim, True)  (no rendering in data collection)."""
        raise NotImplementedError("TODO-ISAAC: one physics sub-step")

    def _set_tasks(self, tasks: Dict):
        """Apply per-env task parameters: base mass and inertia, link masses, drag (if your aero model has it),
        joint friction (dof_properties: friction / damping), rotor time constants, steady wind is applied in _apply.
        Aerial Gym: gym.get_actor_rigid_body_properties / set_actor_rigid_body_properties(env, actor, props,
        recomputeInertia=False) per env; gym.set_actor_dof_properties for friction. See the capability audit for
        the per-link-mass limitation (P3)."""
        raise NotImplementedError("TODO-ISAAC: task randomization")

    def _set_root_and_dofs(self, x0_wxyz: torch.Tensor, dof_pos_urdf, dof_vel_urdf):
        """Write the initial root state (xyzw quaternion, world angular velocity) and dof state, then refresh."""
        raise NotImplementedError("TODO-ISAAC: set initial state")

    def set_payload(self, payload: torch.Tensor) -> None:
        """Payload as a point mass at the gripper: change link 2's mass, CoM and inertia (parallel axis) with
        set_actor_rigid_body_properties at the pick and release instants. Check with robots/robot_setup/check_conventions.py
        (payload variant) that the total mass the dynamics see changes by exactly the payload."""
        raise NotImplementedError("TODO-ISAAC: payload attach / release")

    def nud(self) -> torch.Tensor:
        """True accelerations [v_dot world, w_dot body, a_ddot] at the start of the step (clean labels for
        meta-training only). Isaac Gym does not expose accelerations: use the finite difference of the velocities
        over ONE physics sub-step (h), taken in the first sub-step of the control period, and say so in the data
        card. Override if your simulator gives accelerations directly."""
        raise NotImplementedError("TODO-ISAAC: clean accelerations (see docstring)")

    # ------------------------------------------------------------------ package side (done)
    def reset(self, tasks, x0, thrust0=None):
        self._set_tasks(tasks)
        q_urdf = x0[:, 13:15] * self.js + self.jo
        self._set_root_and_dofs(x0, q_urdf, x0[:, 15:17] * self.js)
        self.motor_tau = torch.as_tensor(np.asarray(tasks["motor_tau"]), dtype=D64).view(-1, 1)
        self.u_act = torch.zeros(self.B, 6, dtype=D64)
        self.u_act[:, 0] = self.cfg.m_urdf * self.cfg.gravity if thrust0 is None else thrust0
        self._x = None

    def state(self):
        r = {k: torch.as_tensor(v).to("cpu", D64) for k, v in self._read_raw().items()}
        q = quat_xyzw_to_wxyz(r["root_quat_xyzw"]); q = q / q.norm(dim=-1, keepdim=True)
        a = (r["dof_pos"] - self.jo) * self.js; ad = r["dof_vel"] * self.js
        x = torch.cat([r["root_pos"], r["root_linvel"], q, w_world_to_body(q, r["root_angvel"]), a, ad], -1)
        self._x = x
        return x

    def step(self, u_cmd, q_d, dq_d, ext_force):
        x = self.state(); x_k = x.clone()
        alpha = torch.ones(self.B, 6, dtype=D64); alpha[:, :4] = (1.0 - torch.exp(-self.h / self.motor_tau)).expand(self.B, 4)
        u_avg = torch.zeros(self.B, 6, dtype=D64); out = {}
        for s in range(self.sub):
            u_s = u_cmd.clone()
            u_s[:, 4:6] = torch.max(torch.min(u_cmd[:, 4:6] + self.kp * (q_d - x[:, 13:15]) + self.kd * (dq_d - x[:, 15:17]),
                                              self.u_max[4:]), self.u_min[4:])
            self.u_act = self.u_act + alpha * (u_s - self.u_act)      # remove if the simulator models the rotor lag
            u_avg += u_s / self.sub
            if s == 0:
                out["u_first"] = u_s.clone(); out["tg8"] = tau_gen(x, u_s); out["tg8_applied"] = tau_gen(x, self.u_act)
                out["nud"] = self.nud()
            self._apply(self.u_act[:, 0], self.u_act[:, 1:4], self.u_act[:, 4:6] * self.js, ext_force)
            self._physics_step()
            x = self.state()
        tgi8 = tau_gen(x_k, u_avg)
        out["tgi8"] = tgi8; out["tau5"] = tgi8[:, SEL]
        return out
