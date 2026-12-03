"""Simulator adapter interface. Everything simulator-specific sits behind this class; the runtime, the harness, the
logger and the dataset builder only talk to it.

Conventions every adapter must honour (check them with robots/robot_setup/check_conventions.py before anything else):
  state x (B,17) = [p (world, m), v (world, m/s), q (wxyz, body->world), w (body, rad/s), a (rad), adot (rad/s)]
  a = 0 is the hanging pose (arm along -z_body), positive a swings toward -x_body, both joints about +y_body
  command u (B,6) = [T (N, along +z_body), M_b (N m, body), tau_1, tau_2 (N m, joint feed-forward)]
  the servo PD tau = tau_ff + Kp (q_d - a) + Kd (dq_d - adot) runs inside the adapter at every physics sub-step
  ext_force (B,3): world-frame force on the base (wind), held over the control period
  step() returns, for the control period (t_k, t_k+1] that it just simulated:
     tau5   (B,5)  generalized force applied on the model rows: [R e_z T_avg (world, 3), tau_1_avg, tau_2_avg],
                   averaged over the sub-steps, with R the attitude at t_k and the COMMANDED (not lagged) rotor thrust
     u_first(B,6)  command applied at the first sub-step (feed-forward + servo PD)
     tg8    (B,8)  generalized wrench [F_world, M_b, tau_arm] of u_first at t_k   (dataset label H_true)
     nud    (B,8)  true accelerations [v_dot (world), w_dot (body), a_ddot] at t_k (dataset; clean labels)
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Optional

import torch

from ...config import RobotConfig
from ...controller import BaseInertiaID


class SimAdapter(ABC):
    cfg: RobotConfig
    B: int

    @abstractmethod
    def reset(self, tasks: Dict, x0: torch.Tensor, thrust0: Optional[float] = None) -> None:
        """Apply the task parameters (masses, inertias, drag, friction, rotor lag, payload) and the initial state."""

    @abstractmethod
    def state(self) -> torch.Tensor:
        """True state (B,17), float64."""

    @abstractmethod
    def set_payload(self, payload: torch.Tensor) -> None:
        """Payload mass (B,) rigidly attached at the gripper point (pick > 0, release = 0)."""

    @abstractmethod
    def step(self, u_cmd: torch.Tensor, q_d: torch.Tensor, dq_d: torch.Tensor, ext_force: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Simulate one control period. Returns dict(tau5, u_first, tg8, nud) as described in the module docstring."""

    # ------------------------------------------------------------------ optional
    def attitude_id(self):
        """Inverse dynamics used by the attitude loop. Default: rigid base inertia from the config."""
        return BaseInertiaID(self.cfg)

    def mass_matrix_rows(self, X: torch.Tensor) -> Optional[torch.Tensor]:
        """True 5x5 inertia of the model rows along a logged trajectory (B,N,5,5), if the simulator exposes it."""
        return None
