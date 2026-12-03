"""Robot and harness configuration for Meta-L v0.7.1.

Everything that depends on the physical robot lives here. The defaults reproduce the analytical oracle (the TRL
aerial manipulator) exactly, so the package can be checked against the frozen experiments. For Isaac Sim or
hardware, generate a config from the robot description (robots/robot_setup/make_tarot_config.py) and retrain (see README).

Structural assumptions (NOT configurable: changing them means a new regressor, i.e. a new architecture):
  * floating base + planar 2R arm, both joints rotating about the same body axis (joint_axis_body);
  * joint angles a = 0 is the "hanging" pose (arm along -z_body); positive a swings the arm toward -x_body;
  * state layout x = [p(3) world, v(3) world, q(4) wxyz body->world, w(3) body, a(2), adot(2)];
  * actuator command u = [T (N, along body z), M_b (3, N m, body frame), tau_1, tau_2 (N m)].
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Union


def _xyz(v) -> List[float]:
    v = [float(x) for x in v] if isinstance(v, (list, tuple)) else [float(v)] * 3
    assert len(v) == 3, v
    return v


@dataclass
class RobotConfig:
    name: str = "oracle_trl"
    # ---------------------------------------------------------------- timing
    dt: float = 0.01                 # control / estimation period (s)
    substeps: int = 4                # physics sub-steps per control period (servo PD runs here)
    gravity: float = 9.81
    # ---------------------------------------------------------------- kinematics (URDF)
    arm_mount_body: List[float] = field(default_factory=lambda: [0.0, 0.0, -0.08])
    joint_axis_body: List[float] = field(default_factory=lambda: [0.0, 1.0, 0.0])
    link1_length: float = 0.12       # mount -> elbow (m)
    link2_length: float = 0.16       # elbow -> gripper / payload point (m)
    link1_com: float = 0.05          # CoM distance along the link from its joint (m)
    link2_com: float = 0.10
    link_radius: float = 0.015       # for the cylinder inertia of the nominal links
    # Exact link parameters (optional; None = thin cylinder with the CoM on the link axis, the oracle's geometry).
    # Link frame = the package's link frame at a = 0 (both links hanging, frames aligned with the body).
    # CoM about the link's joint point (m); inertia about the CoM, [xx, xy, xz, yy, yz, zz] (kg m^2), scaled with the
    # link mass when a task randomizes it.
    link1_com_vec: Optional[List[float]] = None
    link1_inertia_com: Optional[List[float]] = None
    link2_com_vec: Optional[List[float]] = None
    link2_inertia_com: Optional[List[float]] = None
    # Simulator asset (adapters only; None = the adapter's default). Aerial Gym: path to the robot URDF.
    urdf: Optional[str] = None
    # Max commanded arm joint speed (rad/s) in the reference trajectories; None = unchanged (oracle). For robots whose
    # joints have a hard velocity limit: the arm channel of every reference is scaled about its mean pose so that
    # max |dq_d| <= arm_speed_max (q, dq, ddq scaled together, no extra random draws).
    arm_speed_max: Optional[float] = None
    # ---------------------------------------------------------------- nominal inertial parameters (URDF)
    base_mass: float = 2.20
    base_com_body: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    base_inertia: List[float] = field(default_factory=lambda: [0.035, 0.035, 0.06])   # diag, body frame (kg m^2)
    link1_mass: float = 0.22
    link2_mass: float = 0.30
    # ---------------------------------------------------------------- nominal dissipation (datasheet) = K_nom
    # Drag: one value for all three body axes, or [x, y, z] (Aerial Gym's x500arm has z quadratic drag 0.5 vs 0.3 in x/y).
    linear_drag: Union[float, List[float]] = 0.2       # N s/m, per body axis
    quadratic_drag: Union[float, List[float]] = 0.08   # N s^2/m^2
    angular_damping: float = 0.03    # N m s/rad (simulators only; not a model row)
    joint_viscous: float = 0.025     # N m s/rad
    joint_coulomb: float = 0.015     # N m
    eps_fric: float = 0.05           # rad/s, Coulomb smoothing tanh(adot / eps)
    # ---------------------------------------------------------------- adaptation scales and bounds (frozen v0.7.1)
    pi_scale: Dict[str, float] = field(default_factory=lambda: dict(mass=0.3, first_moment=0.03, inertia=0.003, wind=1.0))
    p_scale: float = 0.3             # kg per unit of the payload coordinate
    payload_max: float = 1.5         # kg, hard clip upper bound (lower bound 0)
    mass_lo_factor: float = 0.8      # total mass lower bound = factor * URDF total
    # ---------------------------------------------------------------- sensor model (simulation only) and filters
    sensor: Dict[str, float] = field(default_factory=lambda: dict(
        gyro_rad_s=0.005, accel_m_s2=0.3, accel_lpf_hz=30.0, servo_vel_rad_s=0.02, servo_pos_rad=0.002,
        mocap_pos_m=0.002, mocap_vel_m_s=0.03, kf_jerk=0.3, wdot_lag_steps=15))
    fir_taps: int = 48
    # ---------------------------------------------------------------- controller (harness; tuned on references only)
    lam: List[float] = field(default_factory=lambda: [1.5, 1.5, 1.5, 0.0, 0.0])
    kd: List[float] = field(default_factory=lambda: [4.0, 4.0, 4.0, 0.0, 0.0])
    asmc_gamma: float = 5.0
    asmc_kappa: float = 0.5
    asmc_phi: float = 0.5            # boundary layer (m/s)
    asmc_smax: float = 1.0           # max adaptive switching gain (m/s^2)
    servo_kp: List[float] = field(default_factory=lambda: [3.0, 2.5])
    servo_kd: List[float] = field(default_factory=lambda: [0.15, 0.1])
    att_kR: List[float] = field(default_factory=lambda: [64.0, 64.0, 25.0])
    att_kw: List[float] = field(default_factory=lambda: [12.0, 12.0, 8.0])
    att_kiR: List[float] = field(default_factory=lambda: [20.0, 20.0, 5.0])
    att_i_clamp: float = 0.5
    att_payload_guess: float = 0.15  # payload assumed by the attitude loop's nominal model
    u_min: List[float] = field(default_factory=lambda: [0.0, -4.0, -4.0, -2.0, -3.0, -3.0])
    u_max: List[float] = field(default_factory=lambda: [60.0, 4.0, 4.0, 2.0, 3.0, 3.0])
    divergence_m: float = 5.0        # abort a rollout when any position error exceeds this
    # Provenance of the robot numbers (written by the config generator; adapters check it). None = hand-written config.
    source: Optional[Dict[str, str]] = None

    # ---------------------------------------------------------------- derived
    @property
    def m_urdf(self) -> float:
        return self.base_mass + self.link1_mass + self.link2_mass

    @property
    def mass_bounds(self):
        return self.mass_lo_factor * self.m_urdf, self.m_urdf + self.payload_max

    @property
    def linear_drag_xyz(self) -> List[float]:
        return _xyz(self.linear_drag)

    @property
    def quadratic_drag_xyz(self) -> List[float]:
        return _xyz(self.quadratic_drag)

    @property
    def k_nom(self) -> List[float]:
        return self.linear_drag_xyz + self.quadratic_drag_xyz + [self.joint_viscous] * 2 + [self.joint_coulomb] * 2

    # ---------------------------------------------------------------- io
    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=1)

    @staticmethod
    def from_json(path: str) -> "RobotConfig":
        with open(path) as f:
            d = json.load(f)
        d = {k: v for k, v in d.items() if not k.startswith("_")}
        return RobotConfig(**d)
