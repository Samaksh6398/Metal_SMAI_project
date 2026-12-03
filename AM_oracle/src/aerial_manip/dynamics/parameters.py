"""Physical constants, model parameter dataclasses, and operational limits.

Authoritative parameter definitions for:
- Coupled high-fidelity reference plant ("Oracle"): SystemParams / ModelParams
- Decoupled simplified baseline model ("Nominal"): NominalParams
- Actuator, joint, and kinematic operational bounds: ActuatorLimits
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple
import numpy as np
import torch

STATE_DIM: int = 17
CONTROL_DIM: int = 6
GEN_VEL_DIM: int = 8
QUAT_START: int = 6
QUAT_END: int = 10
DEFAULT_DTYPE: torch.dtype = torch.float64
DEFAULT_GRAVITY: float = 9.81


@dataclass(frozen=True)
class NominalParams:
    """Deliberately simplified parameter profile for the decoupled nominal model.

    Retains known static base+arm mass (2.72 kg) and a frozen representative
    payload estimate (0.28 kg), yielding a constant total nominal mass of 3.00 kg.
    Base inertia is frozen and diagonal; cross-coupling terms are omitted.
    """

    base_plus_arm_mass_no_payload: float = 2.72
    payload_mass_est: float = 0.28
    gravity: float = DEFAULT_GRAVITY

    # Fixed approximate body inertia (kg*m^2); arm-configuration dependence omitted
    inertia_xx: float = 0.100
    inertia_yy: float = 0.100
    inertia_zz: float = 0.060

    # Weak linear dissipative terms
    linear_drag: float = 0.12
    angular_damping: float = 0.020

    # Fixed-base planar 2R arm parameters
    link1_mass: float = 0.22
    link2_mass: float = 0.30
    link1_length: float = 0.12
    link2_length: float = 0.16
    link1_com: float = 0.05
    link2_com: float = 0.10
    joint_viscous_friction: float = 0.020

    @property
    def total_mass(self) -> float:
        """Constant total nominal mass (kg) = 3.00 kg."""
        return self.base_plus_arm_mass_no_payload + self.payload_mass_est

    @property
    def inertia_matrix(self) -> np.ndarray:
        """Diagonal inertia matrix as a NumPy array (3, 3)."""
        return np.diag([self.inertia_xx, self.inertia_yy, self.inertia_zz])

    def inertia_tensor(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = DEFAULT_DTYPE
    ) -> torch.Tensor:
        """Diagonal inertia tensor as a PyTorch tensor (3, 3)."""
        return torch.diag(
            torch.tensor(
                [self.inertia_xx, self.inertia_yy, self.inertia_zz],
                dtype=dtype,
                device=device,
            )
        )


@dataclass(frozen=True)
class SystemParams:
    """High-fidelity parameter profile for the coupled Oracle plant model.

    Matches archive.oracle_model.ModelParams identically.
    """

    base_mass: float = 2.20
    link1_mass: float = 0.22
    link2_mass: float = 0.30
    link1_length: float = 0.12
    link2_length: float = 0.16
    link1_com: float = 0.05
    link2_com: float = 0.10
    gravity: float = DEFAULT_GRAVITY

    # Quadrotor base inertia components (kg*m^2)
    base_inertia_xx: float = 0.035
    base_inertia_yy: float = 0.035
    base_inertia_zz: float = 0.060
    arm_mount_z: float = -0.08
    link_radius: float = 0.015

    # Parasitic and dissipative terms in reference plant
    linear_drag: float = 0.20
    quadratic_drag: float = 0.08
    angular_damping: float = 0.03
    joint_viscous_friction: float = 0.025
    joint_coulomb_friction: float = 0.015

    @property
    def base_inertia(self) -> np.ndarray:
        """Base diagonal inertia matrix as NumPy array (3, 3)."""
        return np.diag([self.base_inertia_xx, self.base_inertia_yy, self.base_inertia_zz])

    def base_inertia_tensor(
        self, device: torch.device | str = "cpu", dtype: torch.dtype = DEFAULT_DTYPE
    ) -> torch.Tensor:
        """Base diagonal inertia tensor as PyTorch tensor (3, 3)."""
        return torch.diag(
            torch.tensor(
                [self.base_inertia_xx, self.base_inertia_yy, self.base_inertia_zz],
                dtype=dtype,
                device=device,
            )
        )

    @property
    def no_payload_mass(self) -> float:
        """Total mass without payload (kg) = 2.72 kg."""
        return self.base_mass + self.link1_mass + self.link2_mass

    def total_mass(self, payload_mass: float = 0.0) -> float:
        """Total mass including payload (kg)."""
        return self.no_payload_mass + float(payload_mass)


# Backward-compatibility alias
ModelParams = SystemParams


@dataclass(frozen=True)
class ActuatorLimits:
    """Operational actuator limits and kinematic bounding constraints."""

    thrust_min: float = 0.0
    thrust_max: float = 60.0
    body_moment_max: Tuple[float, float, float] = (4.0, 4.0, 2.0)
    arm_torque_max: Tuple[float, float] = (0.80, 0.80)
    joint_position_min: Tuple[float, float] = (-np.pi, -np.pi)
    joint_position_max: Tuple[float, float] = (np.pi, np.pi)
    joint_velocity_max: Tuple[float, float] = (10.0, 10.0)
