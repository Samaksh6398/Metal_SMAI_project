"""Core plant dynamics and physical modeling engine.

Provides vectorized PyTorch dynamics models representing the aerial manipulator:
- Coupled high-fidelity reference ("Oracle") model (8x8 inertia matrix, reaction wrenches, variable payload)
- Decoupled simplified baseline ("Nominal") model f_nom(x, u)
- SO(3) Hamilton quaternion algebra and retraction-based numerical integrators (RK4, RK2, Euler)
"""

from __future__ import annotations

from aerial_manip.dynamics.parameters import (
    STATE_DIM,
    CONTROL_DIM,
    GEN_VEL_DIM,
    DEFAULT_DTYPE,
    DEFAULT_GRAVITY,
    NominalParams,
    SystemParams,
    ModelParams,
    ActuatorLimits,
)
from aerial_manip.dynamics.quaternion import (
    skew_torch,
    skew_np,
    quat_normalize_torch,
    quat_normalize_np,
    quat_canonicalize_np,
    quat_conj_torch,
    quat_conj_np,
    quat_mul_torch,
    quat_mul_np,
    quat_to_rotmat_torch,
    quat_to_rotmat_np,
    rotvec_to_quat_torch,
    rotvec_to_quat_np,
    quat_to_rotvec_torch,
    quat_to_rotvec_np,
    rotmat_to_quat_torch,
    rotmat_to_quat_np,
    attitude_error_rotvec_np,
    quat_derivative_torch,
    quat_derivative_np,
    quat_increment_torch,
    quat_increment_np,
    quat_align_torch,
    quat_align_np,
    so3_exp_torch,
    so3_right_jacobian_torch,
    so3_right_jacobian_np,
    yaw_from_quat_np,
    tilt_angle_np,
    project_state_torch,
    project_state_np,
    add_residual_torch,
    add_residual_np,
    additive_state_residual_np,
    state_boxplus_torch,
    state_boxplus_np,
    state_boxminus_torch,
    state_boxminus_np,
)
from aerial_manip.dynamics.integrator import (
    rk4_step,
    rk2_step,
    euler_step,
    integrate_rollout,
)
from aerial_manip.dynamics.nominal import (
    DecoupledNominalDynamics,
    NominalDynamics,
    DecoupledNominalModel,
)
from aerial_manip.dynamics.oracle import (
    CoupledOracleDynamics,
    OracleDynamics,
    OracleAerialManipulator,
)

__all__ = [
    # Parameters & constants
    "STATE_DIM",
    "CONTROL_DIM",
    "GEN_VEL_DIM",
    "DEFAULT_DTYPE",
    "DEFAULT_GRAVITY",
    "NominalParams",
    "SystemParams",
    "ModelParams",
    "ActuatorLimits",
    # Models
    "CoupledOracleDynamics",
    "OracleDynamics",
    "OracleAerialManipulator",
    "DecoupledNominalDynamics",
    "NominalDynamics",
    "DecoupledNominalModel",
    # Integrators
    "rk4_step",
    "rk2_step",
    "euler_step",
    "integrate_rollout",
    # Quaternion & SO(3) PyTorch
    "skew_torch",
    "quat_normalize_torch",
    "quat_conj_torch",
    "quat_mul_torch",
    "quat_to_rotmat_torch",
    "rotvec_to_quat_torch",
    "quat_to_rotvec_torch",
    "rotmat_to_quat_torch",
    "quat_derivative_torch",
    "quat_increment_torch",
    "quat_align_torch",
    "so3_exp_torch",
    "so3_right_jacobian_torch",
    "project_state_torch",
    "add_residual_torch",
    "state_boxplus_torch",
    "state_boxminus_torch",
    # Quaternion & SO(3) NumPy
    "skew_np",
    "quat_normalize_np",
    "quat_canonicalize_np",
    "quat_conj_np",
    "quat_mul_np",
    "quat_to_rotmat_np",
    "rotvec_to_quat_np",
    "quat_to_rotvec_np",
    "rotmat_to_quat_np",
    "attitude_error_rotvec_np",
    "quat_derivative_np",
    "quat_increment_np",
    "quat_align_np",
    "so3_right_jacobian_np",
    "yaw_from_quat_np",
    "tilt_angle_np",
    "project_state_np",
    "add_residual_np",
    "additive_state_residual_np",
    "state_boxplus_np",
    "state_boxminus_np",
]
