"""Shared x500arm env construction, factored out of x500arm_trajectory_demo.py's __main__ so
Module 5's test and Module 6's real orchestration don't each re-derive the same careful
spawn/controller-tuning setup (env bounds, zero-tilt deterministic spawn, arm pre-tuck, bumped
attitude-rate gains -- all needed for the x500arm to hover stably at all, see the comments
inline below for the "why" on each, carried over from that earlier file).
"""

import os

# Isaac Gym MUST be imported before torch.
from isaacgym import gymapi  # noqa: E402
from aerial_gym.sim.sim_builder import SimBuilder  # noqa: E402
from aerial_gym.config.env_config.env_config_2ms import EnvCfg2Ms  # noqa: E402
from aerial_gym.registry.env_registry import env_config_registry  # noqa: E402
from aerial_gym.utils.helpers import get_args  # noqa: E402
import torch  # noqa: E402

ENV_SPACING = 1.25
ENV_Z_HALF_EXTENT = 5.0
FLIGHT_ALTITUDE_M = 2.0
ARM_FROZEN_JOINT = 2
DEMO_JOINT_STIFFNESS = [8.0, 4.0, 2.0]
# Arm joint damping. Was [1.5, 1.0, 0.5] until 2026-10-22, which made joints 2 and 3 CHATTER.
# The arm runs in effort mode: base_reconfigurable.call_arm_controller computes the PD torque
# explicitly every 2 ms physics substep, and an explicit damping term is unstable once
# damping * dt / inertia > 2. Joint 2 (~0.00094 kg m^2): 1.0 * 0.002 / 0.00094 = 2.1 -> its
# velocity flipped sign every step, slammed into the URDF 2.5 rad/s limit, torque +-2.5 N m
# (87% of logged steps; stable only while a payload added inertia). Joint 3 (gripper roll, held
# at 0): same, +-2.3 rad/s. MEASURED sweep (16 hovering drones per value, same arm sweep):
#   joint 2: damping >= 0.5 chatters, <= 0.35 clean (peak speed 0.42 rad/s = the commanded
#            sweep; tracking error 0.157 -> 0.019 rad at 0.25)
#   joint 3: 0.5 chatters, <= 0.1 still
# Every dataset collected before this date has the chatter in theta_dot, tau and the arm's
# reaction on the body.
DEMO_JOINT_DAMPING = [1.5, 0.25, 0.05]


def build_x500arm_env(num_envs: int, headless: bool = True, env_name_suffix: str = "default",
                      env_cfg_cls=None, spawn_altitude_m=FLIGHT_ALTITUDE_M):
    """Returns (env_manager, robot) with: zero-tilt deterministic spawn at spawn_altitude_m
    (default FLIGHT_ALTITUDE_M; architecture_v2's takeoff/landing mission spawns on the ground),
    arm pre-tucked to its neutral pose (not randomized), and attitude/rate gains bumped for the
    arm's added off-center mass -- without this the x500arm oscillates/diverges almost
    immediately (this was the actual root cause behind the "drone diverges instantly" issue
    from the original x500arm_trajectory_demo.py work).

    env_cfg_cls: optional replacement for EnvCfg2Ms. Exists so a caller that needs EXTRA ACTORS in
    the env -- currently only pick_and_drop_tasks, which spawns a rendered payload box per env --
    can supply its own env config WITHOUT mutating EnvCfg2Ms. That distinction matters: the lines
    below assign to EnvCfg2Ms.env.*, and EnvCfg2Ms is a shared CLASS, so mutating it here would
    silently reconfigure every other collector in this process. Everything after the env is built
    (spawn state, arm pre-tuck, controller gains) is applied identically regardless of which config
    was used, so the two paths cannot drift on the tuning that actually governs flight behaviour.
    """
    args = get_args()

    cfg_cls = EnvCfg2Ms if env_cfg_cls is None else env_cfg_cls
    cfg_cls.env.env_spacing = ENV_SPACING
    cfg_cls.env.lower_bound_min = [-ENV_SPACING, -ENV_SPACING, -ENV_Z_HALF_EXTENT]
    cfg_cls.env.lower_bound_max = [-ENV_SPACING, -ENV_SPACING, -ENV_Z_HALF_EXTENT]
    cfg_cls.env.upper_bound_min = [ENV_SPACING, ENV_SPACING, ENV_Z_HALF_EXTENT]
    cfg_cls.env.upper_bound_max = [ENV_SPACING, ENV_SPACING, ENV_Z_HALF_EXTENT]
    env_name = f"empty_env_2ms_{env_name_suffix}"
    if env_name not in env_config_registry.env_configs:
        env_config_registry.register(env_name, cfg_cls)

    env_manager = SimBuilder().build_env(
        sim_name="base_sim_2ms",
        env_name=env_name,
        robot_name="x500arm",
        controller_name="lee_position_control",
        args=None,
        device="cuda:0",
        num_envs=num_envs,
        headless=headless,
        use_warp=args.use_warp,
    )

    robot = env_manager.robot_manager.robot
    robot.cfg.disturbance.enable_disturbance = False

    min_init_state = list(robot.cfg.init_config.min_init_state)
    max_init_state = list(robot.cfg.init_config.max_init_state)
    for idx in (3, 4, 7, 8, 9, 10, 11, 12):
        min_init_state[idx] = 0.0
        max_init_state[idx] = 0.0
    min_init_state[5], max_init_state[5] = 0.0, 0.0
    init_ratio_z = (spawn_altitude_m + ENV_Z_HALF_EXTENT) / (2 * ENV_Z_HALF_EXTENT)
    min_init_state[2] = init_ratio_z
    max_init_state[2] = init_ratio_z
    robot.min_init_state = torch.tensor(min_init_state, device="cuda:0").expand(num_envs, -1).clone()
    robot.max_init_state = torch.tensor(max_init_state, device="cuda:0").expand(num_envs, -1).clone()

    pretuck_pose = torch.tensor([-1.57, 0.5, 0.0], device="cuda:0")
    pretuck_vel = torch.zeros(3, device="cuda:0")
    joint_init_state = torch.stack([pretuck_pose, pretuck_vel], dim=1)
    robot.joint_init_state_min = joint_init_state.expand(num_envs, -1, -1).clone()
    robot.joint_init_state_max = joint_init_state.expand(num_envs, -1, -1).clone()

    env_manager.reset()

    robot.joint_stiffness = torch.tensor(DEMO_JOINT_STIFFNESS, device="cuda:0").expand(num_envs, -1).clone()
    robot.joint_damping = torch.tensor(DEMO_JOINT_DAMPING, device="cuda:0").expand(num_envs, -1).clone()

    controller = robot.controller
    controller.K_pos_tensor_current[:] = torch.tensor([4.0, 4.0, 3.0], device="cuda:0")
    controller.K_linvel_tensor_current[:] = torch.tensor([4.0, 4.0, 4.0], device="cuda:0")
    controller.K_rot_tensor_current[:] = torch.tensor([2.2, 2.2, 1.0], device="cuda:0")
    controller.K_angvel_tensor_current[:] = torch.tensor([0.6, 0.6, 0.4], device="cuda:0")

    # -- Position-error integral, OFF BY DEFAULT again on explicit request -- REVERTED back to
    # plain P+D collection (set DDC_POS_INTEGRAL=1 to re-enable if ever wanted again). This WAS
    # validated to remove the ~0.48m mean altitude sag in the collected dataset (32-env A/B test:
    # mean(pos_err_z) 0.152m -> 0.007m), and a real 20k re-collection + modelv4 retrain was done
    # with it on -- but that retrained model showed a serious deployment-time issue (raw H_pred
    # output pinning near-constant/large rather than tracking real disturbance, saturating the
    # leaky integrator) that the ORIGINAL (pre-integral-fix) model does not exhibit. Reverting the
    # collection-side fix while that's unresolved. The integral code itself (base_lee_controller.py)
    # is untouched -- this only flips the default this project's own setup uses.
    if os.environ.get("DDC_POS_INTEGRAL", "0") == "1":
        controller.pos_int_dt = 1.0 / 100.0  # matches CollectionConfig.physics_rate_hz
        controller.K_pos_int_tensor_current[:] = torch.tensor([0.3, 0.3, 0.6], device="cuda:0")
        controller.pos_int_limit_mps = 2.0  # anti-windup clamp on the integral's accel contribution

    return env_manager, robot
