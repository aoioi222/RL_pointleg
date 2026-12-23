"""State, commands, observations and rewards for the stepping-stone task."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math

import numpy as np
import torch

from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.recorder_manager import RecorderTerm
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommandCfg
from mjlab.utils.lab_api.math import matrix_from_quat

from .commands import UniformThresholdVelocityCommand
from .elevation import deadband_cost
from .fixed_stone_gait import HOLD, FixedStoneGait
from .leg_follow import (
    FOLLOW_AIR_TIME_S, FOLLOW_BODY_PROGRESS_M, FOLLOW_ENTRY_DISTANCE_M,
    FOLLOW_STONE_DISTANCE_M, LegFollowTracker,
)
from .swing_speed import SwingSpeedTracker
from .startup_hold import (
    STARTUP_CONTACT_GRACE_S, STARTUP_HOLD_MAX_UP_M, STARTUP_HOLD_MAX_XY_M,
    STARTUP_HOLD_S, StartupFourFootHold,
)
from ..robot_cfg import FOOT_BODY_NAMES, FOOT_SITE_NAMES, LEG_NAMES
from ..terrains.stepping_stones import (
    COMPETITION_STONE_COUNT, MAX_STONES, PLATFORM_HEIGHT, PLATFORM_SIZE, SteppingStonesTerrainCfg, right_platform_start, stone_centers,
)


GROUND_CONTACT_Z_TOL = 0.025
TOP_CONTACT_Z_TOL = 0.030
TOP_EDGE_TOL = 0.003
LANDING_EDGE_MARGIN = 0.03
EXIT_FIRST_LANDING_MIN_M = 0.05
EXIT_FIRST_LANDING_MAX_M = 0.20
MIN_TOP_NORMAL_Z = 0.7
STONE_CONTACT_TIME_S = 0.020
EXIT_CONTACT_TIME_S = 0.080
EXIT_TOP_CONFIRM_S = 0.040
EXIT_FRONT_ALIGNMENT_TOL_M = 0.03
EXIT_FRONT_ALIGNMENT_ZERO_M = 0.40
EXIT_FRONT_ADJUST_WINDOW_S = 0.50
EXIT_REAR_ALIGNMENT_TOL_M = 0.02
EXIT_REAR_ALIGNMENT_ZERO_M = 0.08
EXIT_FL_RETREAT_TOL_M = 0.03
EXIT_RR_OVERSHOOT_TOL_M = 0.05
EXIT_FOOT_PLACEMENT_COST_SCALE_M = 0.07
EXIT_FLOOR_CONFIRM_S = EXIT_TOP_CONFIRM_S
EXIT_FLOOR_LENGTH_M = 1.20
EXIT_SETTLE_TIME_S = 1.00
EXIT_SETTLE_TIMEOUT_S = 5.0
EXIT_APPROACH_SPEED_MPS = 0.10
# Negative lead starts braking inside the exit platform.
EXIT_BRAKE_LEAD_M = -0.135
EXIT_MAX_COMMAND_DECEL_MPS2 = 0.80
EXIT_SUPPORT_GRACE_S = 0.20
EXIT_DIAGNOSTIC_KEYS = (
    "braking_started", "brake_start_speed_mps", "zero_reached", "zero_command_speed_mps", "four_support_rate",
    "rear_load_ratio", "rear_load_valid", "com_margin_m", "com_margin_valid",
    "two_or_fewer_support_s", "peak_roll_deg", "peak_forward_pitch_rate",
    "fr_max_lateral_error_m", "hold_tilt_deg", "hold_front_x_gap_m", "hold_width_excess_m",
    "lock_fr_lag_m", "hold_front_aligned",
)
EXIT_FOOT_SPEED_MPS = 0.05
EXIT_HEIGHT_TOL_M = 0.06
EXIT_TILT_TOL_RAD = math.radians(15.0)
EXIT_CENTER_TOLERANCE_M = 0.03
EXIT_CENTER_COST_SCALE_M = 0.09
EXIT_BALANCE_TILT_TOL_RAD = math.radians(10.0)
EXIT_BALANCE_TILT_COST_SCALE_RAD = math.radians(15.0)
EXIT_FORWARD_FALL_PITCH_RAD = math.radians(45.0)
EXIT_LINEAR_SPEED_MPS = 0.05
EXIT_ANGULAR_SPEED_RADPS = 0.20
SPAWN_X = 0.33
FOOT_RADIUS = 0.025
STANDSTILL_PROGRESS = 0.02
STEPPING_FORWARD_SPEED_RANGE = (0.35, 0.45)
FORWARD_STEP_CONFIRM_S = 0.04
FIRST_STONE_WAIT_S = 1.0
EXIT_SURFACE = MAX_STONES + 1
EXIT_FLOOR_SURFACE = EXIT_SURFACE + 1
SUPPORT_HANDOFF_CONFIRM_S = 0.02
STARTUP_RISE_WINDOW_S = 1.0
# Midpoint of the front hip abduction pivots in the base frame.
STARTUP_FRONT_X = 0.32826
STARTUP_FRONT_Z = 0.054
KNEE_MIN_FLEXION_RAD = math.radians(20.0)
KNEE_REVERSE_FULL_RAD = math.radians(5.0)
LANDING_REACH_MARGIN_M = 0.02
LANDING_REACH_SCALE_M = 0.08
BODY_PROGRESS_SPEED_TAU_S = 0.20
STANCE_SLIP_TOLERANCE_MPS = 0.05
STANCE_LATERAL_SCALE_MPS = 0.15
LOW_CLEARANCE_M = 0.04
LOW_CLEARANCE_SPEED_TOL_MPS = 0.03
LOW_CLEARANCE_FULL_SPEED_MPS = 0.15
GAP_CLEARANCE_M = 0.05
GAP_EDGE_MARGIN_M = 0.02
GAP_DESCENT_FULL_MPS = 0.40
EXIT_APPROACH_CLEARANCE_M = 0.06
SWING_PEAK_M = 0.10
EXIT_APPROACH_MARGIN_M = 0.05
SWING_BACKTRACK_TOL_M = 0.02
SWING_BACKTRACK_SCALE_M = 0.06
HIP_ABDUCTION_SYMMETRY_TOLERANCE_DEG = 8.0
HIP_ABDUCTION_SYMMETRY_SCALE_DEG = 12.0
FOOT_ROW_TOLERANCE_M = 0.04
FOOT_ROW_SCALE_M = 0.08
JOINT_LIMIT_MARGIN_RAD = 0.02
NO_FORWARD_STEP_GRACE_S = 1.0
RIGHT_REAR_FOLLOW_GRACE_S = 1.0
MIN_FOOT_SUPPORT_N = 8.0
SHIN_SUPPORT_N = 8.0
SHIN_IMPACT_N = 25.0
SHIN_CONFIRM_S = 0.02
SUPPORT_PROGRESS_INFO_KEY = "pointleg_stepping_support_progress"
FREE_GAIT_INFO_KEY = "pointleg_stepping_free_gait_v1"


class LeftFrontFirstStoneSupport:
    """Hold right-front support until the left-front foot loads the first stone."""

    def __init__(self, num_envs, device):
        self.released = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.expired = torch.zeros_like(self.released)
        self.right_front_ready = torch.zeros_like(self.released)
        self.violation_active = torch.zeros_like(self.released)
        self.early_step_event = torch.zeros_like(self.released)
        self.early_steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.recovery_substeps = torch.zeros_like(self.early_steps)
        self.recovery_surface = torch.full_like(self.early_steps, -1)
        self.right_front_start_position = torch.full((num_envs, 3), torch.nan, device=device)
        self.age_s = torch.zeros(num_envs, device=device)
        self.violation_time_s = torch.zeros_like(self.age_s)

    def reset(self, env_ids=None, *, right_front_position=None):
        ids = slice(None) if env_ids is None else env_ids
        for buffer in (self.released, self.expired, self.right_front_ready, self.violation_active, self.early_step_event,
                       self.early_steps, self.recovery_substeps, self.age_s, self.violation_time_s):
            buffer[ids] = 0
        self.right_front_start_position[ids] = torch.nan if right_front_position is None else right_front_position
        self.recovery_surface[ids] = -1

    @property
    def waiting(self):
        return ~(self.released | self.expired)

    def update(self, surface, effective_support, confirmed_landing, active, physics_dt, *, right_front_position=None):
        left_front = LEG_NAMES.index("fl")
        right_front = LEG_NAMES.index("fr")
        self.released |= (active & confirmed_landing[:, left_front]
                          & effective_support[:, left_front] & (surface[:, left_front] == 1))
        # Stop enforcing entry support once the first transfer has passed, even if FL missed stone one.
        passed = (confirmed_landing[:, right_front] & (surface[:, right_front] >= 2)
                  | confirmed_landing[:, left_front] & (surface[:, left_front] >= 3))
        self.expired |= active & self.waiting & (passed | (self.age_s >= FIRST_STONE_WAIT_S - 1e-6))
        waiting = active & self.waiting
        self.age_s += waiting.float() * physics_dt
        moved = torch.zeros_like(waiting)
        if right_front_position is not None:
            displacement = right_front_position - self.right_front_start_position
            moved = torch.isfinite(displacement).all(dim=1) & (
                (torch.linalg.vector_norm(displacement[:, :2], dim=1) > 0.02)
                | (displacement[:, 2] > 0.01)
            )
        entry_support = effective_support[:, right_front] & (surface[:, right_front] == 0)
        self.right_front_ready |= waiting & (
            entry_support | moved | (self.age_s >= 0.10 - 1.0e-6)
        )
        premature = waiting & self.right_front_ready & ~entry_support
        self.early_step_event.copy_(premature & ~self.violation_active)
        self.early_steps += self.early_step_event.long()
        self.violation_active |= premature
        recovery_steps = math.ceil(FORWARD_STEP_CONFIRM_S / physics_dt)
        self.recovery_substeps.masked_fill_(self.recovery_surface != surface[:, right_front], 0)
        self.recovery_surface.copy_(surface[:, right_front])
        self.recovery_substeps.add_(1).clamp_max_(recovery_steps).masked_fill_(~(waiting & entry_support), 0)
        self.violation_active &= self.waiting & (self.recovery_substeps < recovery_steps)
        violation = waiting & self.violation_active & ~entry_support
        self.violation_time_s += violation.float() * physics_dt
        return violation


class LeftFrontHandoff:
    """Track confirmed support surfaces, forward steps and left-front eligibility."""

    def __init__(self, num_envs, device):
        self.first_right_rear_step_complete = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.left_front_blocked = torch.zeros_like(self.first_right_rear_step_complete)
        self.right_rear_follow_pending = torch.zeros_like(self.first_right_rear_step_complete)
        self.right_rear_step_credit = torch.zeros_like(self.first_right_rear_step_complete)
        self.left_front_follow_blocked = torch.zeros_like(self.first_right_rear_step_complete)
        self.loaded_substeps = torch.zeros(num_envs, len(LEG_NAMES), dtype=torch.long, device=device)
        self.loading_surface = torch.full_like(self.loaded_substeps, -1)
        self.last_surface = torch.full_like(self.loaded_substeps, -1)
        self.last_rewarded_surface = torch.full_like(self.loaded_substeps, -1)
        self.left_front_route_surface = torch.full_like(self.loaded_substeps[:, 0], -1)

    def reset(self, env_ids):
        for buffer in (self.first_right_rear_step_complete, self.left_front_blocked, self.loaded_substeps,
                       self.right_rear_follow_pending, self.right_rear_step_credit, self.left_front_follow_blocked):
            buffer[env_ids] = 0
        for buffer in (self.loading_surface, self.last_surface, self.last_rewarded_surface, self.left_front_route_surface):
            buffer[env_ids] = -1

    def left_front_target_surface(self, left_stones):
        origin = self.left_front_route_surface
        surfaces = torch.arange(1, left_stones.shape[1] + 1, device=origin.device)
        ahead = left_stones & (surfaces > origin[:, None])
        next_left_stone = torch.where(ahead, surfaces, EXIT_SURFACE).amin(dim=1)
        return torch.where(origin >= 0, next_left_stone, EXIT_SURFACE)

    def update(self, surface, effective_support, active, physics_dt, *, traversing, left_front_target=EXIT_SURFACE):
        stable = math.ceil(FORWARD_STEP_CONFIRM_S / physics_dt)
        self.loaded_substeps.masked_fill_(self.loading_surface != surface, 0)
        self.loading_surface.copy_(surface)
        self.loaded_substeps.add_(1).clamp_max_(stable).masked_fill_(~effective_support, 0)
        stable_support = self.loaded_substeps >= stable
        has_origin = self.last_surface >= 0
        forward_step = active[:, None] & stable_support & has_origin & (surface > self.last_surface)
        initial_support = ~has_origin & (self.loaded_substeps >= math.ceil(STONE_CONTACT_TIME_S / physics_dt))
        confirmed_support = active[:, None] & (initial_support | stable_support)
        self.last_surface.copy_(torch.where(confirmed_support, surface, self.last_surface))
        left_front_on_route = confirmed_support[:, 0] & (surface[:, 0] <= left_front_target)
        self.left_front_route_surface.copy_(torch.where(left_front_on_route, surface[:, 0], self.left_front_route_surface))
        self.first_right_rear_step_complete |= forward_step[:, 3]

        holding = active & self.first_right_rear_step_complete & ~stable_support[:, 3]
        violation = holding & (surface[:, 0] < 0) & ~self.left_front_blocked
        blocked_landing = self.left_front_blocked | violation
        self.left_front_blocked.copy_(blocked_landing & ~stable_support[:, 0])
        blocked_landing |= surface[:, 0] > left_front_target
        rewarded_step = forward_step & (surface > self.last_rewarded_surface)

        right_rear_step = rewarded_step[:, 3]
        waiting_for_rear = traversing & self.right_rear_follow_pending & ~right_rear_step
        too_early = waiting_for_rear & ((surface[:, 0] < 0) | (surface[:, 0] > self.last_rewarded_surface[:, 0]))
        follow_blocked = traversing & (self.left_front_follow_blocked | too_early)
        self.left_front_follow_blocked.copy_(follow_blocked & ~stable_support[:, 0])
        blocked_landing |= follow_blocked

        rewarded_step[:, 0] &= ~blocked_landing
        left_front_step = rewarded_step[:, 0]
        rear_credit = self.right_rear_step_credit | (right_rear_step & ~self.right_rear_follow_pending)
        needs_follow = waiting_for_rear | (left_front_step & ~rear_credit)
        self.right_rear_follow_pending.copy_(traversing & needs_follow & (self.last_surface[:, 3] != EXIT_SURFACE))
        self.right_rear_step_credit.copy_(traversing & rear_credit & ~left_front_step)

        self.last_rewarded_surface.copy_(torch.where(rewarded_step, surface, self.last_rewarded_surface))
        return holding, violation, blocked_landing, rewarded_step

    def support_progress(self, physics_dt):
        return self.loaded_substeps / math.ceil(FORWARD_STEP_CONFIRM_S / physics_dt)


def _ids(env, env_ids):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[slice(None) if env_ids is None else env_ids]
    return env_ids.to(device=env.device, dtype=torch.long)


def _geometry_tables(env):
    generator = env.scene.terrain.cfg.terrain_generator
    difficulties = np.linspace(*generator.difficulty_range, generator.num_rows)
    centers, exit_starts, half_sizes, stone_counts = [], [], [], []
    for cfg in generator.sub_terrains.values():
        counts, gaps = zip(*(cfg.count_and_gap(difficulty) for difficulty in difficulties))
        # Fill every observation slot and mask inactive stones separately.
        centers.append([stone_centers(MAX_STONES, gap, size=cfg.stone_size) for gap in gaps])
        exit_starts.append([right_platform_start(count, gap, size=cfg.stone_size) for count, gap in zip(counts, gaps)])
        half_sizes.append(cfg.stone_size / 2)
        stone_counts.append(counts)
    return (
        torch.as_tensor(np.asarray(centers), dtype=torch.float32, device=env.device),
        torch.tensor(exit_starts, dtype=torch.float32, device=env.device),
        torch.tensor(half_sizes, dtype=torch.float32, device=env.device),
        torch.tensor(stone_counts, device=env.device),
    )


def _state(env):
    if hasattr(env, "_stepping_stones"):
        return env._stepping_stones
    device = env.device
    zeros = lambda: torch.zeros(env.num_envs, device=device)
    robot = env.scene["robot"]
    foot_site_ids = []
    for site_name in FOOT_SITE_NAMES:
        ids, _ = robot.find_sites(site_name)
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one foot site named '{site_name}'.")
        foot_site_ids.append(ids[0])
    contact_sensor = env.scene["stepping_foot_contact"]
    right_rear_hip_pitch_ids, _ = robot.find_joints("rr_hip_pitch_joint")
    if len(right_rear_hip_pitch_ids) != 1:
        raise ValueError("Expected exactly one right-rear hip pitch joint.")
    hip_abduction_ids = []
    hip_pitch_ids = []
    knee_ids = []
    knee_body_ids = []
    hip_body_ids = []
    for leg in LEG_NAMES:
        ids, _ = robot.find_joints(f"{leg}_hip_abduction_joint")
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one hip abduction joint for '{leg}'.")
        hip_abduction_ids.append(ids[0])
        hip_pitch, _ = robot.find_joints(f"{leg}_hip_pitch_joint")
        if len(hip_pitch) != 1:
            raise ValueError(f"Expected exactly one hip pitch joint for '{leg}'.")
        hip_pitch_ids.append(hip_pitch[0])
        knee, _ = robot.find_joints(f"{leg}_knee_joint")
        if len(knee) != 1:
            raise ValueError(f"Expected exactly one knee joint for '{leg}'.")
        knee_ids.append(knee[0])
        knee_body, _ = robot.find_bodies(f"{leg}_knee_Link")
        if len(knee_body) != 1:
            raise ValueError(f"Expected exactly one knee body for '{leg}'.")
        knee_body_ids.append(knee_body[0])
        hip_body, _ = robot.find_bodies(f"{leg}_hip_pitch_Link")
        if len(hip_body) != 1:
            raise ValueError(f"Expected exactly one hip pitch body for '{leg}'.")
        hip_body_ids.append(hip_body[0])
    contact_ids = []
    for body_name in FOOT_BODY_NAMES:
        ids = [index for index, name in enumerate(contact_sensor.primary_names) if name.endswith(body_name)]
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one contact channel for '{body_name}'.")
        contact_ids.append(ids[0])
    shin_names = env.scene["stepping_shin_contact"].primary_names
    shin_ids = []
    for leg in LEG_NAMES:
        ids = [index for index, name in enumerate(shin_names) if name.endswith(f"{leg}_shin_collision")]
        if len(ids) != 1:
            raise ValueError(f"Expected exactly one shin contact channel for '{leg}'.")
        shin_ids.append(ids[0])
    env._stepping_stones = {
        "swing_speed": SwingSpeedTracker(env.num_envs, device),
        "swing_speed_joint_ids": [index for row in zip(hip_abduction_ids, hip_pitch_ids, knee_ids, strict=True) for index in row],
        "right_rear_hip_pitch_id": right_rear_hip_pitch_ids[0],
        "hip_pitch_ids": hip_pitch_ids,
        "hip_body_ids": hip_body_ids,
        "max_leg_reach": torch.full((env.num_envs, len(LEG_NAMES)), torch.nan, device=device),
        "landing_reach_cost_time": zeros(),
        "peak_landing_reach_excess_m": zeros(),
        "geometry_tables": _geometry_tables(env),
        "active_count": torch.full((env.num_envs,), 2, dtype=torch.long, device=device),
        "visited": torch.zeros(env.num_envs, MAX_STONES, dtype=torch.bool, device=device),
        "cover_quality": torch.zeros(env.num_envs, MAX_STONES, device=device),
        "cover_paid_quality": torch.zeros(env.num_envs, MAX_STONES, device=device),
        "spawn_front_foot_x": zeros(),
        "spawn_knee_height_w": torch.full((env.num_envs, len(LEG_NAMES)), torch.nan, device=device),
        "foot_above_knee_cost_time": zeros(),
        "peak_foot_above_spawn_knee_m": zeros(),
        "failure": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "success": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "stage": torch.full((env.num_envs,), 2, dtype=torch.long, device=device),
        "episode_speed": torch.full((env.num_envs,), sum(STEPPING_FORWARD_SPEED_RANGE) / 2.0, device=device),
        "stone_contact_substeps": torch.zeros(
            env.num_envs, len(FOOT_BODY_NAMES), MAX_STONES, dtype=torch.long, device=device
        ),
        "stone_loaded_substeps": torch.zeros(
            env.num_envs, len(FOOT_BODY_NAMES), MAX_STONES, dtype=torch.long, device=device
        ),
        "support_surface": torch.full((env.num_envs, len(FOOT_BODY_NAMES)), -1, dtype=torch.long, device=device),
        "support_substeps": torch.zeros(env.num_envs, len(FOOT_BODY_NAMES), dtype=torch.long, device=device),
        "effective_support": torch.zeros(env.num_envs, len(FOOT_BODY_NAMES), dtype=torch.bool, device=device),
        "first_stone_front_support": LeftFrontFirstStoneSupport(env.num_envs, device),
        "startup_hold": StartupFourFootHold(env.num_envs, device),
        "startup_hold_time": zeros(),
        "startup_hold_cost_time": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "startup_position_time": zeros(),
        "startup_support_time": zeros(),
        "startup_both_front_time": zeros(),
        "startup_completion_pulse": zeros(),
        "startup_clean_first_pulse": zeros(),
        "leg_follow": LegFollowTracker(env.num_envs, device),
        "leg_follow_pulse": zeros(),
        "same_row_landing_pulse": zeros(),
        "fr_2_to_4": zeros(),
        "rl_5_to_exit_started": zeros(),
        "rl_5_to_exit_landed": zeros(),
        "rl_5_to_exit_drop_s": zeros(),
        "swing_frontier_x": torch.full((env.num_envs, len(LEG_NAMES)), torch.nan, device=device),
        "swing_backtrack_cost_time": zeros(),
        "peak_swing_backtrack_m": zeros(),
        "landing_speed_cost_time": zeros(),
        "exit_approach_best": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "exit_approach_pulse": zeros(),
        "startup_right_front_support_cost_time": zeros(),
        "startup_right_front_early_pulse": zeros(),
        "foot_frontier_x": torch.full((env.num_envs, len(FOOT_BODY_NAMES)), -torch.inf, device=device),
        "foot_progress_body_x": torch.full((env.num_envs, len(FOOT_BODY_NAMES)), SPAWN_X, device=device),
        "foot_progress_count": torch.zeros(env.num_envs, len(FOOT_BODY_NAMES), dtype=torch.long, device=device),
        "foot_progress_age": zeros(),
        "foot_unloaded_time": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "peak_foot_unloaded_time": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "foot_progress_pulse": zeros(),
        "body_frontier_x": torch.full((env.num_envs,), SPAWN_X, device=device),
        "body_progress_pulse": zeros(),
        "body_progress_distance": zeros(),
        "body_progress_speed_mps": zeros(),
        "stance_backstroke_score_time": zeros(),
        "low_clearance_cost_time": zeros(),
        "gap_drop_cost_time": zeros(),
        "gap_descent_cost_time": zeros(),
        "swing_height_cost_time": zeros(),
        "gap_drop_time": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "failure_ground_feet": torch.zeros(env.num_envs, len(LEG_NAMES), dtype=torch.bool, device=device),
        "failure_low_body": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "failure_tilt": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "low_clearance_motion_time": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "hip_abduction_symmetry_cost_time": zeros(),
        "foot_row_cost_time": zeros(),
        "hip_abduction_pair_error_deg": torch.zeros(env.num_envs, 2, device=device),
        "foot_row_error_m": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "peak_hip_abduction_pair_error_deg": zeros(),
        "peak_foot_row_error_m": zeros(),
        "longest_stall_time": zeros(),
        "shin_borrow_time": zeros(),
        "tilt_bad_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "body_low_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "stone_center_awarded": torch.zeros(env.num_envs, 4, MAX_STONES, dtype=torch.bool, device=device),
        "stone_center_pulse": zeros(),
        "stone_edge_pulse": zeros(),
        "stone_centers": torch.zeros(env.num_envs, MAX_STONES, 3, device=device),
        "stone_half_size": zeros(),
        "right_platform_start": zeros(),
        "stall_anchor_x": zeros(),
        "stall_age": zeros(),
        "stall_tick": torch.full((env.num_envs,), -1, dtype=torch.long, device=device),
        "flight_step_time": zeros(),
        "left_front_unsupported_time": zeros(),
        "left_front_liftoff_pulse": zeros(),
        "left_front_overlap_count": zeros(),
        "left_front_overreach_cost_time": zeros(),
        "left_front_previous_height": torch.full((env.num_envs,), torch.nan, device=device),
        "premature_support_handoff_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "premature_support_handoff_pulse": zeros(),
        "premature_support_handoffs": zeros(),
        "low_support_time": zeros(),
        "shin_stone_cost_time": zeros(),
        "foot_side_cost_time": zeros(),
        "knee_reverse_cost_time": zeros(),
        "knee_nonpositive_time_s": zeros(),
        "peak_knee_reverse_deg": zeros(),
        "joint_limit_cost_time": zeros(),
        "shin_loaded_substeps": torch.zeros(env.num_envs, 4, dtype=torch.long, device=device),
        "shin_released_substeps": torch.zeros(env.num_envs, 4, dtype=torch.long, device=device),
        "shin_support_latched": torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
        "shin_support_pulse": zeros(),
        "shin_contact_pulse": zeros(),
        "shin_contact_events": zeros(),
        "shin_support_this_step": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "platform_transition": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_contact_substeps": torch.zeros(env.num_envs, 4, dtype=torch.long, device=device),
        "exit_visited": torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
        "exit_rewarded": torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
        "exit_landing_pulse": zeros(),
        "exit_rear_alignment_pulse": zeros(),
        "exit_rear_first_landing_x": torch.full((env.num_envs, 2), -torch.inf, device=device),
        "exit_rr_alignment_event": zeros(),
        "exit_rr_alignment_error_m": zeros(),
        "exit_fl_frontier_x": torch.full((env.num_envs,), -torch.inf, device=device),
        "exit_fl_retreat_active": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_fl_retreat_cost_time": zeros(),
        "exit_rr_overshoot_cost_time": zeros(),
        "exit_fl_max_retreat_m": zeros(),
        "exit_rr_max_overshoot_m": zeros(),
        "exit_floor_visited": torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
        "exit_floor_landing_pulse": zeros(),
        "dismount_best": torch.zeros(env.num_envs, len(LEG_NAMES), device=device),
        "dismount_pulse": zeros(),
        "exit_floor_started": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_support_cost_time": zeros(),
        "exit_left_front_prelock_unloaded_s": zeros(),
        "exit_four_support_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_hold_locked": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_hold_offset_m": zeros(),
        "exit_fl_reference_x": zeros(),
        "exit_front_alignment_best": zeros(),
        "exit_front_alignment_pulse": zeros(),
        "exit_lock_elapsed_steps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_brake_fraction": zeros(),
        "exit_braking_started": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_command_mps": zeros(),
        "exit_zero_reached": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_stable_arrival_paid": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_arrival_paid": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_support_grace_done": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "exit_zero_support_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_hold_lateral_m": zeros(),
        "exit_roll_cost_time": zeros(),
        "exit_forward_pitch_rate_cost_time": zeros(),
        "exit_three_support_reward_time": zeros(),
        "exit_rear_load_sum": zeros(),
        "exit_rear_load_samples": zeros(),
        **{f"exit_{key}": zeros() for key in EXIT_DIAGNOSTIC_KEYS if key not in ("braking_started", "zero_reached")},
        "exit_arrival_pulse": zeros(),
        "exit_lock_speed_mps": zeros(),
        "exit_lock_support": zeros(),
        "exit_lock_x_m": zeros(),
        "exit_level_reward_time": zeros(),
        "exit_center_cost_time": zeros(),
        "exit_balance_cost_time": zeros(),
        "exit_stance_shape_cost_time": zeros(),
        "exit_height_cost_time": zeros(),
        "exit_motion_cost_time": zeros(),
        "exit_four_support_reward_time": zeros(),
        "exit_missing_support_time": zeros(),
        "exit_settle_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_stable_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_best_stable_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "exit_stability_pulse": zeros(),
        "legal_support": torch.zeros(env.num_envs, len(FOOT_BODY_NAMES), dtype=torch.bool, device=device),
        "cover_pulse": zeros(),
        "success_pulse": zeros(),
        "foot_step_pulse": zeros(),
        "right_rear_step_pulse": zeros(),
        "right_rear_forward_steps": zeros(),
        "right_rear_follow_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "right_rear_follow_wait_s": zeros(),
        "right_rear_overdue_time": zeros(),
        "no_forward_step_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "no_forward_step_cost_time": zeros(),
        "no_forward_step_time_s": zeros(),
        "step_seen": torch.zeros(env.num_envs, 4, dtype=torch.bool, device=device),
        "step_air": torch.zeros(env.num_envs, 4, dtype=torch.long, device=device),
        "startup_armed": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "startup_progress": zeros(),
        "startup_progress_pulse": zeros(),
        "startup_early_pulse": zeros(),
        "startup_closed": torch.zeros(env.num_envs, dtype=torch.bool, device=device),
        "startup_spawn_z": zeros(),
        "startup_rise_substeps": torch.zeros(env.num_envs, dtype=torch.long, device=device),
        "startup_rise_cost_time": zeros(),
        "startup_peak_body_rise_m": zeros(),
        "startup_peak_front_rise_m": zeros(),
        "traverse_peak_body_sink_m": zeros(),
        "peak_foot_clearance_m": zeros(),
        "last_control_step": torch.full((env.num_envs,), -1, dtype=torch.long, device=device),
        "foot_site_ids": foot_site_ids,
        "contact_ids": contact_ids,
        "shin_ids": shin_ids,
        "hip_abduction_ids": hip_abduction_ids,
        "knee_ids": knee_ids,
        "knee_body_ids": knee_body_ids,
    }
    return env._stepping_stones


def _active_mask(state: dict[str, torch.Tensor]) -> torch.Tensor:
    index = torch.arange(MAX_STONES, device=state["active_count"].device)
    return index[None, :] < state["active_count"][:, None]


def _relative_xy(env, points_w: torch.Tensor) -> torch.Tensor:
    origin = env.scene.env_origins
    return points_w - origin[:, None, :]


def _foot_bottom(env, state) -> torch.Tensor:
    """Convert the rotating sole sites to the spherical feet's world-lowest points."""
    robot = env.scene["robot"].data
    sites = robot.site_pos_w[:, state["foot_site_ids"]]
    rotation = matrix_from_quat(robot.site_quat_w[:, state["foot_site_ids"]])
    return sites + FOOT_RADIUS * (rotation[..., :, 2] - sites.new_tensor((0.0, 0.0, 1.0)))


def _foot_center_velocity_w(env, state) -> torch.Tensor:
    """Remove the rotating sole site's offset from the sphere center velocity."""
    robot = env.scene["robot"].data
    ids = state["foot_site_ids"]
    rotation = matrix_from_quat(robot.site_quat_w[:, ids])
    center_offset = FOOT_RADIUS * rotation[..., :, 2]
    return robot.site_lin_vel_w[:, ids] + torch.linalg.cross(
        robot.site_ang_vel_w[:, ids], center_offset, dim=-1,
    )


def hip_abduction_symmetry_errors(joint_pos):
    """Return signed front and rear pair errors for common positive-X axes."""
    return torch.stack((joint_pos[:, 0] + joint_pos[:, 1], joint_pos[:, 2] + joint_pos[:, 3]), dim=1)


def hip_abduction_symmetry_cost(
    joint_pos, tolerance_degrees=HIP_ABDUCTION_SYMMETRY_TOLERANCE_DEG,
    scale_degrees=HIP_ABDUCTION_SYMMETRY_SCALE_DEG,
):
    """Charge the worse mirrored hip pair outside a balance deadband."""
    if not math.isfinite(tolerance_degrees) or tolerance_degrees < 0.0:
        raise ValueError("Hip symmetry tolerance must be finite and nonnegative.")
    if not math.isfinite(scale_degrees) or scale_degrees <= 0.0:
        raise ValueError("Hip symmetry scale must be finite and positive.")
    error = hip_abduction_symmetry_errors(joint_pos)
    cost = deadband_cost(error, math.radians(tolerance_degrees), math.radians(scale_degrees))
    return torch.where(torch.isfinite(error), cost, 0.0).amax(dim=1)


def foot_row_alignment_cost(error_y, tolerance_m=FOOT_ROW_TOLERANCE_M, scale_m=FOOT_ROW_SCALE_M):
    """Charge the worst lateral foot displacement from its own course row."""
    if not math.isfinite(tolerance_m) or tolerance_m < 0.0:
        raise ValueError("Foot row tolerance must be finite and nonnegative.")
    if not math.isfinite(scale_m) or scale_m <= 0.0:
        raise ValueError("Foot row scale must be finite and positive.")
    cost = deadband_cost(error_y, tolerance_m, scale_m)
    return torch.where(torch.isfinite(error_y), cost, 0.0).amax(dim=1)


def stance_backstroke_score(
    body_velocity_w, foot_velocity_w, confirmed_support, command, new_progress_speed,
    traversing, shin_borrowing, *, slip_tolerance_mps=STANCE_SLIP_TOLERANCE_MPS,
    lateral_scale_mps=STANCE_LATERAL_SCALE_MPS,
):
    """Score horizontal stance backstroke with new body progress and low slip."""
    support = confirmed_support & torch.isfinite(foot_velocity_w[..., :2]).all(dim=-1)
    count = support.sum(dim=1)
    active = (traversing & (count >= 2) & ~shin_borrowing
              & torch.isfinite(command) & (command > 0.0)
              & torch.isfinite(body_velocity_w[..., :2]).all(dim=-1)
              & torch.isfinite(new_progress_speed))
    foot_velocity = torch.where(torch.isfinite(foot_velocity_w), foot_velocity_w, 0.0)
    body_velocity = torch.where(torch.isfinite(body_velocity_w), body_velocity_w, 0.0)
    relative_velocity = body_velocity[:, None, :2] - foot_velocity[..., :2]
    scale = torch.where(torch.isfinite(command), command, 0.0).clamp_min(1.0e-6)
    backward_ratio = (relative_velocity[..., 0] / scale[:, None]).clamp(0.0, 1.0)
    progress = torch.where(torch.isfinite(new_progress_speed), new_progress_speed, 0.0)
    progress_ratio = (progress / scale).clamp(0.0, 1.0)
    slip_speed = torch.linalg.vector_norm(foot_velocity[..., :2], dim=-1)
    alignment = torch.exp(-(relative_velocity[..., 1] / lateral_scale_mps).square())
    positive = (torch.minimum(backward_ratio, progress_ratio[:, None]) * alignment
                * (slip_speed <= slip_tolerance_mps))
    slip_cost = ((slip_speed - slip_tolerance_mps) / slip_tolerance_mps).clamp(0.0, 1.0)
    score = torch.where(support, positive - slip_cost, 0.0).sum(dim=1) / count.clamp_min(1)
    return torch.where(active, score, 0.0)


def _front_hip_offset_w(robot) -> torch.Tensor:
    rotation = matrix_from_quat(robot.root_link_quat_w)
    return STARTUP_FRONT_X * rotation[:, :, 0] + STARTUP_FRONT_Z * rotation[:, :, 2]


def _top_contact_masks(env, state, found: torch.Tensor, position_w: torch.Tensor, normal_z: torch.Tensor):
    local = _relative_xy(env, position_w)
    # The sensor normal points from the foot to the terrain.
    top = found & (normal_z <= -MIN_TOP_NORMAL_Z) & ((local[..., 2] - PLATFORM_HEIGHT).abs() <= TOP_CONTACT_Z_TOL)
    stone_delta = local[:, :, None, :] - state["stone_centers"][:, None, :, :]
    stone_limit = state["stone_half_size"][:, None, None] + TOP_EDGE_TOL
    stone_top = (
        top[:, :, None]
        & (stone_delta[..., 0].abs() <= stone_limit)
        & (stone_delta[..., 1].abs() <= stone_limit)
        & _active_mask(state)[:, None, :]
    )
    left_top = (
        top
        & (local[:, :, 0] >= -TOP_EDGE_TOL)
        & (local[:, :, 0] <= PLATFORM_SIZE + TOP_EDGE_TOL)
        & (local[:, :, 1].abs() <= PLATFORM_SIZE / 2 + TOP_EDGE_TOL)
    )
    right_start = state["right_platform_start"]
    right_top = (
        top
        & (local[:, :, 0] >= right_start[:, None] - TOP_EDGE_TOL)
        & (local[:, :, 0] <= right_start[:, None] + PLATFORM_SIZE + TOP_EDGE_TOL)
        & (local[:, :, 1].abs() <= PLATFORM_SIZE / 2 + TOP_EDGE_TOL)
    )
    ground = found & (local[:, :, 2] <= GROUND_CONTACT_Z_TOL)
    return stone_top, left_top, right_top, ground


def low_clearance_motion_cost(
    foot_bottom, foot_velocity_w, platform_height, traversing, *,
    clearance_m=LOW_CLEARANCE_M, speed_tolerance_mps=LOW_CLEARANCE_SPEED_TOL_MPS,
    full_speed_mps=LOW_CLEARANCE_FULL_SPEED_MPS,
):
    """Charge low horizontal foot motion without relying on contact transitions."""
    height = foot_bottom[..., 2] - platform_height.reshape(foot_bottom.shape[0], -1)
    speed = torch.linalg.vector_norm(foot_velocity_w[..., :2], dim=-1)
    valid = (traversing[:, None] & torch.isfinite(foot_bottom).all(dim=-1)
             & torch.isfinite(foot_velocity_w[..., :2]).all(dim=-1)
             & torch.isfinite(platform_height.reshape(foot_bottom.shape[0], -1)))
    deficit = ((clearance_m - height) / clearance_m).clamp(0.0, 1.0).square()
    motion = ((speed - speed_tolerance_mps) / (full_speed_mps - speed_tolerance_mps)).clamp(0.0, 1.0)
    return torch.where(valid, deficit * motion, 0.0)


def _smooth_step(t):
    """Cubic Bezier interpolation with horizontal tangents at both ends."""
    t = t.clamp(0.0, 1.0)
    return t.square() * (3.0 - 2.0 * t)


def swing_height_limit(inset):
    """Use the same soft ceiling above all raised surfaces and gaps."""
    return torch.full_like(inset, SWING_PEAK_M)


def gap_costs(foot_local, stone_centers, stone_half_size, active_count, exit_start,
              effective_support, active, vertical_speed):
    """Return per-foot depth, clearance, premature descent, lift and landing-speed costs."""
    xy = foot_local[..., :2]
    delta = xy[:, :, None, :] - stone_centers[:, None, :, :2]
    stone_mask = torch.arange(stone_centers.shape[1], device=xy.device)[None, :] < active_count[:, None]
    distance = delta.abs().amax(dim=-1).masked_fill(~stone_mask[:, None, :], torch.inf).amin(dim=-1)
    stone_inset = stone_half_size[:, None] - distance
    x, y = xy.unbind(dim=-1)
    half = PLATFORM_SIZE / 2
    along = torch.minimum((x - half).abs(), (x - exit_start[:, None] - half).abs())
    platform_inset = half - torch.maximum(along, y.abs())
    inset = torch.maximum(stone_inset, platform_inset)
    valid = active[:, None] & ~effective_support & torch.isfinite(foot_local).all(dim=-1)
    gap = valid & (inset < 0.0)
    height = foot_local[..., 2] - PLATFORM_HEIGHT
    depth = ((-0.01 - height) / 0.05).clamp(0.0, 1.0).square()
    deficit = (1.0 - height / GAP_CLEARANCE_M).clamp(0.0, 1.0).square()
    # Leave room to lower the foot from the apex without driving the swing above its ceiling.
    low = ((GAP_CLEARANCE_M + 0.01 - height) / 0.02).clamp(0.0, 1.0)
    edge = (1.0 - inset / GAP_EDGE_MARGIN_M).clamp(0.0, 1.0)
    downward = (-vertical_speed / GAP_DESCENT_FULL_MPS).clamp(0.0, 1.0)
    descent = torch.where(valid & torch.isfinite(vertical_speed), low * edge * downward, 0.0)
    excess = (height - swing_height_limit(inset)).clamp_min(0.0)
    high = torch.where(valid, excess.square() / (excess.square() + 0.06 ** 2), 0.0)
    near_top = ((0.06 - height) / 0.06).clamp(0.0, 1.0)
    fast_down = ((-vertical_speed - 0.15) / 0.45).clamp(0.0, 1.0).square()
    landing_speed = torch.where(valid & (inset >= 0.0) & torch.isfinite(vertical_speed),
                                near_top * fast_down, 0.0)
    return torch.where(gap, depth, 0.0), torch.where(gap, deficit, 0.0), descent, high, landing_speed


def swing_backtrack(frontier_x, foot_x, confirmed, active_swing):
    """Track forward swing progress in course coordinates until support is confirmed."""
    finite = torch.isfinite(foot_x)
    frontier_x.copy_(torch.where(confirmed & finite, foot_x, frontier_x))
    backtrack = torch.where(active_swing & finite & torch.isfinite(frontier_x),
                            (frontier_x - foot_x).clamp_min(0.0), 0.0)
    cost = ((backtrack - SWING_BACKTRACK_TOL_M) / SWING_BACKTRACK_SCALE_M).clamp(0.0, 1.0).square()
    frontier_x.copy_(torch.where(active_swing & finite & torch.isfinite(frontier_x),
                                torch.maximum(frontier_x, foot_x), frontier_x))
    return cost, backtrack


def free_support_confirmation(
    support_surface: torch.Tensor,
    support_steps: torch.Tensor,
    surface: torch.Tensor,
    effective_support: torch.Tensor,
    confirm_steps: int,
) -> torch.Tensor:
    """Confirm each leg independently after uninterrupted effective top support."""
    support_steps.masked_fill_(support_surface != surface, 0)
    support_surface.copy_(surface)
    support_steps.add_(1).clamp_max_(confirm_steps).masked_fill_(~effective_support, 0)
    return effective_support & (support_steps == confirm_steps)


def free_forward_foot_progress(
    confirmed_landing: torch.Tensor,
    landing_x: torch.Tensor,
    root_x: torch.Tensor,
    foot_frontier_x: torch.Tensor,
    foot_progress_body_x: torch.Tensor,
) -> torch.Tensor:
    """Accept a new foothold only after both that leg and the body move forward."""
    return (confirmed_landing & (landing_x >= foot_frontier_x + 0.05)
            & (root_x[:, None] >= foot_progress_body_x + 0.01))


def shin_contact_events(force, loaded_substeps, released_substeps, latched, physics_dt):
    """Count sustained or strong shin collisions once until confirmed release."""
    loaded = torch.isfinite(force) & (force >= SHIN_SUPPORT_N)
    confirm_steps = math.ceil(SHIN_CONFIRM_S / physics_dt)
    loaded_substeps.add_(1).clamp_max_(confirm_steps).masked_fill_(~loaded, 0)
    released_substeps.add_(1).clamp_max_(confirm_steps).masked_fill_(loaded, 0)
    event = ~latched & ((loaded_substeps >= confirm_steps)
                       | (torch.isfinite(force) & (force >= SHIN_IMPACT_N)))
    latched |= event
    latched.masked_fill_(released_substeps >= confirm_steps, False)
    return event


def body_following_cover_quality(quality, body_progress, stone_x, spawn_front_foot_x):
    """Release earned foothold quality as the body follows its initial front-foot lead."""
    required_progress = (stone_x - spawn_front_foot_x[:, None]).clamp_min(0.05)
    followed_fraction = (body_progress[:, None] / required_progress).clamp(0.0, 1.0)
    return quality * followed_fraction


def foot_above_spawn_knee_cost(foot_height, spawn_knee_height, scale_m):
    """Charge a foot rising above its own knee's fixed spawn height."""
    if scale_m <= 0.0:
        raise ValueError("scale_m must be positive.")
    excess = (foot_height - spawn_knee_height).clamp_min(0.0)
    cost = torch.where(torch.isfinite(excess), (excess / scale_m).square().clamp_max(1.0), 0.0)
    return cost.amax(dim=1)


def landing_reach_cost(
    hip_positions, foot_bottom, max_leg_reach, platform_z, effective_support,
    margin_m: float = LANDING_REACH_MARGIN_M, scale_m: float = LANDING_REACH_SCALE_M,
):
    """Measure whether the current foot XY can reach the raised support plane."""
    landing_center = foot_bottom.clone()
    landing_center[..., 2] = platform_z.reshape(hip_positions.shape[0], -1) + FOOT_RADIUS
    required = torch.linalg.vector_norm(landing_center - hip_positions, dim=-1)
    excess = (required - (max_leg_reach - margin_m)).clamp_min(0.0)
    valid = (torch.isfinite(excess) & (max_leg_reach > margin_m)
             & ~effective_support)
    excess = torch.where(valid, excess, 0.0)
    return (excess / scale_m).clamp_max(2.0).amax(dim=1), excess.amax(dim=1)


def reset_stepping_stones(env, env_ids, terrain_level: int | None = None, randomize_levels: bool = False) -> None:
    """Place each robot in its nominal standing pose on the left platform."""
    ids = _ids(env, env_ids)
    state = _state(env)
    terrain = env.scene.terrain
    if terrain is None:
        raise RuntimeError("Stepping stones requires generated terrain.")
    if randomize_levels and terrain_level is not None:
        raise ValueError("Choose either a fixed terrain level or random levels.")
    centers, exit_starts, half_sizes, counts = state["geometry_tables"]
    num_levels = counts.shape[1]
    if randomize_levels:
        terrain.terrain_levels[ids] = torch.randint(0, num_levels, (len(ids),), device=env.device)
        terrain.terrain_types[ids] = torch.randint(0, half_sizes.numel(), (len(ids),), device=env.device)
        terrain.env_origins[ids] = terrain.get_terrain_origins(terrain.terrain_levels[ids], terrain.terrain_types[ids])
    elif terrain_level is not None:
        if not 0 <= terrain_level < num_levels:
            raise ValueError(f"Stepping-stone terrain level must be between 0 and {num_levels - 1}.")
        terrain.terrain_levels[ids] = terrain_level
        terrain.env_origins[ids] = terrain.get_terrain_origins(terrain.terrain_levels[ids], terrain.terrain_types[ids])
    types = terrain.terrain_types[ids]
    physical_levels = terrain.get_geometry_levels(terrain.terrain_levels[ids], types)
    state["active_count"][ids] = counts[types, physical_levels]
    state["stone_centers"][ids] = centers[types, physical_levels]
    state["stone_half_size"][ids] = half_sizes[types]
    state["right_platform_start"][ids] = exit_starts[types, physical_levels]
    state["swing_speed"].reset(ids)
    state["visited"][ids] = False
    state["cover_quality"][ids] = 0.0
    state["cover_paid_quality"][ids] = 0.0
    state["foot_above_knee_cost_time"][ids] = 0.0
    state["peak_foot_above_spawn_knee_m"][ids] = 0.0
    state["landing_reach_cost_time"][ids] = 0.0
    state["peak_landing_reach_excess_m"][ids] = 0.0
    state["failure"][ids] = False
    state["success"][ids] = False
    state["stage"][ids] = 2
    state["stone_contact_substeps"][ids] = 0
    state["stone_loaded_substeps"][ids] = 0
    state["support_surface"][ids] = -1
    state["support_substeps"][ids] = 0
    state["effective_support"][ids] = False
    state["startup_right_front_support_cost_time"][ids] = 0.0
    state["startup_right_front_early_pulse"][ids] = 0.0
    state["foot_frontier_x"][ids] = -torch.inf
    state["foot_progress_body_x"][ids] = SPAWN_X
    state["foot_progress_count"][ids] = 0
    state["foot_progress_age"][ids] = 0.0
    state["foot_unloaded_time"][ids] = 0.0
    state["peak_foot_unloaded_time"][ids] = 0.0
    state["foot_progress_pulse"][ids] = 0.0
    state["body_frontier_x"][ids] = SPAWN_X
    state["body_progress_pulse"][ids] = 0.0
    state["body_progress_distance"][ids] = 0.0
    state["body_progress_speed_mps"][ids] = 0.0
    state["stance_backstroke_score_time"][ids] = 0.0
    state["low_clearance_cost_time"][ids] = 0.0
    state["gap_drop_cost_time"][ids] = 0.0
    state["gap_descent_cost_time"][ids] = 0.0
    state["swing_height_cost_time"][ids] = 0.0
    state["swing_backtrack_cost_time"][ids] = 0.0
    state["peak_swing_backtrack_m"][ids] = 0.0
    state["landing_speed_cost_time"][ids] = 0.0
    state["exit_approach_best"][ids] = 0.0
    state["exit_approach_pulse"][ids] = 0.0
    state["gap_drop_time"][ids] = 0.0
    state["failure_ground_feet"][ids] = False
    state["failure_low_body"][ids] = False
    state["failure_tilt"][ids] = False
    state["low_clearance_motion_time"][ids] = 0.0
    state["hip_abduction_symmetry_cost_time"][ids] = 0.0
    state["foot_row_cost_time"][ids] = 0.0
    state["hip_abduction_pair_error_deg"][ids] = 0.0
    state["foot_row_error_m"][ids] = 0.0
    state["peak_hip_abduction_pair_error_deg"][ids] = 0.0
    state["peak_foot_row_error_m"][ids] = 0.0
    state["longest_stall_time"][ids] = 0.0
    state["shin_borrow_time"][ids] = 0.0
    state["tilt_bad_substeps"][ids] = 0
    state["body_low_substeps"][ids] = 0
    state["stone_center_awarded"][ids] = False
    state["stone_center_pulse"][ids] = 0.0
    state["stone_edge_pulse"][ids] = 0.0
    state["stall_anchor_x"][ids] = SPAWN_X
    state["stall_age"][ids] = 0.0
    state["stall_tick"][ids] = -1
    state["flight_step_time"][ids] = 0.0
    state["left_front_unsupported_time"][ids] = 0.0
    state["left_front_liftoff_pulse"][ids] = 0.0
    state["left_front_overlap_count"][ids] = 0.0
    state["left_front_overreach_cost_time"][ids] = 0.0
    state["left_front_previous_height"][ids] = torch.nan
    state["premature_support_handoff_substeps"][ids] = 0
    state["premature_support_handoff_pulse"][ids] = 0.0
    state["premature_support_handoffs"][ids] = 0.0
    state["low_support_time"][ids] = 0.0
    state["shin_stone_cost_time"][ids] = 0.0
    state["foot_side_cost_time"][ids] = 0.0
    state["knee_reverse_cost_time"][ids] = 0.0
    state["knee_nonpositive_time_s"][ids] = 0.0
    state["peak_knee_reverse_deg"][ids] = 0.0
    state["joint_limit_cost_time"][ids] = 0.0
    state["shin_loaded_substeps"][ids] = 0
    state["shin_released_substeps"][ids] = 0
    state["shin_support_latched"][ids] = False
    state["shin_support_pulse"][ids] = 0.0
    state["shin_contact_pulse"][ids] = 0.0
    state["shin_contact_events"][ids] = 0.0
    state["shin_support_this_step"][ids] = False
    state["platform_transition"][ids] = False
    state["exit_contact_substeps"][ids] = 0
    state["exit_visited"][ids] = False
    state["exit_rewarded"][ids] = False
    state["exit_landing_pulse"][ids] = 0.0
    state["exit_rear_alignment_pulse"][ids] = 0.0
    state["exit_rear_first_landing_x"][ids] = -torch.inf
    state["exit_rr_alignment_event"][ids] = 0.0
    state["exit_rr_alignment_error_m"][ids] = 0.0
    state["exit_fl_frontier_x"][ids] = -torch.inf
    state["exit_fl_retreat_active"][ids] = False
    state["exit_fl_retreat_cost_time"][ids] = 0.0
    state["exit_rr_overshoot_cost_time"][ids] = 0.0
    state["exit_fl_max_retreat_m"][ids] = 0.0
    state["exit_rr_max_overshoot_m"][ids] = 0.0
    for key in ("dismount_best", "dismount_pulse",
                "exit_floor_visited", "exit_floor_landing_pulse", "exit_floor_started", "exit_support_cost_time",
                "exit_brake_fraction", "exit_arrival_pulse", "exit_lock_speed_mps",
                "exit_lock_support", "exit_lock_x_m",
                "exit_four_support_substeps", "exit_hold_locked", "exit_hold_offset_m",
                "exit_fl_reference_x", "exit_front_alignment_best", "exit_front_alignment_pulse",
                "exit_lock_elapsed_steps",
                "exit_command_mps", "exit_arrival_paid", "exit_stable_arrival_paid",
                "exit_support_grace_done", "exit_zero_support_substeps", "exit_hold_lateral_m",
                "exit_roll_cost_time", "exit_forward_pitch_rate_cost_time", "exit_three_support_reward_time",
                "exit_stance_shape_cost_time",
                "exit_rear_load_sum", "exit_rear_load_samples",
                *(f"exit_{key}" for key in EXIT_DIAGNOSTIC_KEYS)):
        state[key][ids] = 0
    state["exit_level_reward_time"][ids] = 0.0
    state["exit_center_cost_time"][ids] = 0.0
    state["exit_balance_cost_time"][ids] = 0.0
    state["exit_height_cost_time"][ids] = 0.0
    state["exit_motion_cost_time"][ids] = 0.0
    state["exit_four_support_reward_time"][ids] = 0.0
    state["exit_missing_support_time"][ids] = 0.0
    state["exit_left_front_prelock_unloaded_s"][ids] = 0.0
    state["exit_settle_substeps"][ids] = 0
    state["exit_stable_substeps"][ids] = 0
    state["exit_best_stable_substeps"][ids] = 0
    state["exit_stability_pulse"][ids] = 0.0
    state["legal_support"][ids] = False
    state["cover_pulse"][ids] = 0.0
    state["success_pulse"][ids] = 0.0
    state["foot_step_pulse"][ids] = 0.0
    state["right_rear_step_pulse"][ids] = 0.0
    state["right_rear_forward_steps"][ids] = 0.0
    state["right_rear_follow_substeps"][ids] = 0
    state["right_rear_follow_wait_s"][ids] = 0.0
    state["right_rear_overdue_time"][ids] = 0.0
    state["no_forward_step_substeps"][ids] = 0
    state["no_forward_step_cost_time"][ids] = 0.0
    state["no_forward_step_time_s"][ids] = 0.0
    state["step_seen"][ids] = False
    state["step_air"][ids] = 0
    state["startup_armed"][ids] = False
    state["startup_progress"][ids] = 0
    state["startup_progress_pulse"][ids] = 0
    state["startup_early_pulse"][ids] = 0
    state["startup_closed"][ids] = False
    state["startup_rise_substeps"][ids] = math.ceil(STARTUP_RISE_WINDOW_S / env.physics_dt)
    state["startup_rise_cost_time"][ids] = 0.0
    state["startup_peak_body_rise_m"][ids] = 0.0
    state["startup_peak_front_rise_m"][ids] = 0.0
    state["traverse_peak_body_sink_m"][ids] = 0.0
    state["peak_foot_clearance_m"][ids] = 0.0
    state["last_control_step"][ids] = -1
    state["episode_speed"][ids] = torch.empty(len(ids), device=env.device).uniform_(*STEPPING_FORWARD_SPEED_RANGE)
    robot = env.scene["robot"]
    probe_root_state = robot.data.default_root_state[ids].clone()
    probe_root_state[:, 7:] = 0.0
    robot.write_root_state_to_sim(probe_root_state, env_ids=ids)
    robot.write_joint_state_to_sim(
        robot.data.default_joint_pos[ids], torch.zeros_like(robot.data.default_joint_vel[ids]), env_ids=ids,
    )
    env.sim.forward()
    probe_feet = _foot_bottom(env, state)[ids]
    offsets = probe_feet - robot.data.root_link_pos_w[ids, None, :]
    hips = robot.data.body_link_pos_w[ids][:, state["hip_body_ids"]]
    knees = robot.data.body_link_pos_w[ids][:, state["knee_body_ids"]]
    foot_centers = probe_feet + offsets.new_tensor((0.0, 0.0, FOOT_RADIUS))
    state["max_leg_reach"][ids] = (
        torch.linalg.vector_norm(knees - hips, dim=-1)
        + torch.linalg.vector_norm(foot_centers - knees, dim=-1)
    )
    knee_height_offsets = (robot.data.body_link_pos_w[ids][:, state["knee_body_ids"], 2]
                           - robot.data.root_link_pos_w[ids, 2:3])
    foot_height_span = offsets[..., 2].amax(dim=1) - offsets[..., 2].amin(dim=1)
    if (foot_height_span > 0.005).any() or (offsets[..., 1].abs().amax(dim=1) > PLATFORM_SIZE / 2 - 0.01).any():
        raise RuntimeError("Stepping-stone spawn pose does not place all four feet safely on the entry platform.")
    root_state = robot.data.default_root_state[ids].clone()
    entry_margin = torch.empty(len(ids), device=env.device).uniform_(0.08, 0.12)
    root_state[:, 0] = env.scene.env_origins[ids, 0] + PLATFORM_SIZE - entry_margin - offsets[..., 0].amax(dim=1)
    root_state[:, 1] = env.scene.env_origins[ids, 1] + torch.empty(len(ids), device=env.device).uniform_(-0.01, 0.01)
    root_state[:, 2] = env.scene.env_origins[ids, 2] + PLATFORM_HEIGHT + 0.002 - offsets[..., 2].amin(dim=1)
    state["startup_spawn_z"][ids] = root_state[:, 2]
    state["spawn_knee_height_w"][ids] = root_state[:, 2:3] + knee_height_offsets
    yaw = torch.empty(len(ids), device=env.device).uniform_(-math.radians(2.0), math.radians(2.0))
    root_state[:, 3:7] = torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), dim=1)
    root_state[:, 7:] = 0.0
    root_x = root_state[:, 0] - env.scene.env_origins[ids, 0]
    initial_foot_x = root_x[:, None] + torch.cos(yaw)[:, None] * offsets[..., 0] - torch.sin(yaw)[:, None] * offsets[..., 1]
    initial_feet = root_state[:, None, :3] + torch.stack((
        torch.cos(yaw)[:, None] * offsets[..., 0] - torch.sin(yaw)[:, None] * offsets[..., 1],
        torch.sin(yaw)[:, None] * offsets[..., 0] + torch.cos(yaw)[:, None] * offsets[..., 1],
        offsets[..., 2],
    ), dim=-1)
    state["first_stone_front_support"].reset(ids, right_front_position=initial_feet[:, LEG_NAMES.index("fr")])
    state["startup_hold"].reset(ids, foot_positions=initial_feet)
    for key in ("startup_hold_time", "startup_hold_cost_time",
                "startup_position_time", "startup_support_time", "startup_both_front_time",
                "startup_completion_pulse", "startup_clean_first_pulse"):
        state[key][ids] = 0.0
    state["leg_follow"].reset(ids, foot_x=initial_foot_x)
    state["swing_frontier_x"][ids] = initial_foot_x
    state["leg_follow_pulse"][ids] = 0.0
    state["same_row_landing_pulse"][ids] = 0.0
    state["fr_2_to_4"][ids] = 0.0
    state["rl_5_to_exit_started"][ids] = 0.0
    state["rl_5_to_exit_landed"][ids] = 0.0
    state["rl_5_to_exit_drop_s"][ids] = 0.0
    state["spawn_front_foot_x"][ids] = initial_foot_x.amax(dim=1)
    state["stall_anchor_x"][ids] = root_x
    state["body_frontier_x"][ids] = root_x
    state["foot_progress_body_x"][ids] = root_x[:, None]
    robot.write_root_state_to_sim(root_state, env_ids=ids)
    if hasattr(env, "action_manager"):
        env.action_manager.reset(ids)


def _exit_center_offsets(env, state, robot):
    body_x, body_y = robot.root_link_pos_w[:, :2].unbind(dim=1)
    origin_x, exit_center_y = env.scene.env_origins[:, :2].unbind(dim=1)
    exit_center_x = origin_x + (state["right_platform_start"] + PLATFORM_SIZE / 2)
    return body_x - exit_center_x, body_y - exit_center_y


def dismount_speed(cruise, forward_from_edge):
    fraction = (forward_from_edge + 0.65) / 0.30
    fraction = fraction.clamp(0.0, 1.0) if torch.is_tensor(fraction) else np.clip(fraction, 0.0, 1.0)
    return cruise * (1.0 - fraction) + 0.18 * fraction


def _dismount(env, state):
    root_x = env.scene["robot"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    offset = root_x - state["right_platform_start"] - PLATFORM_SIZE
    active = ((state["active_count"] == COMPETITION_STONE_COUNT) & (state["stage"] == 2)
              & state["exit_visited"].all(dim=1) & (~_active_mask(state) | state["visited"]).all(dim=1)
              & (offset >= -0.65))
    return active, offset


def dismount_balance_cost(env, rate: bool):
    robot = env.scene["robot"].data
    active, _ = _dismount(env, _state(env))
    if rate:
        angular = robot.root_link_ang_vel_w
        roll_rate = angular[:, 0] * torch.cos(robot.heading_w) + angular[:, 1] * torch.sin(robot.heading_w)
        cost = deadband_cost(roll_rate, 0.3, 1.7)
    else:
        gravity = robot.projected_gravity_b
        roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
        cost = deadband_cost(roll, math.radians(5), math.radians(15))
    return torch.where(active, cost, 0.0)


def dismount_pitch_rate_cost(env):
    """Penalize rapid nose-down rotation while descending, allowing recovery."""
    robot = env.scene["robot"].data
    active, _ = _dismount(env, _state(env))
    angular = robot.root_link_ang_vel_w
    rate = angular[:, 1] * torch.cos(robot.heading_w) - angular[:, 0] * torch.sin(robot.heading_w)
    nose_down = robot.projected_gravity_b[:, 0] > 0.0
    cost = deadband_cost(rate.clamp_min(0.0), 0.6, 1.9)
    return torch.where(active & nose_down & torch.isfinite(rate), cost, 0.0)


def dismount_progress_reward(env):
    """Pay only new controlled descent over the legal floor corridor."""
    return _positive_event_reward(env, "dismount_pulse")


def inside_exit_floor(forward_from_edge, lateral, half_width=PLATFORM_SIZE / 2):
    """Test the floor corridor in course coordinates for tensor or scalar inputs."""
    return (forward_from_edge >= 0.0) & (forward_from_edge <= EXIT_FLOOR_LENGTH_M) & (abs(lateral) <= half_width)


def _collect_exit_foot_placement(state, foot_x, top_confirmed, body_on_top, active_six, all_covered,
                                 rr_approaching, four_confirmed, dt):
    left_front = LEG_NAMES.index("fl")
    left_x = foot_x[:, left_front]
    frontier = state["exit_fl_frontier_x"]
    fl_confirmed = active_six & top_confirmed[:, left_front] & torch.isfinite(left_x)
    frontier.copy_(torch.where(fl_confirmed, torch.maximum(frontier, left_x), frontier))
    retreat_active = state["exit_fl_retreat_active"]
    retreat_active |= active_six & all_covered & body_on_top & torch.isfinite(frontier)
    retreat = torch.where(active_six & retreat_active & torch.isfinite(left_x),
                          (frontier - left_x).clamp_min(0.0), 0.0)
    state["exit_fl_retreat_cost_time"] += deadband_cost(
        retreat, EXIT_FL_RETREAT_TOL_M, EXIT_FOOT_PLACEMENT_COST_SCALE_M,
    ) * dt
    state["exit_fl_max_retreat_m"].copy_(torch.maximum(state["exit_fl_max_retreat_m"], retreat))

    rear = [LEG_NAMES.index("rl"), LEG_NAMES.index("rr")]
    rear_x = foot_x[:, rear]
    landing_x = state["exit_rear_first_landing_x"]
    last_surface = state["leg_follow"].last_surface[:, rear]
    from_final_stone = last_surface == last_surface.new_tensor((5, 6))
    first_landing = (active_six[:, None] & from_final_stone & top_confirmed[:, rear]
                     & ~torch.isfinite(landing_x) & torch.isfinite(rear_x))
    landing_x.copy_(torch.where(first_landing, rear_x, landing_x))
    rl_reference, rr_landing = landing_x.unbind(dim=1)
    has_reference = torch.isfinite(rl_reference)
    rr_landed = torch.isfinite(rr_landing)
    terminal = active_six & all_covered
    alignment_event = four_confirmed & has_reference & rr_landed & (state["exit_rr_alignment_event"] == 0.0)
    alignment_error = torch.where(alignment_event, (rr_landing - rl_reference).abs(), 0.0)
    alignment_score = ((EXIT_REAR_ALIGNMENT_ZERO_M - alignment_error)
                       / (EXIT_REAR_ALIGNMENT_ZERO_M - EXIT_REAR_ALIGNMENT_TOL_M)).clamp(0.0, 1.0)
    state["exit_rear_alignment_pulse"] += torch.where(alignment_event, alignment_score, 0.0)
    state["exit_rr_alignment_event"].masked_fill_(alignment_event, 1.0)
    state["exit_rr_alignment_error_m"].copy_(torch.where(
        alignment_event, alignment_error, state["exit_rr_alignment_error_m"],
    ))

    rr_x = rear_x[:, 1]
    overshoot_active = terminal & has_reference & (rr_approaching | rr_landed) & torch.isfinite(rr_x)
    overshoot = torch.where(overshoot_active, (rr_x - rl_reference).clamp_min(0.0), 0.0)
    state["exit_rr_overshoot_cost_time"] += deadband_cost(
        overshoot, EXIT_RR_OVERSHOOT_TOL_M, EXIT_FOOT_PLACEMENT_COST_SCALE_M,
    ) * dt
    state["exit_rr_max_overshoot_m"].copy_(torch.maximum(state["exit_rr_max_overshoot_m"], overshoot))


def exit_approach_fraction(forward, half_length):
    """Smoothly reduce the speed target over half the platform length."""
    t = (1.0 + (forward + EXIT_BRAKE_LEAD_M) / half_length).clip(0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def slew_exit_speed(previous, target, dt):
    return (previous - target - EXIT_MAX_COMMAND_DECEL_MPS2 * dt).clip(0.0) + target


def exit_support_margin(contacts_xy, support, com_xy):
    """Signed distance to the boundary of the convex hull of valid contact points."""
    left, right = zip(*((i, j) for i in range(4) for j in range(i + 1, 4)))
    support = support & torch.isfinite(contacts_xy).all(dim=-1)
    xy = contacts_xy.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0)
    start, end = xy[:, left], xy[:, right]
    edge = end - start
    length_sq = edge.square().sum(dim=-1)
    offsets = xy[:, None] - start[:, :, None]
    cross = edge[..., 0, None] * offsets[..., 1] - edge[..., 1, None] * offsets[..., 0]
    positive = ((cross > 1.0e-7) & support[:, None]).any(dim=-1)
    negative = ((cross < -1.0e-7) & support[:, None]).any(dim=-1)
    boundary = support[:, left] & support[:, right] & (length_sq > 1.0e-10) & (positive ^ negative)
    probe = com_xy[:, None] - start
    side = edge[..., 0] * probe[..., 1] - edge[..., 1] * probe[..., 0]
    outside = ((positive & (side < 0.0)) | (negative & (side > 0.0))) & boundary
    fraction = ((probe * edge).sum(dim=-1) / length_sq.clamp_min(1.0e-10)).clamp(0.0, 1.0)
    distance = torch.linalg.vector_norm(probe - fraction[..., None] * edge, dim=-1)
    distance = distance.masked_fill(~boundary, torch.inf).amin(dim=-1)
    valid = boundary.any(dim=-1) & torch.isfinite(com_xy).all(dim=-1)
    return torch.where(valid, torch.where(outside.any(dim=-1), -distance, distance), 0.0), valid


def exit_forward_pitch_rate(gravity_b, angular_velocity_b):
    # The forward axis pitches down when its projection on gravity increases.
    gx_rate = angular_velocity_b[:, 2] * gravity_b[:, 1] - angular_velocity_b[:, 1] * gravity_b[:, 2]
    transverse = torch.linalg.vector_norm(gravity_b[:, 1:], dim=1)
    rate = gx_rate / transverse.clamp_min(1.0e-6)
    return torch.where((transverse > 1.0e-6) & torch.isfinite(rate), rate, 0.0)


def _collect_exit_diagnostics(state, robot, active, settling, effective_support, contact_xy, normal_force,
                              row_error, roll, pitch_rate, dt):
    for key, value in (("peak_roll_deg", torch.rad2deg(roll)),
                       ("peak_forward_pitch_rate", pitch_rate),
                       ("fr_max_lateral_error_m", row_error[:, LEG_NAMES.index("fr")].abs())):
        peak = state[f"exit_{key}"]
        torch.maximum(peak, torch.where(active & torch.isfinite(value), value, 0.0), out=peak)

    loads = torch.where(effective_support, normal_force, 0.0)
    total = loads.sum(dim=1)
    load_valid = settling & (total > 0.0) & torch.isfinite(total)
    ratio = loads[:, 2:].sum(dim=1) / total.clamp_min(1.0)
    state["exit_rear_load_sum"] += torch.where(load_valid, ratio, 0.0)
    state["exit_rear_load_samples"] += load_valid.float()
    state["exit_rear_load_ratio"].copy_(state["exit_rear_load_sum"] / state["exit_rear_load_samples"].clamp_min(1.0))
    state["exit_rear_load_valid"].copy_(state["exit_rear_load_samples"] > 0.0)

    com = robot.data.subtree_com[:, robot.indexing.root_body_id, :2]
    margin, valid = exit_support_margin(contact_xy, effective_support, com)
    valid &= active
    smallest = torch.where(state["exit_com_margin_valid"] > 0.0,
                           torch.minimum(state["exit_com_margin_m"], margin), margin)
    state["exit_com_margin_m"].copy_(torch.where(valid, smallest, state["exit_com_margin_m"]))
    state["exit_com_margin_valid"].masked_fill_(valid, 1.0)
    state["exit_two_or_fewer_support_s"] += (active & (effective_support.sum(dim=1) <= 2)).float() * dt


def _collect_exit_front_alignment(state, lock_now, holding, four_on_zero, exit_support,
                                  foot_x, foot_velocity_w, level, dt):
    """Use the locked left front as the target for the trailing right front."""
    fl, fr = LEG_NAMES.index("fl"), LEG_NAMES.index("fr")
    left_x, right_x = foot_x[:, fl], foot_x[:, fr]
    reference = state["exit_fl_reference_x"]
    reference.copy_(torch.where(lock_now, left_x, reference))
    initial_lag = state["exit_lock_fr_lag_m"]
    initial_lag.copy_(torch.where(lock_now, left_x - right_x, initial_lag))
    tolerance = EXIT_FRONT_ALIGNMENT_TOL_M
    left_anchored = (left_x - reference).abs() <= tolerance + 1.0e-6
    gap = (left_x - right_x).abs()
    # Pulling the left foot back cannot reduce the right foot's distance to its target.
    error = torch.maximum(gap, (reference - right_x).abs())
    aligned = holding & left_anchored & (error <= tolerance + 1.0e-6)
    confirmed = holding & four_on_zero & level & left_anchored & torch.isfinite(error)
    quality = ((EXIT_FRONT_ALIGNMENT_ZERO_M - error)
               / (EXIT_FRONT_ALIGNMENT_ZERO_M - tolerance)).clamp(0.0, 1.0)
    quality = torch.where(aligned, 1.0, quality)
    best = state["exit_front_alignment_best"]
    improvement = torch.where(confirmed, (quality - best).clamp_min(0.0), 0.0)
    state["exit_front_alignment_pulse"] += improvement
    best.add_(improvement)
    aligned_metric = state["exit_hold_front_aligned"]
    aligned_metric.copy_(torch.where(state["success"] | state["failure"], aligned_metric,
                                     (confirmed & aligned).float()))

    elapsed = state["exit_lock_elapsed_steps"]
    window_open = elapsed < math.ceil(EXIT_FRONT_ADJUST_WINDOW_S / dt - 1.0e-9)
    elapsed.add_(state["exit_hold_locked"].long())
    other_support = exit_support[:, fl] & exit_support[:, 2:].all(dim=1)
    correcting = (holding & level & window_open & left_anchored & (initial_lag > tolerance + 1.0e-6)
                  & (best < 1.0) & ~exit_support[:, fr] & other_support
                  & (right_x < reference) & (foot_velocity_w[:, fr, 0] > 0.05))
    return gap, error, correcting, aligned


def _collect_exit_settle(env, state, robot, all_covered, exit_support, foot_velocity_w, foot_x,
                         rr_approaching, contact_xy, normal_force, row_error):
    dt = env.physics_dt
    strict = state["active_count"] == COMPETITION_STONE_COUNT
    eligible = ~state["failure"] & ~state["success"]
    active_six = strict & eligible

    exit_contact = state["exit_contact_substeps"]
    top_steps = torch.where(strict, math.ceil(EXIT_TOP_CONFIRM_S / dt - 1.0e-9),
                            math.ceil(EXIT_CONTACT_TIME_S / dt - 1.0e-9))
    exit_contact.add_(1).clamp_max_(math.ceil(EXIT_CONTACT_TIME_S / dt)).masked_fill_(~exit_support, 0)
    top_confirmed = (exit_contact >= top_steps[:, None]) & eligible[:, None]
    state["exit_visited"] |= top_confirmed
    new_top = top_confirmed & all_covered[:, None] & ~state["exit_rewarded"]
    rear_multiplier = torch.where(strict, 1.5, 1.0)
    state["exit_landing_pulse"] += new_top[:, :2].sum(dim=1) + rear_multiplier * new_top[:, 2:].sum(dim=1)
    state["exit_rewarded"] |= new_top

    forward, lateral = _exit_center_offsets(env, state, robot)
    body_on_top = (forward.abs() <= PLATFORM_SIZE / 2) & (lateral.abs() <= PLATFORM_SIZE / 2)
    all_supported = exit_support.all(dim=1)
    support_count = exit_support.sum(dim=1)
    linear_speed = torch.linalg.vector_norm(robot.root_link_lin_vel_w, dim=1)
    gravity = robot.projected_gravity_b
    tilt = torch.atan2(torch.linalg.vector_norm(gravity[:, :2], dim=1), -gravity[:, 2])
    level = tilt <= EXIT_TILT_TOL_RAD

    settling_before = state["stage"] == 3
    enter_settle = active_six & all_covered & state["exit_visited"].all(dim=1) & ~settling_before
    arrived = ~strict & eligible & state["exit_visited"].all(dim=1)
    state["stage"].masked_fill_(arrived | enter_settle, 3)
    state["platform_transition"] &= state["stage"] == 2
    settling = active_six & (state["stage"] == 3)

    approach = (active_six & all_covered & state["exit_visited"][:, :2].all(dim=1)
                & torch.isfinite(forward) & (forward >= -PLATFORM_SIZE / 2 - EXIT_BRAKE_LEAD_M))
    brake_start = (approach | enter_settle) & ~state["exit_braking_started"]
    state["exit_brake_start_speed_mps"].copy_(torch.where(
        brake_start & torch.isfinite(linear_speed), linear_speed, state["exit_brake_start_speed_mps"]))
    state["exit_braking_started"] |= brake_start
    braking = active_six & state["exit_braking_started"]
    fraction = exit_approach_fraction(forward.nan_to_num(nan=-PLATFORM_SIZE), PLATFORM_SIZE / 2)
    brake_fraction = state["exit_brake_fraction"]
    torch.maximum(brake_fraction, torch.where(approach, fraction, 0.0), out=brake_fraction)
    cruise = state["episode_speed"]
    previous_speed = torch.where(braking & ~brake_start, state["exit_command_mps"], cruise)
    target = cruise + (EXIT_APPROACH_SPEED_MPS - cruise) * brake_fraction
    state["exit_command_mps"].copy_(torch.where(settling, 0.0, slew_exit_speed(previous_speed, target, dt)))

    # Count only the physical samples during which the policy actually received zero.
    zero_command = env.command_manager.get_command("twist")[:, 0] == 0.0
    zero_in_effect = settling & ~enter_settle & zero_command & (state["exit_command_mps"] == 0.0)
    first_zero = zero_in_effect & ~state["exit_zero_reached"]
    state["exit_zero_command_speed_mps"].copy_(torch.where(
        first_zero & torch.isfinite(linear_speed), linear_speed, state["exit_zero_command_speed_mps"]))
    state["exit_zero_reached"] |= first_zero
    confirm_steps = math.ceil(EXIT_TOP_CONFIRM_S / dt - 1.0e-9)
    four_now = active_six & all_covered & all_supported
    four_support_steps = state["exit_four_support_substeps"]
    four_support_steps.add_(1).clamp_max_(confirm_steps).masked_fill_(~four_now, 0)
    four_confirmed = settling & (four_support_steps >= confirm_steps)
    state["exit_four_support_rate"].masked_fill_(four_confirmed, 1.0)
    first_four_support = four_confirmed & ~state["exit_support_grace_done"]
    state["exit_landing_pulse"] += 3.0 * first_four_support.float()
    state["exit_support_grace_done"] |= four_confirmed
    _collect_exit_foot_placement(
        state, foot_x, top_confirmed, body_on_top, active_six, all_covered, rr_approaching, four_confirmed, dt,
    )
    zero_steps = state["exit_zero_support_substeps"]
    zero_steps.add_(1).clamp_max_(confirm_steps).masked_fill_(~(four_now & body_on_top & zero_in_effect), 0)

    locked = state["exit_hold_locked"]
    lock_now = (zero_steps >= confirm_steps) & ~locked
    for key, value in (("exit_hold_offset_m", forward), ("exit_hold_lateral_m", lateral),
                       ("exit_lock_speed_mps", linear_speed), ("exit_lock_support", support_count),
                       ("exit_lock_x_m", forward)):
        state[key].copy_(torch.where(lock_now & torch.isfinite(value), value, state[key]))
    locked |= lock_now
    shaping_stance = settling & locked & zero_in_effect & body_on_top
    front_gap, front_error, correcting_fr, front_aligned = _collect_exit_front_alignment(
        state, lock_now, shaping_stance, zero_steps >= confirm_steps, exit_support,
        foot_x, foot_velocity_w, level, dt,
    )

    arrival = settling & body_on_top & (tilt <= math.radians(25.0)) & ~state["exit_arrival_paid"]
    state["exit_arrival_paid"] |= arrival
    # A low tilt is required for the bonus, even when the position reference is already locked.
    stable_arrival = settling & (zero_steps >= confirm_steps) & level & ~state["exit_stable_arrival_paid"]
    state["exit_stable_arrival_paid"] |= stable_arrival
    state["exit_arrival_pulse"] += 0.25 * arrival.float() + 0.75 * stable_arrival.float()

    elapsed = state["exit_settle_substeps"]
    grace = (elapsed.float() * dt / EXIT_SUPPORT_GRACE_S).clamp_max(1.0)
    grace = torch.where(state["exit_support_grace_done"], 1.0, grace)
    elapsed += settling.long()
    missing_support = (4 - support_count).float()
    missing_time = torch.where(settling, missing_support * dt, 0.0)
    left_front = LEG_NAMES.index("fl")
    left_front_unloaded = (active_six & all_covered & body_on_top & ~settling
                           & state["exit_visited"][:, left_front] & ~exit_support[:, left_front])
    approach_braking = braking & ~settling
    effective_support = state["effective_support"]
    phase_support_count = torch.where(settling, support_count, effective_support.sum(dim=1))
    deficit_time = torch.where(braking, (3 - phase_support_count).clamp_min(0), 0).float() * dt
    left_front_loss_time = left_front_unloaded.float() * dt
    state["exit_left_front_prelock_unloaded_s"] += left_front_loss_time
    state["exit_missing_support_time"] += missing_time
    # Preserve the cost of falling below three supports during the settling grace period.
    state["exit_support_cost_time"] += torch.maximum(
        torch.maximum(deficit_time, left_front_loss_time),
        missing_time * grace * torch.where(correcting_fr, 0.2, 1.0),
    )

    hold_error = torch.linalg.vector_norm(
        torch.stack((forward - state["exit_hold_offset_m"], lateral - state["exit_hold_lateral_m"]), dim=1),
        dim=1,
    )
    center_cost = deadband_cost(hold_error, EXIT_CENTER_TOLERANCE_M, EXIT_CENTER_COST_SCALE_M)
    balance_cost = deadband_cost(tilt, EXIT_BALANCE_TILT_TOL_RAD, EXIT_BALANCE_TILT_COST_SCALE_RAD)
    state["exit_center_cost_time"] += torch.where(settling & locked & torch.isfinite(hold_error), center_cost, 0.0) * dt
    state["exit_balance_cost_time"] += torch.where(settling & torch.isfinite(tilt), balance_cost, 0.0) * dt
    # Shape the final stance after the zero-command support window has been confirmed.
    wider_pair = (row_error[:, 0::2] - row_error[:, 1::2]).amax(dim=1).clamp_min(0.0)
    stance_cost = (
        deadband_cost(tilt, math.radians(4.0), math.radians(6.0))
        + deadband_cost(front_error, EXIT_FRONT_ALIGNMENT_TOL_M, 0.07)
        + ((front_error - 0.10) / 0.20).clamp(0.0, 1.5)
        + deadband_cost(wider_pair, 0.04, 0.08)
    ) / 3.0
    state["exit_stance_shape_cost_time"] += torch.where(
        shaping_stance & torch.isfinite(stance_cost), stance_cost, 0.0,
    ) * dt
    for key, value in (("exit_hold_tilt_deg", torch.rad2deg(tilt)), ("exit_hold_front_x_gap_m", front_gap),
                       ("exit_hold_width_excess_m", wider_pair)):
        state[key].copy_(torch.where(shaping_stance & torch.isfinite(value), value, state[key]))
    level_score = (1.0 - tilt / EXIT_TILT_TOL_RAD).clamp(0.0, 1.0)
    state["exit_level_reward_time"] += torch.where(settling & torch.isfinite(level_score), level_score, 0.0) * dt
    reward_support = level & ((settling & body_on_top) | (approach_braking & (support_count >= 2)))
    state["exit_four_support_reward_time"] += (reward_support & (phase_support_count == 4)).float() * dt
    state["exit_three_support_reward_time"] += (reward_support & (phase_support_count == 3)).float() * dt
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2]).abs().nan_to_num()
    pitch_rate = exit_forward_pitch_rate(gravity, robot.root_link_ang_vel_b).clamp_min(0.0)
    state["exit_roll_cost_time"] += torch.where(
        braking, deadband_cost(roll, math.radians(5.0), math.radians(10.0)), 0.0) * dt
    state["exit_forward_pitch_rate_cost_time"] += torch.where(
        braking, deadband_cost(pitch_rate, 0.20, 0.80), 0.0) * dt
    _collect_exit_diagnostics(state, robot, braking, settling, effective_support, contact_xy, normal_force,
                              row_error, roll, pitch_rate, dt)
    required = math.ceil(EXIT_SETTLE_TIME_S / dt - 1.0e-9)
    angular_speed = torch.linalg.vector_norm(robot.root_link_ang_vel_w, dim=1)
    foot_speed = torch.linalg.vector_norm(foot_velocity_w, dim=-1)
    height_error = robot.root_link_pos_w[:, 2] - state["startup_spawn_z"]
    height_cost = deadband_cost(height_error, 0.03, 0.06)
    motion_cost = torch.maximum(
        deadband_cost(linear_speed, 0.02, 0.13), deadband_cost(angular_speed, 0.10, 0.50),
    )
    other_speed = torch.maximum(foot_speed[:, 0], foot_speed[:, 2:].amax(dim=1))
    penalized_speed = torch.where(correcting_fr, other_speed, foot_speed.amax(dim=1))
    motion_cost = torch.maximum(motion_cost, deadband_cost(penalized_speed, 0.02, 0.18))
    state["exit_height_cost_time"] += torch.where(settling & torch.isfinite(height_cost), height_cost, 0.0) * dt
    state["exit_motion_cost_time"] += torch.where(settling & torch.isfinite(motion_cost), motion_cost, 0.0) * dt
    height_ok = height_error.abs() <= EXIT_HEIGHT_TOL_M
    linear_quiet = linear_speed <= EXIT_LINEAR_SPEED_MPS
    angular_quiet = angular_speed <= EXIT_ANGULAR_SPEED_RADPS
    feet_quiet = (foot_speed <= EXIT_FOOT_SPEED_MPS).all(dim=1)
    stable = (settling & zero_in_effect & body_on_top & all_covered & all_supported
              & level & height_ok & linear_quiet & angular_quiet & feet_quiet & front_aligned)

    trace = getattr(env, "_stepping_exit_trace", None)
    if trace is not None:
        # Report both the simultaneous contact window and the success predicates.
        near_exit = active_six & (body_on_top | state["exit_visited"].any(dim=1)) & ~locked
        trace["before_lock"] += near_exit[:, None] & torch.stack(
            (torch.ones_like(body_on_top), ~all_covered, ~body_on_top, ~all_supported), dim=1,
        )
        torch.maximum(trace["peak_lock_steps"], four_support_steps, out=trace["peak_lock_steps"])
        trace["after_lock"] += (settling & locked)[:, None] & torch.stack(
            (torch.ones_like(all_supported), ~all_supported, ~level, ~linear_quiet, ~angular_quiet, ~feet_quiet,
             ~height_ok, ~body_on_top, ~front_aligned), dim=1,
        )
    stable_steps = state["exit_stable_substeps"]
    stable_steps.add_(stable.long()).clamp_max_(required).masked_fill_(~stable & ~state["success"], 0)
    best_stable = state["exit_best_stable_substeps"]
    state["exit_stability_pulse"] += (stable_steps - best_stable).clamp_min(0).float() / required
    best_stable.copy_(torch.maximum(best_stable, stable_steps))
    success_event = arrived | (settling & (stable_steps >= required))
    state["success"] |= success_event
    state["success_pulse"] += success_event.float()


def _collect_no_forward_step_cost(state, robot, surface, completed_step, physics_dt):
    startup_done = state["startup_closed"] | (state["startup_rise_substeps"] == 0)
    traversing = (state["stage"] == 2) & ~state["failure"] & startup_done
    grace = math.ceil(NO_FORWARD_STEP_GRACE_S / physics_dt)
    elapsed = state["no_forward_step_substeps"]
    elapsed.add_(1).clamp_max_(grace + 1).masked_fill_(~traversing | completed_step.any(dim=1), 0)
    overdue = elapsed > grace

    last_surface = state["left_front_handoff"].last_surface
    feet_on_same_surfaces = ((surface >= 0) & (surface == last_surface)).all(dim=1)
    linear_speed = torch.linalg.vector_norm(robot.root_link_lin_vel_w, dim=1)
    angular_speed = torch.linalg.vector_norm(robot.root_link_ang_vel_w, dim=1)
    linear_cost = ((linear_speed - 0.03) / 0.12).clamp(0.0, 1.0)
    angular_cost = ((angular_speed - 0.15) / 0.60).clamp(0.0, 1.0)
    rocking = torch.maximum(linear_cost, angular_cost).nan_to_num(nan=0.0)
    motion_cost = torch.where(feet_on_same_surfaces, rocking, 0.0)
    cost = torch.where(overdue, 0.2 + 0.8 * motion_cost, 0.0)
    state["no_forward_step_cost_time"] += cost * physics_dt
    state["no_forward_step_time_s"] += overdue.float() * physics_dt


def _collect_left_front_foothold_cost(state, foot_local, knee_angle, surface, target, traversing, physics_dt):
    x, y, z = foot_local.unbind(dim=1)
    height = z - PLATFORM_HEIGHT
    previous_height = state["left_front_previous_height"]
    descending = (height < previous_height - 0.03 * physics_dt) & torch.isfinite(previous_height)
    previous_height.copy_(height)

    target_is_stone = target != EXIT_SURFACE
    slot = (target - 1).clamp_max(MAX_STONES - 1)
    stone_xy = state["stone_centers"][:, :, :2].gather(1, slot[:, None, None].expand(-1, 1, 2)).squeeze(1)
    target_y = torch.where(target_is_stone, stone_xy[:, 1], 0.0)
    half_size = torch.where(target_is_stone, state["stone_half_size"], PLATFORM_SIZE / 2)
    exit_start = state["right_platform_start"]
    front_edge = torch.where(target_is_stone, stone_xy[:, 0] + half_size, exit_start + EXIT_FIRST_LANDING_MAX_M)
    safe_x_min = torch.where(target_is_stone, stone_xy[:, 0] - half_size + LANDING_EDGE_MARGIN,
                             exit_start + EXIT_FIRST_LANDING_MIN_M)
    safe_x_max = torch.where(target_is_stone, front_edge - LANDING_EDGE_MARGIN, front_edge)
    handoff = state["left_front_handoff"]
    air = surface < 0

    past_front = ((x - front_edge - 0.02).clamp_min(0.0) / 0.07).square().clamp_max(1.0)
    past_front = torch.where(surface != handoff.last_surface[:, 0], past_front, 0.0)

    outside_x = torch.maximum(safe_x_min - x, x - safe_x_max)
    outside_y = (y - target_y).abs() - half_size + LANDING_EDGE_MARGIN
    outside_safe_top = torch.maximum(outside_x, outside_y).clamp_min(0.0)
    near_top = (1.0 - height / 0.07).clamp(0.0, 1.0)
    missed_landing = (outside_safe_top / 0.05).square().clamp_max(1.0) * near_top
    missed_landing = torch.where(descending & air, missed_landing, 0.0)

    flexion_deficit = (math.radians(20.0) + knee_angle).clamp_min(0.0)
    straight_knee = (flexion_deficit / math.radians(15.0)).square().clamp_max(1.0)
    straight_knee = torch.where(air & torch.isfinite(knee_angle), straight_knee, 0.0)
    route_origin = handoff.left_front_route_surface
    active = traversing & (route_origin >= 0) & (route_origin != EXIT_SURFACE) & torch.isfinite(foot_local).all(dim=1)
    cost = torch.maximum(torch.maximum(past_front, missed_landing), straight_knee)
    state["left_front_overreach_cost_time"] += torch.where(active, cost, 0.0) * physics_dt


def collect_stepping_stones_substep(
    env, landing_reach_margin_m: float = LANDING_REACH_MARGIN_M,
    landing_reach_scale_m: float = LANDING_REACH_SCALE_M,
    body_progress_speed_tau_s: float = BODY_PROGRESS_SPEED_TAU_S,
    stance_slip_tolerance_mps: float = STANCE_SLIP_TOLERANCE_MPS,
    stance_lateral_scale_mps: float = STANCE_LATERAL_SCALE_MPS,
    follow_air_time_s: float = FOLLOW_AIR_TIME_S,
    follow_entry_distance_m: float = FOLLOW_ENTRY_DISTANCE_M,
    follow_stone_distance_m: float = FOLLOW_STONE_DISTANCE_M,
    follow_body_progress_m: float = FOLLOW_BODY_PROGRESS_M,
    startup_hold_s: float = STARTUP_HOLD_S,
    startup_contact_grace_s: float = STARTUP_CONTACT_GRACE_S,
    startup_hold_max_xy_m: float = STARTUP_HOLD_MAX_XY_M,
    startup_hold_max_up_m: float = STARTUP_HOLD_MAX_UP_M,
    low_clearance_m: float = LOW_CLEARANCE_M,
    low_clearance_speed_tolerance_mps: float = LOW_CLEARANCE_SPEED_TOL_MPS,
    low_clearance_full_speed_mps: float = LOW_CLEARANCE_FULL_SPEED_MPS,
    hip_abduction_symmetry_tolerance_degrees: float = HIP_ABDUCTION_SYMMETRY_TOLERANCE_DEG,
    hip_abduction_symmetry_scale_degrees: float = HIP_ABDUCTION_SYMMETRY_SCALE_DEG,
    foot_row_tolerance_m: float = FOOT_ROW_TOLERANCE_M,
    foot_row_scale_m: float = FOOT_ROW_SCALE_M,
) -> torch.Tensor:
    """Track free gait contacts, progress and failures at physics frequency."""
    state = _state(env)
    new_control_step = state["last_control_step"] != env.common_step_counter
    state["swing_speed"].begin_control_step(new_control_step)
    state["startup_hold_cost_time"].masked_fill_(new_control_step[:, None], 0.0)
    for key in ("cover_pulse", "success_pulse", "foot_progress_pulse", "body_progress_pulse",
                "startup_hold_time",
                "startup_position_time", "startup_support_time", "startup_both_front_time",
                "startup_completion_pulse", "startup_clean_first_pulse",
                "leg_follow_pulse", "same_row_landing_pulse",
                "stance_backstroke_score_time",
                "low_clearance_cost_time", "gap_drop_cost_time", "gap_descent_cost_time",
                "swing_height_cost_time", "swing_backtrack_cost_time", "landing_speed_cost_time",
                "exit_approach_pulse", "dismount_pulse",
                "hip_abduction_symmetry_cost_time", "foot_row_cost_time",
                "shin_stone_cost_time", "foot_side_cost_time", "shin_support_this_step",
                "shin_contact_pulse",
                "startup_right_front_support_cost_time", "startup_right_front_early_pulse",
                "knee_reverse_cost_time", "foot_above_knee_cost_time", "landing_reach_cost_time",
                "exit_landing_pulse", "exit_rear_alignment_pulse", "exit_fl_retreat_cost_time",
                "exit_front_alignment_pulse",
                "exit_rr_overshoot_cost_time", "exit_arrival_pulse",
                "exit_floor_landing_pulse", "exit_support_cost_time",
                "exit_level_reward_time", "exit_center_cost_time",
                "exit_balance_cost_time", "exit_height_cost_time", "exit_motion_cost_time",
                "exit_stance_shape_cost_time",
                "exit_four_support_reward_time", "exit_three_support_reward_time",
                "exit_roll_cost_time", "exit_forward_pitch_rate_cost_time", "exit_stability_pulse"):
        state[key].masked_fill_(new_control_step, 0.0)
    state["last_control_step"].fill_(env.common_step_counter)

    sensor = env.scene["stepping_foot_contact"].data
    if sensor.found is None or sensor.pos is None or sensor.normal is None or sensor.force is None:
        raise RuntimeError("Stepping-stone foot contacts require found, pos, normal and force.")
    contacts = state["contact_ids"]
    found = sensor.found[:, contacts] > 0
    contact_pos = sensor.pos[:, contacts]
    normal_z = sensor.normal[:, contacts, 2]
    stone_top, left_top, right_top, ground = _top_contact_masks(env, state, found, contact_pos, normal_z)
    legal_support = stone_top.any(dim=2) | left_top | right_top
    state["legal_support"] = legal_support
    physics_dt = env.physics_dt

    shin = env.scene["stepping_shin_contact"].data
    if shin.found is None or shin.force is None or shin.pos is None:
        raise RuntimeError("Shin contact sensor requires found, force and pos fields.")
    local_shin = shin.pos - env.scene.env_origins[:, None, :]
    delta_shin = local_shin[:, :, None, :] - state["stone_centers"][:, None, :, :]
    on_stone = ((delta_shin[..., :2].abs() <= state["stone_half_size"][:, None, None, None] + 0.01).all(dim=-1)
                & (local_shin[:, :, None, 2] >= -0.01)
                & (local_shin[:, :, None, 2] <= PLATFORM_HEIGHT + 0.01)
                & _active_mask(state)[:, None, :]).any(dim=-1)
    sx, sy, sz = local_shin.unbind(dim=-1)
    exit_start = state["right_platform_start"][:, None]
    platform_contact = (((sx >= -0.01) & (sx <= PLATFORM_SIZE + 0.01)
                         | ((sx >= exit_start - 0.01) & (sx <= exit_start + PLATFORM_SIZE + 0.01)))
                        & (sy.abs() <= PLATFORM_SIZE / 2 + 0.01) & (sz > 0.01) & (sz <= PLATFORM_HEIGHT + 0.01))
    force = torch.linalg.vector_norm(shin.force, dim=-1)
    raised_contact = (shin.found > 0) & (on_stone | platform_contact) & torch.isfinite(force)
    shin_cost = torch.where(raised_contact, ((force - 2.0).clamp_min(0.0) / 18.0).clamp_max(1.0), 0.0)
    state["shin_stone_cost_time"] += shin_cost.amax(dim=1) * physics_dt
    shin_force = torch.where(raised_contact, force, 0.0).reshape(env.num_envs, len(LEG_NAMES), -1)
    shin_force = shin_force.amax(dim=-1)[:, state["shin_ids"]]
    shin_events = shin_contact_events(
        shin_force, state["shin_loaded_substeps"], state["shin_released_substeps"],
        state["shin_support_latched"], physics_dt,
    )
    shin_event_count = shin_events.sum(dim=1).float() * (~state["failure"] & ~state["success"])
    state["shin_contact_pulse"] += shin_event_count
    state["shin_contact_events"] += shin_event_count
    vertical = torch.where(raised_contact, (-shin.force[..., 2]).clamp_min(0.0), 0.0)
    shin_load = vertical.reshape(env.num_envs, len(LEG_NAMES), -1).sum(dim=-1)[:, state["shin_ids"]]
    shin_borrowing = shin_load >= SHIN_SUPPORT_N
    state["shin_support_this_step"] |= shin_borrowing.any(dim=1)
    state["shin_borrow_time"] += shin_borrowing.any(dim=1).float() * physics_dt

    foot_normal_force = sensor.force[:, contacts, 0]
    contact_height = contact_pos[..., 2] - env.scene.env_origins[:, 2:3]
    side_contact = found & ~ground & (normal_z.abs() < MIN_TOP_NORMAL_Z) & (contact_height <= PLATFORM_HEIGHT + TOP_CONTACT_Z_TOL)
    side_cost = torch.where(side_contact & torch.isfinite(foot_normal_force),
                            ((foot_normal_force - 2.0) / 18.0).clamp(0.0, 1.0), 0.0)
    state["foot_side_cost_time"] += side_cost.amax(dim=1) * physics_dt

    effective_support = legal_support & torch.isfinite(foot_normal_force) & (foot_normal_force >= MIN_FOOT_SUPPORT_N) & ~shin_borrowing
    state["effective_support"] = effective_support
    stone_surface = stone_top.long().argmax(dim=2) + 1
    surface = torch.where(stone_top.any(dim=2), stone_surface, -1)
    surface.masked_fill_(left_top, 0).masked_fill_(right_top, EXIT_SURFACE)
    support_surface = state["support_surface"]
    support_steps = state["support_substeps"]
    confirm_steps = math.ceil(FORWARD_STEP_CONFIRM_S / physics_dt)
    # A foot already on a stone must still carry load for a full window after the start signal.
    hold = state["startup_hold"]
    confirmed_landing = free_support_confirmation(
        support_surface, support_steps, surface,
        effective_support & (~hold.holding[:, None] | (surface == 0)), confirm_steps,
    )

    active = ~state["failure"] & ~state["success"]
    illegal_ground = ground
    ground_hit = illegal_ground.any(dim=1)
    robot = env.scene["robot"].data
    foot_bottom = _foot_bottom(env, state)
    local_feet = foot_bottom - env.scene.env_origins[:, None, :]
    foot_reference_z = env.scene.env_origins[:, 2:3] + PLATFORM_HEIGHT
    holding = hold.update(
        foot_bottom, surface, effective_support, active, physics_dt,
        hold_s=startup_hold_s, contact_grace_s=startup_contact_grace_s,
        max_xy_m=startup_hold_max_xy_m, max_up_m=startup_hold_max_up_m,
    )
    state["startup_hold_time"] += holding.float() * physics_dt
    state["startup_hold_cost_time"] += hold.violation * physics_dt
    state["startup_position_time"] += holding * hold.position_cost * physics_dt
    state["startup_support_time"] += (holding & hold.all_ready) * physics_dt
    both_lost = hold.violation[:, :2].all(dim=1) & ~effective_support[:, :2].any(dim=1)
    state["startup_both_front_time"] += both_lost * physics_dt
    state["startup_completion_pulse"] += (holding & ~hold.holding & hold.completed).float()
    reach_cost, reach_excess = landing_reach_cost(
        robot.body_link_pos_w[:, state["hip_body_ids"]], foot_bottom, state["max_leg_reach"],
        foot_reference_z, effective_support,
        margin_m=landing_reach_margin_m, scale_m=landing_reach_scale_m,
    )
    state["landing_reach_cost_time"] += torch.where(active, reach_cost, 0.0) * physics_dt
    state["peak_landing_reach_excess_m"] = torch.maximum(
        state["peak_landing_reach_excess_m"], torch.where(active, reach_excess, 0.0),
    )
    startup_guard = state["first_stone_front_support"]
    waiting = startup_guard.waiting
    startup_violation = startup_guard.update(
        surface, effective_support, confirmed_landing, active & ~holding, physics_dt,
        right_front_position=foot_bottom[:, LEG_NAMES.index("fr")],
    )
    state["startup_right_front_support_cost_time"] += startup_violation.float() * physics_dt
    state["startup_right_front_early_pulse"] += startup_guard.early_step_event.float()
    state["startup_clean_first_pulse"] += (
        waiting & startup_guard.released & hold.completed & (startup_guard.early_steps == 0)
        & confirmed_landing[:, 1] & (surface[:, 1] == 0)
    ).float()
    foot_height_cost = foot_above_spawn_knee_cost(foot_bottom[..., 2], state["spawn_knee_height_w"], 0.05)
    state["foot_above_knee_cost_time"] += torch.where(active, foot_height_cost, 0.0) * physics_dt
    foot_height_excess = (foot_bottom[..., 2] - state["spawn_knee_height_w"]).clamp_min(0.0)
    foot_height_excess = torch.where(torch.isfinite(foot_height_excess), foot_height_excess, 0.0).amax(dim=1)
    state["peak_foot_above_spawn_knee_m"] = torch.maximum(
        state["peak_foot_above_spawn_knee_m"], torch.where(active, foot_height_excess, 0.0),
    )
    knee_angles = robot.joint_pos[:, state["knee_ids"]]
    knee_cost = knee_min_flexion_cost(knee_angles)
    state["knee_reverse_cost_time"] += torch.where(active, knee_cost, 0.0) * physics_dt
    nonpositive_flexion = (torch.isfinite(knee_angles) & (knee_angles >= 0.0)).any(dim=1)
    state["knee_nonpositive_time_s"] += (active & nonpositive_flexion).float() * physics_dt
    reverse_degrees = torch.rad2deg(torch.where(torch.isfinite(knee_angles), knee_angles, 0.0).clamp_min(0.0)).amax(dim=1)
    state["peak_knee_reverse_deg"] = torch.maximum(
        state["peak_knee_reverse_deg"], torch.where(active, reverse_degrees, 0.0),
    )
    root_x = robot.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    root_z = robot.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    gravity = robot.projected_gravity_b
    tilt = torch.atan2(torch.linalg.vector_norm(gravity[:, :2], dim=1), -gravity[:, 2])
    duration_steps = math.ceil(0.10 / physics_dt)
    state["tilt_bad_substeps"].add_(1).clamp_max_(duration_steps).masked_fill_(~(tilt > math.radians(60.0)), 0)
    state["body_low_substeps"].add_(1).clamp_max_(duration_steps).masked_fill_(~(root_z < PLATFORM_HEIGHT + 0.18), 0)
    state["failure_ground_feet"] |= illegal_ground
    state["failure_low_body"] |= state["body_low_substeps"] >= duration_steps
    state["failure_tilt"] |= state["tilt_bad_substeps"] >= duration_steps
    state["failure"] |= ground_hit | state["failure_tilt"] | state["failure_low_body"]
    foot_velocity_w = _foot_center_velocity_w(env, state)
    joint_ids = state["swing_speed_joint_ids"]
    state["swing_speed"].update(
        robot.joint_vel[:, joint_ids].reshape(env.num_envs, 4, 3), foot_velocity_w,
        robot.qfrc_actuator[:, joint_ids].reshape(env.num_envs, 4, 3),
        effective_support, found, surface, confirmed_landing,
        active & (state["stage"] == 2) & ~holding, active, physics_dt,
    )
    drop_cost, gap_clearance, descent_cost, high_cost, landing_speed = gap_costs(
        local_feet, state["stone_centers"],
        state["stone_half_size"], state["active_count"], state["right_platform_start"],
        effective_support, active & ~holding, foot_velocity_w[..., 2],
    )
    state["gap_drop_cost_time"] += drop_cost.sum(dim=1) * physics_dt
    state["gap_drop_time"] += (drop_cost > 0.0).float() * physics_dt
    state["success"] &= ~state["failure"]
    traversing = active & (state["stage"] == 2) & ~state["failure"]
    moving = traversing & ~holding
    # Both rear feet approach a reachable strip just inside the exit, from their own last stone.
    rear = slice(2, 4)
    rear_x, rear_y, rear_z = local_feet[:, rear].unbind(dim=-1)
    source_edge = state["stone_centers"][:, 4:6, 0] + state["stone_half_size"][:, None]
    source = surface.new_tensor((5, 6))
    crossing = ((active & ~holding & (state["stage"] == 2)
                 & (state["active_count"] == COMPETITION_STONE_COUNT))[:, None]
                & (state["leg_follow"].last_surface[:, rear] == source)
                & ~(effective_support[:, rear] & (surface[:, rear] == source))
                & ~state["exit_visited"][:, rear] & (rear_x >= source_edge - 0.02))
    arrived = crossing & confirmed_landing[:, rear] & right_top[:, rear] & moving[:, None]
    state["rl_5_to_exit_started"].masked_fill_(crossing[:, 0] & (rear_x[:, 0] >= source_edge[:, 0]), 1.0)
    state["rl_5_to_exit_landed"].masked_fill_(arrived[:, 0], 1.0)
    state["rl_5_to_exit_drop_s"] += (crossing[:, 0] & (drop_cost[:, 2] > 0.0)) * physics_dt
    exit_inset = torch.minimum(rear_x - state["right_platform_start"][:, None], PLATFORM_SIZE / 2 - rear_y.abs())
    edge_weight = 1.0 - _smooth_step(exit_inset / EXIT_APPROACH_MARGIN_M)
    source_weight = _smooth_step((rear_x - source_edge + 0.02) / 0.02)
    shortage = ((PLATFORM_HEIGHT + EXIT_APPROACH_CLEARANCE_M - rear_z)
                / EXIT_APPROACH_CLEARANCE_M).clamp(0.0, 1.0)
    risk = torch.maximum(descent_cost[:, rear], source_weight * edge_weight * shortage.square())
    descent_cost[:, rear] = torch.where(
        crossing & ~effective_support[:, rear] & torch.isfinite(risk), 2.0 * risk, descent_cost[:, rear],
    )
    target_x = state["right_platform_start"][:, None] + EXIT_APPROACH_MARGIN_M
    progress = ((rear_x - source_edge) / (target_x - source_edge).clamp_min(0.05)).clamp(0.0, 1.0)
    safe_swing = (rear_z >= PLATFORM_HEIGHT + 0.04) & (rear_y.abs() <= PLATFORM_SIZE / 2 - EXIT_APPROACH_MARGIN_M)
    qualified = crossing & moving[:, None] & (safe_swing | arrived) & torch.isfinite(progress)
    best = state["exit_approach_best"][:, rear]
    new_progress = torch.where(qualified, (progress - best).clamp_min(0.0), 0.0)
    best.add_(new_progress)
    state["exit_approach_pulse"] += new_progress.sum(dim=1)
    state["gap_descent_cost_time"] += descent_cost.sum(dim=1) * moving * physics_dt
    state["swing_height_cost_time"] += high_cost.sum(dim=1) * moving * physics_dt
    state["landing_speed_cost_time"] += landing_speed.sum(dim=1) * moving * physics_dt
    backward, backtrack = swing_backtrack(
        state["swing_frontier_x"], local_feet[..., 0], confirmed_landing,
        moving[:, None] & ~effective_support & ~state["exit_visited"],
    )
    state["swing_backtrack_cost_time"] += backward.sum(dim=1) * physics_dt
    state["peak_swing_backtrack_m"] = torch.maximum(state["peak_swing_backtrack_m"], backtrack.amax(dim=1))

    hip_angles = robot.joint_pos[:, state["hip_abduction_ids"]]
    hip_cost = hip_abduction_symmetry_cost(
        hip_angles, hip_abduction_symmetry_tolerance_degrees, hip_abduction_symmetry_scale_degrees,
    )
    posture_active = active & ~state["failure"]
    state["hip_abduction_symmetry_cost_time"] += torch.where(posture_active, hip_cost, 0.0) * physics_dt
    hip_error = torch.rad2deg(hip_abduction_symmetry_errors(hip_angles)).abs()
    hip_error = torch.where(torch.isfinite(hip_error), hip_error, 0.0)
    state["hip_abduction_pair_error_deg"].copy_(hip_error)
    hip_error = hip_error.amax(dim=1)
    state["peak_hip_abduction_pair_error_deg"] = torch.maximum(
        state["peak_hip_abduction_pair_error_deg"], torch.where(posture_active, hip_error, 0.0),
    )
    row_y = state["stone_centers"][:, :2, 1].repeat(1, 2)
    row_error = foot_bottom[..., 1] - env.scene.env_origins[:, 1:2] - row_y
    row_cost = foot_row_alignment_cost(row_error, foot_row_tolerance_m, foot_row_scale_m)
    row_error_abs = torch.where(torch.isfinite(row_error), row_error.abs(), 0.0)
    state["foot_row_error_m"].copy_(row_error_abs)
    row_error_max = row_error_abs.amax(dim=1)
    state["peak_foot_row_error_m"] = torch.maximum(
        state["peak_foot_row_error_m"], torch.where(moving, row_error_max, 0.0),
    )

    state["foot_unloaded_time"] = torch.where(
        traversing[:, None] & ~confirmed_landing, state["foot_unloaded_time"] + physics_dt, 0.0,
    )
    state["peak_foot_unloaded_time"] = torch.maximum(
        state["peak_foot_unloaded_time"], state["foot_unloaded_time"],
    )

    clean_motion = (effective_support.sum(dim=1) >= 2) & ~shin_borrowing.any(dim=1)
    body_frontier = state["body_frontier_x"]
    body_delta = (root_x - body_frontier).clamp_min(0.0)
    valid_body_progress = moving & clean_motion & torch.isfinite(root_x) & (body_delta > 0.0)
    state["body_progress_pulse"] += torch.where(valid_body_progress, body_delta, 0.0)
    state["body_progress_distance"] += torch.where(valid_body_progress, body_delta, 0.0)
    progress_speed = torch.where(valid_body_progress, body_delta / physics_dt, 0.0)
    speed_alpha = 1.0 - math.exp(-physics_dt / body_progress_speed_tau_s)
    state["body_progress_speed_mps"] = torch.where(
        moving, state["body_progress_speed_mps"].lerp(progress_speed, speed_alpha), 0.0,
    )
    low_motion_cost = low_clearance_motion_cost(
        foot_bottom, foot_velocity_w, foot_reference_z, moving,
        clearance_m=low_clearance_m, speed_tolerance_mps=low_clearance_speed_tolerance_mps,
        full_speed_mps=low_clearance_full_speed_mps,
    )
    clearance_cost = torch.maximum(low_motion_cost, gap_clearance * moving[:, None])
    state["low_clearance_cost_time"] += clearance_cost.sum(dim=1) * physics_dt
    state["low_clearance_motion_time"] += (low_motion_cost > 0.0).float() * physics_dt
    stance_score = stance_backstroke_score(
        robot.root_link_lin_vel_w, foot_velocity_w, confirmed_landing,
        env.command_manager.get_command("twist")[:, 0], progress_speed,
        moving, shin_borrowing.any(dim=1),
        slip_tolerance_mps=stance_slip_tolerance_mps, lateral_scale_mps=stance_lateral_scale_mps,
    )
    state["stance_backstroke_score_time"] += stance_score * physics_dt
    body_frontier.copy_(torch.maximum(body_frontier, torch.where(torch.isfinite(root_x), root_x, body_frontier)))

    landing_x = contact_pos[..., 0] - env.scene.env_origins[:, None, 0]
    foot_frontier = state["foot_frontier_x"]
    foot_progress = free_forward_foot_progress(
        confirmed_landing, landing_x, root_x, foot_frontier, state["foot_progress_body_x"],
    ) & moving[:, None]
    state["foot_progress_pulse"] += foot_progress.sum(dim=1)
    state["foot_progress_count"] += foot_progress.long()
    state["foot_progress_body_x"].copy_(torch.where(foot_progress, root_x[:, None], state["foot_progress_body_x"]))
    foot_frontier.copy_(torch.maximum(foot_frontier, torch.where(confirmed_landing, landing_x, foot_frontier)))
    state["foot_progress_age"] = torch.where(
        moving & ~foot_progress.any(dim=1), state["foot_progress_age"] + physics_dt, 0.0,
    )
    local_contact = contact_pos[:, :, :2] - env.scene.env_origins[:, None, :2]
    offset = local_contact[:, :, None, :] - state["stone_centers"][:, None, :, :2]
    stone_landing = confirmed_landing[:, :, None] & stone_top & moving[:, None, None]
    fresh = stone_landing & ~state["visited"][:, None, :]
    quality = 0.5 + 0.5 * torch.exp(-offset.square().sum(dim=-1) / (0.04 ** 2))
    new_stones = fresh.any(dim=1)
    state["cover_quality"] = torch.where(new_stones, torch.where(fresh, quality, 0.0).amax(dim=1), state["cover_quality"])
    earned_cover = body_following_cover_quality(
        state["cover_quality"], state["body_progress_distance"], state["stone_centers"][..., 0],
        state["spawn_front_foot_x"],
    )
    cover_delta = (earned_cover - state["cover_paid_quality"]).clamp_min(0.0)
    state["cover_pulse"] += torch.where(moving[:, None], cover_delta, 0.0).sum(dim=1) / state["active_count"]
    state["cover_paid_quality"] = torch.maximum(state["cover_paid_quality"], earned_cover)
    state["visited"] |= new_stones

    all_covered = (~_active_mask(state) | state["visited"]).all(dim=1)
    _collect_exit_settle(
        env, state, robot, all_covered, right_top & effective_support,
        foot_velocity_w, foot_bottom[..., 0], crossing[:, 1], contact_pos[..., :2], foot_normal_force, row_error,
    )
    exit_posture = (state["active_count"] == COMPETITION_STONE_COUNT) & (state["stage"] == 3) & active & ~state["failure"]
    state["foot_row_cost_time"] += torch.where(exit_posture, 2.0 * row_cost,
                                                torch.where(moving, row_cost, 0.0)) * physics_dt
    follow_allowed = (~holding[:, None]).expand_as(confirmed_landing).clone()
    follow_allowed[:, LEG_NAMES.index("fr")] &= ~startup_guard.waiting
    follow_paid = state["leg_follow"].update(
        foot_bottom[..., 0] - env.scene.env_origins[:, 0:1], found, surface,
        confirmed_landing, state["body_progress_distance"], traversing & (state["stage"] == 2),
        shin_borrowing.any(dim=1), follow_allowed, physics_dt,
        air_time_s=follow_air_time_s, entry_distance_m=follow_entry_distance_m,
        stone_distance_m=follow_stone_distance_m, body_progress_m=follow_body_progress_m,
    )
    state["leg_follow_pulse"] += follow_paid.sum(dim=1)
    # Only credit a new forward transfer on the foot's own row, using the existing one-shot settlement.
    source = state["leg_follow"].source_surface
    same_row = (follow_paid & (source > 0) & (surface == source + 2)
                & (surface <= state["active_count"][:, None])
                & (surface.remainder(2) == (row_y > 0).long()))
    landing_quality = torch.where(stone_top, quality, 0.0).amax(dim=2)
    state["same_row_landing_pulse"] += (same_row * landing_quality).sum(dim=1)
    fr = LEG_NAMES.index("fr")
    state["fr_2_to_4"] += (same_row[:, fr] & (surface[:, fr] == 4)).float()
    _standstill_time(env)
    state["longest_stall_time"] = torch.maximum(state["longest_stall_time"], state["stall_age"])
    state["peak_foot_clearance_m"] = torch.maximum(
        state["peak_foot_clearance_m"],
        (foot_bottom[..., 2] - env.scene.env_origins[:, 2:3] - PLATFORM_HEIGHT).amax(dim=1),
    )
    for key in ("cover_pulse", "success_pulse", "foot_progress_pulse", "body_progress_pulse"):
        state[key].masked_fill_(state["failure"], 0.0)
    return effective_support.float().mean(dim=1)


class SteppingStonesVelocityCommand(UniformThresholdVelocityCommand):
    """Publish the episode speed or the slew-limited six-stone exit command."""

    def _apply_task_command(self) -> None:
        state = _state(self._env)
        use_exit_speed = (state["active_count"] == COMPETITION_STONE_COUNT) & state["exit_braking_started"]
        speed = torch.where(use_exit_speed, state["exit_command_mps"], state["episode_speed"])
        holding = (state["startup_hold"].holding | ((state["stage"] != 2) & ~use_exit_speed)
                   | (speed <= 0.0))
        self.is_standing_env[:] = holding
        self.is_forward_env[:] = ~holding
        self.is_heading_env[:] = False
        self.is_world_env[:] = False
        self.is_lateral_env[:] = False
        self.is_yaw_env[:] = False
        self.is_backward_env[:] = False
        self.vel_command_b[:, 0] = torch.where(holding, 0.0, speed)
        self.vel_command_b[:, 1:] = 0.0
        self.vel_command_w[:] = self.vel_command_b
        heading = self.robot.data.heading_w
        self.progress_direction_w[:, 0] = torch.cos(heading) * self.vel_command_b[:, 0]
        self.progress_direction_w[:, 1] = torch.sin(heading) * self.vel_command_b[:, 0]

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        del env_ids
        self._apply_task_command()

    def _update_command(self) -> None:
        self._apply_task_command()


@dataclass(kw_only=True)
class SteppingStonesVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration for the fixed-direction stepping-stone velocity command."""

    def build(self, env):
        return SteppingStonesVelocityCommand(self, env)


def stepping_failed(env) -> torch.Tensor:
    return _state(env)["failure"]


def stepping_bad_orientation(env, limit_angle: float = 1.0) -> torch.Tensor:
    """Apply the orientation termination outside platform transitions."""
    return envs_mdp.bad_orientation(env, limit_angle=limit_angle) & ~_state(env)["platform_transition"]


def _stepping_joint_limit_excess(robot, knee_ids) -> torch.Tensor:
    limits = robot.joint_pos_limits
    assert limits is not None
    below_lower = limits[..., 0] + JOINT_LIMIT_MARGIN_RAD - robot.joint_pos
    above_upper = robot.joint_pos - (limits[..., 1] - JOINT_LIMIT_MARGIN_RAD)
    above_upper[:, knee_ids] = 0.0
    return torch.maximum(below_lower, above_upper).clamp_min(0.0)


class SteppingResetRecorder(RecorderTerm):
    """Report the terminal conditions and joint angles before automatic reset."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._exit_trace = {
            "before_lock": torch.zeros((env.num_envs, 4), dtype=torch.long, device=env.device),
            "peak_lock_steps": torch.zeros(env.num_envs, dtype=torch.long, device=env.device),
            "after_lock": torch.zeros((env.num_envs, 9), dtype=torch.long, device=env.device),
        }
        env._stepping_exit_trace = self._exit_trace

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        for buffer in self._exit_trace.values():
            buffer[env_ids] = 0

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        env = self._env
        manager = env.termination_manager
        names = manager.active_terms
        hits = torch.stack([manager.get_term(name)[env_ids] for name in names], dim=1).tolist()
        duration = (env.episode_length_buf[env_ids] * env.step_dt).tolist()
        robot = env.scene["robot"]
        state = _state(env)
        violations = (_stepping_joint_limit_excess(robot.data, state["knee_ids"])[env_ids] > 0).tolist()
        gait = state.get("fixed_gait")
        if gait is not None:
            steps = (gait.phase[env_ids] + 1).tolist()
            left_rear_early_ms = (gait.left_rear_early_swing_time[env_ids] * 1000).tolist()
            right_rear_stable_ms = (gait.stable[env_ids, 3] * 1000).tolist()
        for index, (env_id, flags, elapsed, joints) in enumerate(zip(env_ids.tolist(), hits, duration, violations, strict=True)):
            reasons = [name for name, flag in zip(names, flags, strict=True) if flag]
            message = f"[stepping reset] env={env_id} time={elapsed:.3f}s terms={','.join(reasons)}"
            ground_legs = [leg for leg, hit in zip(LEG_NAMES, state["failure_ground_feet"][env_id].tolist(), strict=True) if hit]
            message += (
                f" physical_ground_feet={','.join(ground_legs) or 'none'}"
                f" physical_low_body={int(state['failure_low_body'][env_id])}"
                f" physical_tilt={int(state['failure_tilt'][env_id])}"
            )
            if gait is None:
                exit_support = state["effective_support"][env_id] & (state["support_surface"][env_id] == EXIT_SURFACE)
                gravity = robot.data.projected_gravity_b[env_id]
                tilt = torch.atan2(torch.linalg.vector_norm(gravity[:2]), -gravity[2])
                pitch = torch.atan2(gravity[0], -gravity[2])
                message += (
                    f" | body_stall={state['stall_age'][env_id].item():.3f}s"
                    f" foot_progress_age={state['foot_progress_age'][env_id].item():.3f}s"
                    f" progress_speed={state['body_progress_speed_mps'][env_id].item():.3f}m/s"
                    f" covered={int((state['visited'][env_id] & _active_mask(state)[env_id]).sum())}"
                    f"/{int(state['active_count'][env_id])}"
                    f" exit_support={''.join(str(int(value)) for value in exit_support.tolist())}"
                    f" tilt={math.degrees(float(tilt)):.2f}deg"
                    f" pitch={math.degrees(float(pitch)):.2f}deg"
                    f" exit_stable={float(state['exit_stable_substeps'][env_id]) * env.physics_dt:.3f}s"
                    f" exit_missing_support={state['exit_missing_support_time'][env_id].item():.3f}s"
                )
                if state["active_count"][env_id] == COMPETITION_STONE_COUNT:
                    top_landed = state["exit_visited"][env_id]
                    locked = state["exit_hold_locked"][env_id].item()
                    lock_offset = state["exit_hold_offset_m"][env_id].item()
                    best_stable = state["exit_best_stable_substeps"][env_id].item() * env.physics_dt
                    dt_ms = env.physics_dt * 1000
                    peak_lock_ms = self._exit_trace["peak_lock_steps"][env_id].item() * dt_ms
                    pre_lock_ms = ",".join(f"{steps * dt_ms:.0f}"
                                           for steps in self._exit_trace["before_lock"][env_id].tolist())
                    post_lock_ms = ",".join(f"{steps * dt_ms:.0f}"
                                            for steps in self._exit_trace["after_lock"][env_id].tolist())
                    message += (
                        f" exit_top_landed={''.join(str(int(value)) for value in top_landed.tolist())}"
                        f" exit_hold_locked={int(locked)} exit_hold_offset_m={lock_offset:.3f}"
                        f" exit_best_stable_s={best_stable:.3f}"
                        + "".join(f" exit_{key}={state[f'exit_{key}'][env_id].item():.3f}"
                                  for key in EXIT_DIAGNOSTIC_KEYS) +
                        f" exit_peak_top_support_ms={peak_lock_ms:.0f}"
                        f" exit_pre_lock_ms(total,coverage,body_xy,support)={pre_lock_ms}"
                        f" exit_post_lock_ms(total,support,tilt,linear,angular,foot_speed,height,body_xy,front_alignment)={post_lock_ms}"
                    )
            for joint_id, hit in enumerate(joints):
                if not hit:
                    continue
                angle = robot.data.joint_pos[env_id, joint_id].item()
                low, high = robot.data.joint_pos_limits[env_id, joint_id].tolist()
                margin = JOINT_LIMIT_MARGIN_RAD
                threshold = low + margin if angle < low + margin else high - margin
                message += (
                    f" | {robot.joint_names[joint_id]} angle={math.degrees(angle):.2f}deg "
                    f"penalty_at={math.degrees(threshold):.2f}deg "
                    f"range=[{math.degrees(low):.2f},{math.degrees(high):.2f}]deg"
                )
            if gait is not None:
                message += (
                    f" | gait_step={steps[index]} lr_early_ms={left_rear_early_ms[index]:.0f} "
                    f"rr_stable_ms={right_rear_stable_ms[index]:.0f}"
                )
            print(message, flush=True)


class SteppingGaitStatsRecorder(RecorderTerm):
    """Pass one gait sample per completed episode to the training logger."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._terminal_metrics: dict[str, torch.Tensor] = {}

    def record_pre_reset(self, env_ids: torch.Tensor) -> None:
        state = _state(self._env)
        gait = state.get("fixed_gait")
        if gait is None:
            return
        phase = gait.phase[env_ids]
        failed = state["failure"] | getattr(self._env, "reset_terminated", state["failure"])
        early_at_failure = (phase == 3) & failed[env_ids] & gait.pending_left_rear_penalty()[env_ids]
        self._terminal_metrics = {
            "Episode_Metrics/stepping_gait_phase": phase.float(),
            "Episode_Metrics/stepping_gait_completed_steps": gait.completed[env_ids],
            "Episode_Metrics/stepping_gait_reached_step_4": (phase >= 3).float(),
            "Episode_Metrics/stepping_gait_left_rear_early_step_4": (gait.left_rear_early_on_fourth[env_ids] | early_at_failure).float(),
            "Episode_Metrics/stepping_gait_reached_step_5": (phase >= 4).float(),
            "Episode_Metrics/stepping_gait_completed_step_5": (phase >= 5).float(),
        }

    def record_post_reset(self, env_ids: torch.Tensor) -> None:
        self._env.extras["log"].update(self._terminal_metrics)
        self._terminal_metrics.clear()


def _standstill_time(env) -> torch.Tensor:
    state = _state(env)
    fresh = state["stall_tick"] != env.common_step_counter
    x = env.scene["robot"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
    command = env.command_manager.get_command("twist")[:, 0]
    active = (
        (command > 0.0) & torch.isfinite(x) & torch.isfinite(command)
        & ~state["failure"] & ~state["success"] & (state["stage"] == 2)
        & ~state["startup_hold"].holding
    )
    advancing = active & ((x - state["stall_anchor_x"]) >= STANDSTILL_PROGRESS)
    state["stall_anchor_x"] = torch.where(fresh & advancing, x, state["stall_anchor_x"])
    age = torch.where(active & ~advancing, state["stall_age"] + env.step_dt, 0.0)
    state["stall_age"] = torch.where(fresh, age, state["stall_age"])
    state["stall_tick"].fill_(env.common_step_counter)
    return state["stall_age"]


def stepping_stalled(env, timeout_s: float) -> torch.Tensor:
    """End traversal after sustained lack of body or confirmed foot progress."""
    state = _state(env)
    traversing = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    return traversing & ((_standstill_time(env) >= timeout_s - 1.0e-5)
                         | (state["foot_progress_age"] >= timeout_s - 1.0e-5))


def stepping_succeeded(env) -> torch.Tensor:
    state = _state(env)
    physical_failure = state["failure"].clone()
    manager = getattr(env, "termination_manager", None)
    if manager is not None:
        # A valid finish at the deadline keeps its success result.
        for name in manager.active_terms:
            if name not in ("stepping_succeeded", "stepping_timeout") and not manager.get_term_cfg(name).time_out:
                physical_failure |= manager.get_term(name)
    state["failure"] |= state["success"] & physical_failure
    state["success"] &= ~physical_failure
    return state["success"]


def stepping_settle_timeout(env) -> torch.Tensor:
    state = _state(env)
    return (state["exit_settle_substeps"] >= math.ceil(EXIT_SETTLE_TIMEOUT_S / env.physics_dt)) & ~state["success"]


def stepping_timeout(env) -> torch.Tensor:
    return env.episode_length_buf >= env.max_episode_length


def _stepping_timeout_failures(env) -> torch.Tensor:
    state = _state(env)
    timed_out = getattr(env, "reset_time_outs", torch.zeros_like(state["failure"])).clone()
    manager = getattr(env, "termination_manager", None)
    if manager is not None:
        for name in ("stepping_stalled", "stepping_settle_timeout"):
            if name in manager.active_terms:
                timed_out |= manager.get_term(name)
    return timed_out & ~state["success"]


def stepping_failure_reward(
    env, ground_contact_multiplier: float = 1.0, timeout_multiplier: float = 1.0,
    exit_forward_fall_multiplier: float = 1.0,
    exit_approach_multiplier: float | None = None,
) -> torch.Tensor:
    state = _state(env)
    terminated = getattr(env, "reset_terminated", state["failure"])
    timed_out = _stepping_timeout_failures(env)
    failed = (terminated | timed_out | state["failure"]) & ~state["success"]
    severe_failure = failed & timed_out
    penalty = failed.float() + (timeout_multiplier - 1.0) * severe_failure.float()
    manager = getattr(env, "termination_manager", None)
    if ground_contact_multiplier != 1.0 and manager is not None and "stepping_failed" in manager.active_terms:
        ground_contact = manager.get_term("stepping_failed")
        penalty += (ground_contact_multiplier - 1.0) * (failed & ground_contact)
    if exit_forward_fall_multiplier > 1.0:
        gravity = env.scene["robot"].data.projected_gravity_b
        forward_pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
        forward_dominant = gravity[:, 0] > gravity[:, 1].abs().clamp_min(1.0e-3)
        front_feet_arrived = state["exit_visited"][:, :2].all(dim=1)
        at_exit = (state["stage"] == 3) | front_feet_arrived
        physical_failure = state["failure"]
        if manager is not None and "bad_orientation" in manager.active_terms:
            physical_failure = physical_failure | manager.get_term("bad_orientation")
        sideways = torch.atan2(gravity[:, 1].abs(), -gravity[:, 2]) >= EXIT_FORWARD_FALL_PITCH_RAD
        exit_fall = (
            failed & physical_failure & (state["active_count"] == COMPETITION_STONE_COUNT) & at_exit
            & ((forward_dominant & (forward_pitch >= EXIT_FORWARD_FALL_PITCH_RAD)) | sideways)
        )
        penalty = torch.where(exit_fall, penalty.clamp_min(exit_forward_fall_multiplier), penalty)
    if exit_approach_multiplier is not None:
        six = state["active_count"] == COMPETITION_STONE_COUNT
        front_arrived = state["exit_visited"][:, :2].all(dim=1)
        penalty = torch.where(failed & six & front_arrived, exit_approach_multiplier, penalty)
    return penalty / env.step_dt


def stepping_early_failure_penalty(env, grace_time_s: float) -> torch.Tensor:
    """Charge the unused startup time when a traversal fails early."""
    state = _state(env)
    failed = (state["failure"] | getattr(env, "reset_terminated", state["failure"])) & ~state["success"]
    horizon = min(grace_time_s, env.max_episode_length * env.step_dt)
    remaining = (horizon - env.episode_length_buf * env.step_dt).clamp_min(0.0)
    return torch.where(failed, remaining, 0.0) / env.step_dt


def stepping_backward_velocity_penalty(env, tolerance: float, scale: float) -> torch.Tensor:
    """Penalize body motion opposite the course's positive X direction."""
    state = _state(env)
    velocity = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    cost = ((-velocity - tolerance).clamp_min(0.0) / scale).square().clamp_max(1.0)
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"] & torch.isfinite(velocity)
    return torch.where(active, cost, 0.0)


def _positive_event_reward(env, key: str) -> torch.Tensor:
    state = _state(env)
    failed = state["failure"] | (getattr(env, "reset_terminated", state["failure"]) & ~state["success"])
    return torch.where(failed, 0.0, state[key]) / env.step_dt


def cover_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "cover_pulse")


def exit_landing_reward(env) -> torch.Tensor:
    """Reward first exit landings and defer half of six-stone rear credit until simultaneous support."""
    return _positive_event_reward(env, "exit_landing_pulse")


def exit_front_alignment_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "exit_front_alignment_pulse")


def exit_rear_alignment_reward(env) -> torch.Tensor:
    """Score the initial rear landing positions once four feet share the exit support window."""
    return _positive_event_reward(env, "exit_rear_alignment_pulse")


def exit_fl_retreat_penalty(env) -> torch.Tensor:
    return _state(env)["exit_fl_retreat_cost_time"] / env.step_dt


def exit_rr_overshoot_penalty(env) -> torch.Tensor:
    return _state(env)["exit_rr_overshoot_cost_time"] / env.step_dt


def exit_floor_landing_reward(env) -> torch.Tensor:
    """Reward each foot's first confirmed landing on the exit floor."""
    return _positive_event_reward(env, "exit_floor_landing_pulse")


def exit_support_deficit_penalty(env) -> torch.Tensor:
    """Charge left-front unloading before lock and missing foot support during settling."""
    return _state(env)["exit_support_cost_time"] / env.step_dt


def exit_level_reward(env) -> torch.Tensor:
    return _state(env)["exit_level_reward_time"] / env.step_dt


def exit_arrival_reward(env) -> torch.Tensor:
    """Reward a supported, centered stop at the six-stone command transition."""
    return _positive_event_reward(env, "exit_arrival_pulse")


def exit_center_penalty(env) -> torch.Tensor:
    """Penalize longitudinal drift from the safe exit-top stopping position."""
    return _state(env)["exit_center_cost_time"] / env.step_dt


def exit_balance_penalty(env) -> torch.Tensor:
    """Penalize excessive total body tilt during exit settling."""
    return _state(env)["exit_balance_cost_time"] / env.step_dt


def exit_stance_shape_penalty(env) -> torch.Tensor:
    """Penalize tilt, front-foot stagger and excess stance width after exit lock."""
    return _state(env)["exit_stance_shape_cost_time"] / env.step_dt


def exit_height_penalty(env) -> torch.Tensor:
    return _state(env)["exit_height_cost_time"] / env.step_dt


def exit_motion_penalty(env) -> torch.Tensor:
    return _state(env)["exit_motion_cost_time"] / env.step_dt


def exit_four_support_reward(env) -> torch.Tensor:
    return _state(env)["exit_four_support_reward_time"] / env.step_dt


def exit_three_support_reward(env) -> torch.Tensor:
    return _state(env)["exit_three_support_reward_time"] / env.step_dt


def exit_roll_penalty(env) -> torch.Tensor:
    return _state(env)["exit_roll_cost_time"] / env.step_dt


def exit_forward_pitch_rate_penalty(env) -> torch.Tensor:
    return _state(env)["exit_forward_pitch_rate_cost_time"] / env.step_dt


def stone_center_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "stone_center_pulse")


def stone_edge_penalty(env) -> torch.Tensor:
    return _state(env)["stone_edge_pulse"] / env.step_dt


def foot_forward_step_reward(env) -> torch.Tensor:
    """Score each foot independently when its own forward landing is confirmed."""
    return _positive_event_reward(env, "foot_step_pulse")


def right_rear_forward_step_reward(env) -> torch.Tensor:
    """Reward the right rear reaching a new forward support surface."""
    return _positive_event_reward(env, "right_rear_step_pulse")


def right_rear_overdue_penalty(env) -> torch.Tensor:
    """Charge time spent waiting beyond the right-rear follow grace period."""
    return (_state(env)["right_rear_overdue_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_no_forward_step_penalty(env) -> torch.Tensor:
    """Charge prolonged lack of foot progress and extra body motion on planted feet."""
    return (_state(env)["no_forward_step_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_left_front_support_penalty(env) -> torch.Tensor:
    """Charge time without left-front support until the right rear lands securely."""
    return (_state(env)["left_front_unsupported_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_left_front_liftoff_penalty(env) -> torch.Tensor:
    """Charge each confirmed left-front release during the right-rear step."""
    return _state(env)["left_front_liftoff_pulse"] / env.step_dt


def stepping_left_front_overreach_penalty(env) -> torch.Tensor:
    """Charge left-front overreach, misaligned descent and near-straight swings."""
    return (_state(env)["left_front_overreach_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_premature_support_handoff_penalty(env) -> torch.Tensor:
    """Charge a simultaneous release before the left front has stable support."""
    return _state(env)["premature_support_handoff_pulse"] / env.step_dt


def stepping_low_support_penalty(env) -> torch.Tensor:
    """Charge time with fewer than two feet bearing load."""
    return (_state(env)["low_support_time"] / env.step_dt).clamp(0.0, 1.0)


def startup_progress_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "startup_progress_pulse")


def startup_early_step_penalty(env) -> torch.Tensor:
    return _state(env)["startup_early_pulse"] / env.step_dt


def startup_right_front_support_penalty(env, early_step_cost_s: float = 0.10) -> torch.Tensor:
    """Charge each premature right-front swing and its unsupported duration."""
    state = _state(env)
    return (state["startup_right_front_support_cost_time"]
            + early_step_cost_s * state["startup_right_front_early_pulse"]) / env.step_dt


def startup_four_foot_hold_penalty(env) -> torch.Tensor:
    return _state(env)["startup_hold_cost_time"].sum(dim=1) / env.step_dt


def startup_integral(env, key: str) -> torch.Tensor:
    return _state(env)[key] / env.step_dt


def startup_event(env, key: str) -> torch.Tensor:
    return _positive_event_reward(env, key)


def startup_motion_cost(env, kind: str) -> torch.Tensor:
    state = _state(env)
    robot = env.scene["robot"].data
    if kind == "pose":
        joints = state["hip_pitch_ids"] + state["knee_ids"]
        error = (robot.joint_pos[:, joints] - robot.default_joint_pos[:, joints]) / math.radians(10)
    elif kind == "joint_speed":
        error = robot.joint_vel / 3.0
    elif kind == "body_speed":
        error = torch.cat((robot.root_link_lin_vel_w / 0.15, robot.root_link_ang_vel_w / 0.6), dim=1)
    else:
        raise ValueError(kind)
    cost = (1.0 - (1.0 + error.square()).reciprocal()).mean(dim=1)
    return cost * (state["startup_hold_time"] / env.step_dt)


def startup_body_rise_penalty(env) -> torch.Tensor:
    """Charge excessive rise or upward velocity during the startup window."""
    return (_state(env)["startup_rise_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_foot_side_penalty(env) -> torch.Tensor:
    """Penalize loaded foot contacts on raised terrain faces."""
    return (_state(env)["foot_side_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def success_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "success_pulse")


def exit_stability_reward(env) -> torch.Tensor:
    return _positive_event_reward(env, "exit_stability_pulse")


def _forward_speed_ratio(env, command_name: str) -> torch.Tensor:
    state = _state(env)
    command = env.command_manager.get_command(command_name)[:, 0]
    speed = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = (
        (state["stage"] == 2) & (command > 0.0)
        & torch.isfinite(speed) & torch.isfinite(command)
        & ~state["failure"] & ~state["success"] & ~terminated
    )
    return torch.where(active, speed / command.clamp_min(1.0e-6), 0.0)


def forward_velocity_reward(env, command_name: str = "twist") -> torch.Tensor:
    """Score commanded velocity only while free gait makes real supported progress."""
    speed_ratio = _forward_speed_ratio(env, command_name).clamp(-1.0, 2.0)
    reward = 2.0 * speed_ratio - speed_ratio.square()
    state = _state(env)
    startup = env.episode_length_buf.float() * env.step_dt <= 1.0
    body_advancing = state["body_progress_pulse"] > 0.0
    can_reward = ((state["effective_support"].sum(dim=1) >= 2)
                  & ~state["shin_support_this_step"]
                  & (startup | (state["foot_progress_age"] <= 1.0) | body_advancing))
    reward = reward.masked_fill(~can_reward & (reward > 0), 0.0)
    free_fraction = (1.0 - state["startup_hold_time"] / env.step_dt).clamp(0.0, 1.0)
    drive = 1.0 - state["exit_brake_fraction"]
    return torch.where(reward > 0.0, reward * free_fraction * drive, reward)


def stepping_body_stall_penalty(
    env, grace_s: float, ramp_s: float, minimum_speed_fraction: float = 0.50,
) -> torch.Tensor:
    """Charge prolonged stops or insufficient supported forward progress speed."""
    state = _state(env)
    age = _standstill_time(env)
    command = env.command_manager.get_command("twist")[:, 0]
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = ((state["stage"] == 2) & (command > 0.0) & torch.isfinite(command)
              & ~state["failure"] & ~state["success"] & ~terminated)
    stall_cost = ((age - grace_s) / ramp_s).clamp(0.0, 1.0)
    minimum_speed = command.clamp_min(0.0) * minimum_speed_fraction
    speed_cost = ((minimum_speed - state["body_progress_speed_mps"])
                  / minimum_speed.clamp_min(1.0e-6)).clamp(0.0, 1.0)
    episode_age = env.episode_length_buf.float() * env.step_dt - state["startup_hold"].hold_time_s
    speed_warmup = ((episode_age - grace_s) / ramp_s).clamp(0.0, 1.0)
    cost = torch.maximum(stall_cost, speed_cost * speed_warmup * (1.0 - state["exit_brake_fraction"]))
    return torch.where(active, cost, 0.0)


def stepping_body_progress_reward(env) -> torch.Tensor:
    """Reward only new cleanly-supported historical body distance."""
    state = _state(env)
    drive = 1.0 - state["exit_brake_fraction"]
    return _without_exit_settling(state, state["body_progress_pulse"]) * drive / env.step_dt


def stepping_stance_backstroke_reward(env) -> torch.Tensor:
    """Return the physically integrated stance backstroke score."""
    state = _state(env)
    drive = 1.0 - state["exit_brake_fraction"]
    score = _without_exit_settling(state, state["stance_backstroke_score_time"])
    return torch.where(score > 0.0, score * drive, score) / env.step_dt


def stepping_gap_drop_penalty(env) -> torch.Tensor:
    return _state(env)["gap_drop_cost_time"] / env.step_dt


def stepping_gap_descent_penalty(env) -> torch.Tensor:
    return _state(env)["gap_descent_cost_time"] / env.step_dt


def stepping_swing_joint_speed_penalty(env) -> torch.Tensor:
    return _state(env)["swing_speed"].joint_cost_time / env.step_dt


def stepping_swing_foot_speed_penalty(env) -> torch.Tensor:
    return _state(env)["swing_speed"].foot_cost_time / env.step_dt


def stepping_swing_envelope_penalty(env) -> torch.Tensor:
    return _state(env)["swing_height_cost_time"] / env.step_dt


def stepping_swing_backtrack_penalty(env) -> torch.Tensor:
    return _state(env)["swing_backtrack_cost_time"] / env.step_dt


def stepping_landing_speed_penalty(env) -> torch.Tensor:
    return _state(env)["landing_speed_cost_time"] / env.step_dt


def _without_exit_settling(state, value):
    settling = (state["active_count"] == COMPETITION_STONE_COUNT) & (state["stage"] == 3)
    return torch.where(settling, 0.0, value)


def stepping_exit_approach_reward(env) -> torch.Tensor:
    return _without_exit_settling(_state(env), _positive_event_reward(env, "exit_approach_pulse"))


def stepping_same_row_landing_reward(env) -> torch.Tensor:
    state = _state(env)
    return _without_exit_settling(state, state["same_row_landing_pulse"]) / env.step_dt


def stepping_low_clearance_penalty(env) -> torch.Tensor:
    """Return the physically integrated low-clearance motion cost."""
    return _state(env)["low_clearance_cost_time"] / env.step_dt


def stepping_hip_abduction_symmetry_penalty(env) -> torch.Tensor:
    """Return the physically integrated mirrored hip-pair mismatch cost."""
    return _state(env)["hip_abduction_symmetry_cost_time"] / env.step_dt


def stepping_foot_row_penalty(env) -> torch.Tensor:
    """Return the physically integrated foot-row displacement cost."""
    return _state(env)["foot_row_cost_time"] / env.step_dt


def stepping_leg_follow_reward(env) -> torch.Tensor:
    """Pay once per leg for a forward preparation or new stone landing."""
    state = _state(env)
    return _without_exit_settling(state, state["leg_follow_pulse"]) / env.step_dt


def stepping_foot_above_spawn_knee_penalty(env) -> torch.Tensor:
    """Return the physically integrated cost of feet above their spawn knee height."""
    return (_state(env)["foot_above_knee_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_landing_reach_penalty(env) -> torch.Tensor:
    """Charge geometrically unreachable landing projections over physics substeps."""
    return (_state(env)["landing_reach_cost_time"] / env.step_dt).clamp(0.0, 2.0)


def stepping_no_foot_progress_penalty(env, grace_s: float, ramp_s: float) -> torch.Tensor:
    """Charge a traversal that has no confirmed per-leg forward foothold."""
    state = _state(env)
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    cost = ((state["foot_progress_age"] - grace_s) / ramp_s).clamp(0.0, 1.0)
    return torch.where(active, cost, 0.0)


def stepping_pose_penalty(env) -> torch.Tensor:
    """Penalize the worse of body-height and body-tilt errors outside deadbands."""
    state = _state(env)
    robot = env.scene["robot"].data
    nominal_z = state["startup_spawn_z"]
    height_error = ((robot.root_link_pos_w[:, 2] - nominal_z).abs() - 0.03).clamp_min(0.0) / 0.06
    gravity = robot.projected_gravity_b
    tilt = torch.atan2(torch.linalg.vector_norm(gravity[:, :2], dim=1), -gravity[:, 2])
    tilt_limit = math.radians(10.0)
    tilt_error = (tilt - tilt_limit).clamp_min(0.0) / math.radians(15.0)
    cost = torch.maximum(height_error.square(), tilt_error.square()).clamp_max(1.0)
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    return torch.where(active & torch.isfinite(cost), cost, 0.0)


def stepping_body_pitch_error(env) -> torch.Tensor:
    """Return signed body pitch relative to the horizontal plane."""
    gravity = env.scene["robot"].data.projected_gravity_b
    return torch.atan2(gravity[:, 0], torch.linalg.vector_norm(gravity[:, 1:], dim=1))


def stepping_body_pitch_penalty(
    env, tolerance_degrees: float, scale_degrees: float, exit_nose_down_multiplier: float = 1.0,
) -> torch.Tensor:
    """Penalize nose-up and nose-down pitch outside the horizontal deadband."""
    if tolerance_degrees < 0.0 or scale_degrees <= 0.0:
        raise ValueError("Pitch tolerance must be nonnegative and scale must be positive.")
    pitch = stepping_body_pitch_error(env)
    tolerance = math.radians(tolerance_degrees)
    excess = (pitch.abs() - tolerance).clamp_min(0.0)
    cost = (excess / math.radians(scale_degrees)).square().clamp_max(1.0)
    state = _state(env)
    # Positive pitch lowers the forward body axis toward the ground.
    exit_nose_down = (state["active_count"] == COMPETITION_STONE_COUNT) & (state["stage"] == 3) & (pitch > 0.0)
    cost = torch.where(exit_nose_down, cost * exit_nose_down_multiplier, cost)
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = ~state["failure"] & ~state["success"] & ~terminated
    return torch.where(active & torch.isfinite(pitch), cost, 0.0)


def stepping_route_errors(env):
    """Return signed yaw and cross-track errors relative to the stone-row centerline."""
    robot = env.scene["robot"].data
    centers = _state(env)["stone_centers"]
    center_y = (centers[:, 0, 1] + centers[:, 1, 1]) * 0.5
    lateral_error = robot.root_link_pos_w[:, 1] - env.scene.env_origins[:, 1] - center_y
    yaw_error = torch.atan2(torch.sin(robot.heading_w), torch.cos(robot.heading_w))
    return yaw_error, lateral_error


def stepping_route_centerline_penalty(
    env, yaw_tolerance_degrees: float, yaw_scale_degrees: float,
    lateral_tolerance_m: float, lateral_scale_m: float,
) -> torch.Tensor:
    """Penalize the larger of heading and centerline deviations while traversing."""
    if yaw_scale_degrees <= 0.0 or lateral_scale_m <= 0.0:
        raise ValueError("Route-alignment scales must be positive.")
    yaw, lateral = stepping_route_errors(env)
    yaw_cost = ((yaw.abs() - math.radians(yaw_tolerance_degrees)).clamp_min(0.0)
                / math.radians(yaw_scale_degrees)).square().clamp_max(1.0)
    lateral_cost = ((lateral.abs() - lateral_tolerance_m).clamp_min(0.0)
                    / lateral_scale_m).square().clamp_max(1.0)
    state = _state(env)
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"] & ~terminated
    cost = torch.maximum(yaw_cost, lateral_cost)
    return torch.where(active & torch.isfinite(cost), cost, 0.0)


def hip_pitch_limit_cost(
    joint_pos: torch.Tensor, maximum_degrees: float, margin_degrees: float, scale_degrees: float,
) -> torch.Tensor:
    """Charge the worst thigh pitch approaching either side of the physical limit."""
    if scale_degrees <= 0.0:
        raise ValueError("scale_degrees must be positive.")
    if not 0.0 <= margin_degrees < maximum_degrees:
        raise ValueError("The margin must be nonnegative and smaller than the pitch limit.")
    limit = math.radians(maximum_degrees - margin_degrees)
    scale = math.radians(scale_degrees)
    return ((joint_pos.abs() - limit).clamp_min(0.0) / scale).square().amax(dim=1).clamp_max(4.0)


def stepping_hip_pitch_limit_penalty(
    env, maximum_degrees: float, margin_degrees: float, scale_degrees: float,
) -> torch.Tensor:
    """Penalize forward or rearward thigh pitch close to the physical end stops."""
    state = _state(env)
    angles = env.scene["robot"].data.joint_pos[:, state["hip_pitch_ids"]]
    cost = hip_pitch_limit_cost(angles, maximum_degrees, margin_degrees, scale_degrees)
    active = ~state["failure"] & ~state["success"]
    return torch.where(active & torch.isfinite(cost), cost, 0.0)


def stepping_body_sink_penalty(env, tolerance: float, scale: float) -> torch.Tensor:
    """Penalize the greater drop of the base or front hips during traversal."""
    state = _state(env)
    robot = env.scene["robot"].data
    root_drop = state["startup_spawn_z"] - robot.root_link_pos_w[:, 2]
    front_drop = root_drop + STARTUP_FRONT_Z - _front_hip_offset_w(robot)[:, 2]
    drop = torch.maximum(root_drop, front_drop)
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"] & ~terminated
    cost = ((drop - tolerance) / scale).clamp(0.0, 1.0).square()
    return torch.where(active & torch.isfinite(drop), cost, 0.0)


def stepping_lateral_velocity_penalty(env, tolerance: float, scale: float) -> torch.Tensor:
    """Penalize body-frame lateral speed outside the allowed deadband."""
    lateral_speed = env.scene["robot"].data.root_link_lin_vel_b[:, 1]
    return deadband_cost(lateral_speed, tolerance, scale)


def stepping_foot_row_alignment_penalty(env, tolerance: float, scale: float) -> torch.Tensor:
    """Penalize the largest cross-track foot deviation from its own stone row."""
    state = _state(env)
    foot_y = _foot_bottom(env, state)[..., 1] - env.scene.env_origins[:, 1:2]
    row_y = state["stone_centers"][:, :2, 1].repeat(1, 2)
    error = foot_y - row_y
    cost = torch.where(torch.isfinite(error), deadband_cost(error, tolerance, scale), 0.0).amax(dim=1)
    terminated = getattr(env, "reset_terminated", state["failure"] | state["success"])
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"] & ~terminated
    return torch.where(active, cost, 0.0)


def stepping_hip_abduction_symmetry_reward(
    env, angle_scale: float, command_name: str = "twist"
) -> torch.Tensor:
    """Reward mirrored hip abduction while the body advances."""
    state = _state(env)
    angles = env.scene["robot"].data.joint_pos[:, state["hip_abduction_ids"]]
    errors = torch.stack((angles[:, 0] + angles[:, 1], angles[:, 2] + angles[:, 3]), dim=1)
    symmetry = torch.exp(-(errors / angle_scale).square().mean(dim=1))
    forward_fraction = _forward_speed_ratio(env, command_name).clamp(0.0, 1.0)
    return torch.where(torch.isfinite(symmetry), symmetry * forward_fraction, 0.0)


def stepping_leg_clearance_penalty(env, clearance: float) -> torch.Tensor:
    """Penalize each foot approaching another foot or another leg's shin."""
    state = _state(env)
    robot = env.scene["robot"].data
    feet = _foot_bottom(env, state) + robot.site_pos_w.new_tensor((0.0, 0.0, FOOT_RADIUS))
    knees = robot.body_link_pos_w[:, state["knee_body_ids"]]

    def point_segment(point, start, end):
        segment = end - start
        fraction = ((point - start) * segment).sum(dim=-1) / segment.square().sum(dim=-1).clamp_min(1.e-8)
        closest = start + fraction.clamp(0.0, 1.0)[..., None] * segment
        return torch.linalg.vector_norm(point - closest, dim=-1)

    foot_distance = torch.linalg.vector_norm(feet[:, :, None, :] - feet[:, None, :, :], dim=-1)
    shin_distance = point_segment(feet[:, :, None, :], knees[:, None, :, :], feet[:, None, :, :])
    distance = torch.minimum(foot_distance, shin_distance)
    distance = distance.masked_fill(torch.eye(4, dtype=torch.bool, device=env.device)[None], torch.inf)
    cost = ((clearance - distance).clamp_min(0.0) / clearance).square().amax(dim=(1, 2))
    return torch.where(torch.isfinite(cost), cost, 0.0)


def stepping_knee_min_angle_penalty(env, minimum_degrees: float, scale_degrees: float) -> torch.Tensor:
    """Penalize insufficient knee flexion in the model's normal direction."""
    angles = env.scene["robot"].data.joint_pos[:, _state(env)["knee_ids"]]
    flexion = -angles
    scale = math.radians(scale_degrees)
    deficit = ((math.radians(minimum_degrees) - flexion) / scale).clamp(0.0, 1.0)
    cost = deficit.square().mean(dim=1)
    return torch.where(torch.isfinite(cost), cost, 0.0)


def knee_min_flexion_cost(joint_pos: torch.Tensor) -> torch.Tensor:
    """Penalize flexion below the minimum, with an additional cost for reversal."""
    flexion = -joint_pos
    deficit = ((KNEE_MIN_FLEXION_RAD - flexion) / KNEE_MIN_FLEXION_RAD).clamp(0.0, 1.0)
    reversed_fraction = ((-flexion).clamp_min(0.0) / KNEE_REVERSE_FULL_RAD).clamp_max(1.0)
    per_knee = torch.where(
        torch.isfinite(flexion), 0.25 * deficit.square() + 0.75 * reversed_fraction.square(), 0.0,
    )
    return per_knee.amax(dim=1)


def stepping_knee_reverse_penalty(env) -> torch.Tensor:
    """Charge insufficient flexion of the worst knee over the physical substeps."""
    return (_state(env)["knee_reverse_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_joint_limit_penalty(env) -> torch.Tensor:
    """Charge the worst joint-limit excess per physics substep."""
    return (_state(env)["joint_limit_cost_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_hip_abduction_target_penalty(env, target: float, tolerance: float, scale: float) -> torch.Tensor:
    """Apply a soft mirrored hip-abduction target with a deadband."""
    angles = env.scene["robot"].data.joint_pos[:, _state(env)["hip_abduction_ids"]]
    desired = angles.new_tensor((target, -target, target, -target))
    cost = deadband_cost(angles - desired, tolerance, scale).mean(dim=1)
    return torch.where(torch.isfinite(cost), cost, 0.0)


def route_alignment_reward(
    env, heading_scale_degrees: float, lateral_speed_scale: float, command_name: str = "twist"
) -> torch.Tensor:
    """Reward facing and moving along the positive world X axis."""
    robot = env.scene["robot"].data
    lateral_speed = robot.root_link_lin_vel_w[:, 1]
    heading = robot.heading_w
    heading_error = torch.atan2(torch.sin(heading), torch.cos(heading))
    forward_fraction = _forward_speed_ratio(env, command_name).clamp(0.0, 1.0)
    heading_cost = (heading_error / math.radians(heading_scale_degrees)).square()
    lateral_cost = (lateral_speed / lateral_speed_scale).square()
    aligned = forward_fraction * torch.exp(-heading_cost - lateral_cost)
    return torch.where(torch.isfinite(heading_error) & torch.isfinite(lateral_speed), aligned, 0.0)


def stepping_body_level_reward(env, std_degrees: float, command_name: str = "twist") -> torch.Tensor:
    """Reward a level body in proportion to forward speed."""
    gravity = env.scene["robot"].data.projected_gravity_b
    horizontal = torch.linalg.vector_norm(gravity[:, :2], dim=1)
    tilt = torch.atan2(horizontal, -gravity[:, 2])
    forward_fraction = _forward_speed_ratio(env, command_name).clamp(0.0, 1.0)
    level = torch.exp(-(tilt / math.radians(std_degrees)).square())
    return torch.where(torch.isfinite(tilt), forward_fraction * level, 0.0)


def stepping_body_tilt_penalty(env, tolerance_degrees: float, scale_degrees: float) -> torch.Tensor:
    """Penalize body tilt beyond the allowed tolerance."""
    gravity = env.scene["robot"].data.projected_gravity_b
    tilt = torch.atan2(torch.linalg.vector_norm(gravity[:, :2], dim=1), -gravity[:, 2])
    cost = ((tilt - math.radians(tolerance_degrees)).clamp_min(0.0) / math.radians(scale_degrees)).square().clamp_max(1.0)
    return torch.where(torch.isfinite(tilt), cost, 0.0)


def stepping_body_height_reward(
    env, target: float, tolerance: float, scale: float, command_name: str = "twist"
) -> torch.Tensor:
    """Reward maintaining body height relative to level support tops while advancing."""
    height = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2] - PLATFORM_HEIGHT
    error = (height - target).abs().sub(tolerance).clamp_min(0.0)
    score = torch.exp(-(error / scale).square())
    forward_fraction = _forward_speed_ratio(env, command_name).clamp(0.0, 1.0)
    return torch.where(torch.isfinite(height), score * forward_fraction, 0.0)


def stepping_swing_height_penalty(env, target_height: float, scale: float) -> torch.Tensor:
    """Penalize swing feet rising above the target relative to the support top."""
    state = _state(env)
    height = _foot_bottom(env, state)[..., 2] - env.scene.env_origins[:, 2:3] - PLATFORM_HEIGHT
    sensor = env.scene["stepping_foot_contact"].data
    airborne = ~(sensor.found[:, state["contact_ids"]] > 0)
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    excess = ((height - target_height).clamp_min(0.0) / scale).square().clamp_max(1.0)
    return torch.where(active[:, None] & airborne & torch.isfinite(height), excess, 0.0).sum(dim=1)


def stepping_shin_stone_penalty(env, contact_event_cost_s: float = 0.0) -> torch.Tensor:
    """Charge collision duration and each confirmed shin contact episode."""
    state = _state(env)
    return (state["shin_stone_cost_time"]
            + contact_event_cost_s * state["shin_contact_pulse"]) / env.step_dt


def stepping_shin_support_penalty(env) -> torch.Tensor:
    return _state(env)["shin_support_pulse"] / env.step_dt


def stepping_flight_penalty(env) -> torch.Tensor:
    """Return the fraction of physical substeps without foot contact."""
    return (_state(env)["flight_step_time"] / env.step_dt).clamp(0.0, 1.0)


def stepping_foot_slip_penalty(env, speed_tolerance: float, speed_scale: float) -> torch.Tensor:
    """Penalize horizontal movement of feet supporting on a legal top surface."""
    state = _state(env)
    robot = env.scene["robot"].data
    speed = torch.linalg.vector_norm(robot.site_lin_vel_w[:, state["foot_site_ids"], :2], dim=2)
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    supported = active[:, None] & state["legal_support"] & torch.isfinite(speed)
    cost = ((speed - speed_tolerance).clamp_min(0.0) / speed_scale).square().clamp_max(1.0)
    return torch.where(supported, cost, 0.0).sum(dim=1)


def stone_relative_positions(env) -> torch.Tensor:
    state = _state(env)
    centers = state["stone_centers"]
    points = centers + env.scene.env_origins[:, None, :]
    root = env.scene["robot"].data.root_link_pos_w
    delta = points - root[:, None, :]
    heading = env.scene["robot"].data.heading_w[:, None]
    local_x = torch.cos(heading) * delta[:, :, 0] + torch.sin(heading) * delta[:, :, 1]
    local_y = -torch.sin(heading) * delta[:, :, 0] + torch.cos(heading) * delta[:, :, 1]
    return torch.stack((local_x, local_y, delta[:, :, 2]), dim=-1).reshape(env.num_envs, -1)


def active_stone_mask(env) -> torch.Tensor:
    return _active_mask(_state(env)).float()


def visited_stone_mask(env) -> torch.Tensor:
    return _state(env)["visited"].float()


def platform_relative_positions(env) -> torch.Tensor:
    state = _state(env)
    count = state["active_count"].float()
    left = torch.tensor((PLATFORM_SIZE / 2, 0.0, PLATFORM_HEIGHT), device=env.device).repeat(env.num_envs, 1)
    right = torch.stack((state["right_platform_start"] + PLATFORM_SIZE / 2, torch.zeros_like(count), torch.full_like(count, PLATFORM_HEIGHT)), dim=1)
    points = torch.stack((left, right), dim=1) + env.scene.env_origins[:, None, :]
    root = env.scene["robot"].data.root_link_pos_w
    delta = points - root[:, None, :]
    heading = env.scene["robot"].data.heading_w[:, None]
    local_x = torch.cos(heading) * delta[:, :, 0] + torch.sin(heading) * delta[:, :, 1]
    local_y = -torch.sin(heading) * delta[:, :, 0] + torch.cos(heading) * delta[:, :, 1]
    return torch.stack((local_x, local_y, delta[:, :, 2]), dim=-1).reshape(env.num_envs, -1)


def stage_observation(env) -> torch.Tensor:
    return torch.nn.functional.one_hot(_state(env)["stage"], num_classes=4).float()


def fixed_gait_observation(env) -> torch.Tensor:
    state = _state(env)
    robot = env.scene["robot"].data
    root = robot.root_link_pos_w - env.scene.env_origins
    gait = state["fixed_gait"]
    active = (state["stage"] == 2) & ~state["failure"] & ~state["success"]
    gait.initialize(_foot_bottom(env, state) - env.scene.env_origins[:, None, :], state["active_count"],
                    state["stone_centers"], state["right_platform_start"], active)
    return gait.observation(state["active_count"], root, robot.heading_w)


def fixed_gait_reward(env, key: str, event: bool = False) -> torch.Tensor:
    state = _state(env)
    gait = state["fixed_gait"]
    value = gait.pulses[key] if event else gait.costs[key]
    failed = state["failure"] | getattr(env, "reset_terminated", state["failure"])
    if key in ("progress", "complete"):
        value = torch.where(failed, 0.0, value)
    elif key == "left_rear_before_backswing":
        value = value + (failed & gait.pending_left_rear_penalty())
    return value / env.step_dt


def strict_ground_observation(env) -> torch.Tensor:
    return torch.ones((env.num_envs, 1), device=env.device)


def foot_contact_observation(env) -> torch.Tensor:
    """Expose the same independently confirmed support signal in every runtime."""
    return _state(env)["effective_support"].float()


def settle_progress_observation(env) -> torch.Tensor:
    state = _state(env)
    arrival = state["exit_visited"].float().mean(dim=1)
    hold = state["exit_stable_substeps"].float() / math.ceil(EXIT_SETTLE_TIME_S / env.physics_dt)
    return torch.where(state["stage"] == 3, hold, arrival).unsqueeze(1)


def route_direction_observation(env) -> torch.Tensor:
    heading = env.scene["robot"].data.heading_w
    return torch.stack((torch.cos(heading), -torch.sin(heading)), dim=1)


def navigation_valid_observation(env) -> torch.Tensor:
    return torch.ones(env.num_envs, 1, device=env.device)


def remaining_time_observation(env) -> torch.Tensor:
    return (1.0 - env.episode_length_buf.float() / env.max_episode_length).clamp(0.0, 1.0).unsqueeze(1)


def stepping_metric(env, key: str) -> torch.Tensor:
    state = _state(env)
    if key.startswith(("swing_peak_", "swing_duration_", "swing_count_", "motor_above_noload_")):
        return state["swing_speed"].metric(key)
    if key == "success":
        return state["success"].float()
    if key == "failure":
        terminated = getattr(env, "reset_terminated", state["failure"])
        return ((state["failure"] | terminated | _stepping_timeout_failures(env)) & ~state["success"]).float()
    if key == "timeout_failure":
        return _stepping_timeout_failures(env).float()
    if key == "shin_contact_events":
        return state["shin_contact_events"]
    if key == "covered_fraction":
        return (state["visited"] & _active_mask(state)).sum(dim=1).float() / state["active_count"].float()
    if key == "body_forward_distance_m":
        return state["body_progress_distance"]
    if key == "peak_foot_above_spawn_knee_m":
        return state["peak_foot_above_spawn_knee_m"]
    if key == "pending_cover_fraction":
        return (state["cover_quality"] - state["cover_paid_quality"]).clamp_min(0.0).sum(dim=1) / state["active_count"]
    if key == "peak_landing_reach_excess_m":
        return state[key]
    if key == "exit_landed_feet":
        return state["exit_rewarded"].sum(dim=1).float()
    if key in ("exit_rr_alignment_event", "exit_rr_alignment_error_m",
               "exit_fl_max_retreat_m", "exit_rr_max_overshoot_m"):
        return state[key]
    if key == "longest_stall_time_s":
        return state["longest_stall_time"]
    if key == "shin_borrow_time_s":
        return state["shin_borrow_time"]
    if key in ("knee_nonpositive_time_s", "peak_knee_reverse_deg"):
        return state[key]
    if key == "startup_left_front_landed":
        return state["first_stone_front_support"].released.float()
    if key == "startup_wait_expired":
        return state["first_stone_front_support"].expired.float()
    if key in ("fr_2_to_4", "rl_5_to_exit_started", "rl_5_to_exit_landed", "rl_5_to_exit_drop_s"):
        return state[key]
    if key == "peak_swing_backtrack_m":
        return state[key]
    if key.startswith("dismount_best_"):
        return state["dismount_best"][:, LEG_NAMES.index(key.removeprefix("dismount_best_"))]
    if key == "end_pitch_deg":
        pitch = torch.rad2deg(stepping_body_pitch_error(env))
        return torch.where(torch.isfinite(pitch), pitch, 0.0)
    if key == "exit_top_all_confirmed":
        return state["exit_visited"].all(dim=1).float()
    if key == "startup_hold_unloaded_s":
        return state["startup_hold"].violation_time_s.sum(dim=1)
    if key == "startup_hold_early_steps":
        return state["startup_hold"].early_steps.sum(dim=1).float()
    if key == "startup_hold_support_s":
        return state["startup_hold"].support_time_s
    if key == "startup_hold_completed":
        return state["startup_hold"].completed.float()
    if key == "startup_right_front_unloaded_s":
        return state["first_stone_front_support"].violation_time_s
    if key == "startup_right_front_early_steps":
        return state["first_stone_front_support"].early_steps.float()
    if key == "startup_right_front_violation_active":
        return state["first_stone_front_support"].violation_active.float()
    if key.startswith("peak_foot_unloaded_"):
        leg = key.removeprefix("peak_foot_unloaded_").removesuffix("_s")
        return state["peak_foot_unloaded_time"][:, LEG_NAMES.index(leg)]
    if key.startswith("gap_drop_"):
        leg = key.removeprefix("gap_drop_").removesuffix("_s")
        return state["gap_drop_time"][:, LEG_NAMES.index(leg)]
    if key.startswith("low_clearance_motion_"):
        leg = key.removeprefix("low_clearance_motion_").removesuffix("_s")
        return state["low_clearance_motion_time"][:, LEG_NAMES.index(leg)]
    if key.startswith("foot_progress_"):
        leg = key.removeprefix("foot_progress_")
        try:
            index = LEG_NAMES.index(leg)
        except ValueError as exc:
            raise ValueError(f"Unknown stepping-stone leg '{leg}'.") from exc
        return state["foot_progress_count"][:, index].float()
    if key.startswith("follow_steps_"):
        return state["leg_follow"].step_count[:, LEG_NAMES.index(key.removeprefix("follow_steps_"))].float()
    if key.startswith("entry_preps_"):
        return state["leg_follow"].entry_count[:, LEG_NAMES.index(key.removeprefix("entry_preps_"))].float()
    if key == "stone_count":
        return state["active_count"].float()
    if key == "stone_gap_m":
        centers = state["stone_centers"]
        return centers[:, 1, 0] - centers[:, 0, 0] - 2.0 * state["stone_half_size"]
    if key == "exit_reached":
        return (state["stage"] == 3).float()
        return state[key].float()
    if key == "exit_current_supported_feet":
        return (state["effective_support"] & (state["support_surface"] == EXIT_SURFACE)).sum(dim=1).float()
    if key == "exit_standing_height_error_m":
        robot = env.scene["robot"].data
        return (robot.root_link_pos_w[:, 2] - state["startup_spawn_z"]).abs()
    if key == "exit_missing_support_time_s":
        return state["exit_missing_support_time"]
    if key == "exit_left_front_prelock_unloaded_s":
        return state[key]
    if key in ("exit_hold_locked", "exit_hold_offset_m", "exit_lock_speed_mps", "exit_lock_support", "exit_lock_x_m"):
        return state[key].float()
    if key == "exit_floor_supported_feet":
        return (state["effective_support"] & (state["support_surface"] == EXIT_FLOOR_SURFACE)).sum(dim=1).float()
    if key.startswith("exit_floor_landed_"):
        return state["exit_floor_visited"][:, LEG_NAMES.index(key.removeprefix("exit_floor_landed_"))].float()
    if key.startswith("exit_") and key[5:] in EXIT_DIAGNOSTIC_KEYS:
        return state[key].float()
    if key == "exit_best_stable_time_s":
        return state["exit_best_stable_substeps"].float() * env.physics_dt
    if key == "forward_speed_mps":
        speed = env.scene["robot"].data.root_link_lin_vel_w[:, 0]
        return torch.where(torch.isfinite(speed), speed, 0.0)
    if key == "body_progress_speed_mps":
        return state[key]
    if key == "stance_backstroke_score":
        return stepping_stance_backstroke_reward(env)
    if key in ("peak_hip_abduction_pair_error_deg", "peak_foot_row_error_m"):
        return state[key]
    if key in ("hip_abduction_front_pair_error_deg", "hip_abduction_rear_pair_error_deg"):
        pair = 0 if key == "hip_abduction_front_pair_error_deg" else 1
        return state["hip_abduction_pair_error_deg"][:, pair]
    if key.startswith("foot_row_error_"):
        leg = LEG_NAMES.index(key.removeprefix("foot_row_error_").removesuffix("_m"))
        return state["foot_row_error_m"][:, leg]
    if key in ("body_roll_error_deg", "end_abs_roll_deg"):
        gravity = env.scene["robot"].data.projected_gravity_b
        error = torch.rad2deg(torch.atan2(-gravity[:, 1], -gravity[:, 2])).abs()
        return torch.where(torch.isfinite(error), error, 0.0)
    if key == "body_pitch_error_deg":
        error = torch.rad2deg(stepping_body_pitch_error(env)).abs()
        return torch.where(torch.isfinite(error), error, 0.0)
    if key in ("route_yaw_error_deg", "route_lateral_error_m"):
        yaw, lateral = stepping_route_errors(env)
        error = torch.rad2deg(yaw).abs() if key == "route_yaw_error_deg" else lateral.abs()
        return torch.where(torch.isfinite(error), error, 0.0)
    if key == "peak_foot_clearance_m":
        return state["peak_foot_clearance_m"]
    raise ValueError(f"Unknown stepping-stone metric '{key}'.")


class SteppingStoneCurriculum:
    """Promote terrain levels based on complete passes."""

    def __init__(self, cfg: CurriculumTermCfg, env):
        params = cfg.params
        self.window_size = int(params.get("window_size", 100))
        self.success_threshold = float(params.get("success_threshold", 0.80))
        self.demote_threshold = float(params.get("demote_threshold", 0.40))
        self.promote_at_current_cap = bool(params.get("promote_at_current_cap", False))
        self.highest_unlocked = bool(params.get("highest_unlocked", False))
        if self.window_size <= 0 or not 0.0 <= self.demote_threshold < self.success_threshold <= 1.0:
            raise ValueError("Invalid stepping-stone curriculum thresholds.")
        self.level_cap = int(params.get("initial_level_cap", 0))
        self.window: deque[bool] = deque(maxlen=self.window_size)
        generator = env.cfg.scene.terrain.terrain_generator
        self.maximum = generator.num_rows - 1
        self.stone_counts = ()
        if len(generator.sub_terrains) == 1:
            terrain_cfg = next(iter(generator.sub_terrains.values()))
            if isinstance(terrain_cfg, SteppingStonesTerrainCfg) and terrain_cfg.competition:
                self.stone_counts = tuple(
                    terrain_cfg.count_and_gap(difficulty)[0]
                    for difficulty in np.linspace(*generator.difficulty_range, generator.num_rows)
                )
        self.outcomes = {count: [0, 0] for count in self.stone_counts}
        env._stepping_stone_curriculum = self

    def state_dict(self):
        state = {"level_cap": self.level_cap, "window": list(self.window), "window_size": self.window_size}
        if self.stone_counts:
            state["stone_counts"] = self.stone_counts
        return state

    def load_state_dict(self, value):
        cap, window = value["level_cap"], value["window"]
        # Earlier competition checkpoints saved only the row index.
        saved_counts = tuple(value.get("stone_counts", (3, 4, 5, 6))) if self.stone_counts else ()
        maximum = len(saved_counts) - 1 if saved_counts else self.maximum
        if (not isinstance(cap, int) or not 0 <= cap <= maximum or not isinstance(window, list)
                or not all(isinstance(item, bool) for item in window)):
            raise ValueError("Invalid saved stepping-stone curriculum")
        if saved_counts and saved_counts != self.stone_counts:
            old_count = saved_counts[cap]
            cap = max((level for level, count in enumerate(self.stone_counts) if count <= old_count), default=0)
            window = []
        self.level_cap = cap
        self.window.clear()
        self.window.extend(window)

    def __call__(self, env, env_ids, **kwargs):
        del kwargs
        ids = _ids(env, env_ids)
        state = _state(env)
        terrain = env.scene.terrain
        if terrain is None:
            raise RuntimeError("Stepping-stone curriculum requires generated terrain.")
        completed = env.episode_length_buf[ids] > 0
        success = state["success"][ids] & completed
        current = terrain.terrain_levels[ids]
        finished = torch.stack((current[completed], success[completed].long()), dim=1)
        for level, passed in finished.detach().cpu().tolist():
            if self.stone_counts:
                totals = self.outcomes[self.stone_counts[level]]
                totals[0] += 1
                totals[1] += passed
            if level == self.level_cap or not (self.promote_at_current_cap or self.highest_unlocked):
                self.window.append(bool(passed))
        rate = sum(self.window) / len(self.window) if self.window else 0.0
        maximum = terrain.cfg.terrain_generator.num_rows - 1
        if len(self.window) == self.window_size and rate >= self.success_threshold and self.level_cap < maximum:
            self.level_cap += 1
            self.window.clear()
        if self.highest_unlocked:
            next_level = torch.full_like(current, self.level_cap)
        else:
            failed = completed & ~success
            move_down = failed & (rate < self.demote_threshold)
            next_level = (current + success.long() - move_down.long()).clamp(min=0, max=self.level_cap)
        terrain.terrain_levels[ids] = next_level
        terrain.env_origins[ids] = terrain.get_terrain_origins(next_level, terrain.terrain_types[ids])
        metrics = {}
        for count, (episodes, wins) in self.outcomes.items():
            metrics[f"episodes_{count}"] = float(episodes)
            metrics[f"wins_{count}"] = float(wins)
        return {
            **metrics,
            "level_mean": terrain.terrain_levels.float().mean(),
            "level_cap": torch.tensor(float(self.level_cap), device=env.device),
            "success_rate": torch.tensor(rate, device=env.device),
            "window_episodes": torch.tensor(float(len(self.window)), device=env.device),
        }
