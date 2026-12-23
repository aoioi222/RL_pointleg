"""Configuration for the forward-only stepping-stone precision task."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import math
import os

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.recorder_manager import RecorderTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.terrains import TerrainEntityCfg, TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from ..mdp.stepping_stones import (
    BODY_PROGRESS_SPEED_TAU_S,
    STANCE_SLIP_TOLERANCE_MPS,
    STANCE_LATERAL_SCALE_MPS,
    LANDING_REACH_MARGIN_M,
    LANDING_REACH_SCALE_M,
    LOW_CLEARANCE_M,
    LOW_CLEARANCE_SPEED_TOL_MPS,
    LOW_CLEARANCE_FULL_SPEED_MPS,
    HIP_ABDUCTION_SYMMETRY_TOLERANCE_DEG,
    HIP_ABDUCTION_SYMMETRY_SCALE_DEG,
    FOOT_ROW_TOLERANCE_M,
    FOOT_ROW_SCALE_M,
    STEPPING_FORWARD_SPEED_RANGE,
    SteppingResetRecorder,
    SteppingStoneCurriculum,
    SteppingStonesVelocityCommandCfg,
    active_stone_mask,
    collect_stepping_stones_substep,
    cover_reward,
    exit_landing_reward,
    exit_front_alignment_reward,
    exit_rear_alignment_reward,
    exit_fl_retreat_penalty,
    exit_rr_overshoot_penalty,
    exit_support_deficit_penalty,
    exit_level_reward,
    exit_center_penalty,
    exit_arrival_reward,
    exit_balance_penalty,
    exit_stance_shape_penalty,
    exit_height_penalty,
    exit_motion_penalty,
    exit_four_support_reward,
    exit_three_support_reward,
    exit_roll_penalty,
    exit_forward_pitch_rate_penalty,
    EXIT_DIAGNOSTIC_KEYS,
    exit_stability_reward,
    stepping_foot_side_penalty,
    foot_contact_observation,
    forward_velocity_reward,
    stepping_body_stall_penalty,
    stepping_body_progress_reward,
    stepping_stance_backstroke_reward,
    stepping_low_clearance_penalty,
    stepping_gap_drop_penalty,
    stepping_gap_descent_penalty,
    stepping_swing_envelope_penalty,
    stepping_swing_joint_speed_penalty,
    stepping_swing_foot_speed_penalty,
    stepping_swing_backtrack_penalty,
    stepping_landing_speed_penalty,
    stepping_exit_approach_reward,
    stepping_same_row_landing_reward,
    stepping_hip_abduction_symmetry_penalty,
    stepping_foot_row_penalty,
    stepping_leg_follow_reward,
    stepping_foot_above_spawn_knee_penalty,
    stepping_landing_reach_penalty,
    stepping_no_foot_progress_penalty,
    stepping_pose_penalty,
    stepping_body_pitch_penalty,
    stepping_route_centerline_penalty,
    stepping_hip_pitch_limit_penalty,
    stepping_knee_reverse_penalty,
    navigation_valid_observation,
    platform_relative_positions,
    remaining_time_observation,
    reset_stepping_stones,
    route_direction_observation,
    settle_progress_observation,
    stage_observation,
    startup_right_front_support_penalty,
    startup_four_foot_hold_penalty,
    startup_integral,
    startup_motion_cost,
    startup_event,
    stepping_failed,
    stepping_failure_reward,
    stepping_shin_stone_penalty,
    stepping_metric,
    stepping_stalled,
    stepping_succeeded,
    stepping_settle_timeout,
    stepping_timeout,
    stone_relative_positions,
    strict_ground_observation,
    success_reward,
    visited_stone_mask,
)
from ..mdp.swing_speed import JOINT_TYPES
from ..robot_cfg import LEG_NAMES, FOOT_BODY_NAMES, STEPPING_HIP_PITCH_LIMIT_RAD, get_stepping_stones_spec
from ..mdp.leg_follow import (
    FOLLOW_AIR_TIME_S, FOLLOW_BODY_PROGRESS_M, FOLLOW_ENTRY_DISTANCE_M, FOLLOW_STONE_DISTANCE_M,
)
from ..mdp.startup_hold import (
    STARTUP_CONTACT_GRACE_S, STARTUP_HOLD_MAX_UP_M, STARTUP_HOLD_MAX_XY_M, STARTUP_HOLD_S,
)
from ..terrains.stepping_stones import COMPETITION_STONE_COUNTS, SteppingStonesTerrainCfg
from .env_cfgs import flat_env_cfg


def configure_competition_six(cfg, *, gap_curriculum: bool = False) -> None:
    """Select the final six-stone scene or the two-, four-, and six-stone curriculum."""
    difficulty = 1.0
    terrain = cfg.scene.terrain
    generator = terrain.terrain_generator
    competition = replace(
        generator.sub_terrains["competition_stones"], proportion=1.0, six_stone_gap_curriculum=gap_curriculum,
    )
    terrain.terrain_generator = replace(
        generator,
        num_rows=len(COMPETITION_STONE_COUNTS) if gap_curriculum else 1,
        num_cols=1,
        layout_shape=None,
        difficulty_range=(0.0, 1.0) if gap_curriculum else (difficulty, difficulty),
        sub_terrains={"competition_stones": competition},
    )
    terrain.max_init_terrain_level = 0
    if gap_curriculum:
        cfg.curriculum["stepping_stone_levels"].params.update(
            window_size=256, promote_at_current_cap=True,
        )
    else:
        cfg.curriculum = {}


def make_stepping_stones_env_cfg(play: bool = False):
    """Build the task with free footfall exploration and physical contact adjudication."""
    cfg = flat_env_cfg(play=False)
    robot = cfg.scene.entities["robot"]
    robot.spec_fn = get_stepping_stones_spec
    # Align the front feet under the hip pitch axes in X and match touchdown heights.
    joint_pos = {
        "(fl|rl)_hip_abduction_joint": 0.15,
        "(fr|rr)_hip_abduction_joint": -0.15,
        "(fl|fr)_hip_pitch_joint": 0.745,
        "(rl|rr)_hip_pitch_joint": 0.80,
        "(fl|fr)_knee_joint": -1.396,
        "(rl|rr)_knee_joint": -1.40,
    }
    robot.init_state = replace(robot.init_state, pos=(0.0, 0.0, 0.362), joint_pos=joint_pos)
    cfg.episode_length_s = 30.0
    cfg.scene.terrain = TerrainEntityCfg(
        terrain_type="generator",
        terrain_generator=TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=2.0,
            num_rows=len(COMPETITION_STONE_COUNTS),
            num_cols=1,
            layout_shape=None,
            curriculum=True,
            sub_terrains={
                "competition_stones": SteppingStonesTerrainCfg(proportion=1.0, competition=True),
            },
            difficulty_range=(0.0, 1.0),
            color_scheme="none",
        ),
        max_init_terrain_level=0,
    )

    cfg.scene.sensors = tuple(cfg.scene.sensors) + (
        ContactSensorCfg(
            name="stepping_shin_contact",
            primary=ContactMatch(mode="geom", pattern=".*_shin_collision", entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force", "pos", "normal", "tangent"),
            reduce="maxforce", num_slots=4, global_frame=True,
        ),
        ContactSensorCfg(
            name="stepping_foot_contact",
            primary=ContactMatch(mode="body", pattern=FOOT_BODY_NAMES, entity="robot"),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "pos", "normal", "force"),
            reduce="mindist",
            num_slots=1,
            history_length=0,
        ),
    )

    cfg.commands["twist"] = SteppingStonesVelocityCommandCfg(
        entity_name="robot",
        resampling_time_range=(60.0, 60.0),
        heading_command=False,
        rel_standing_envs=0.0,
        rel_heading_envs=0.0,
        rel_world_envs=0.0,
        rel_forward_envs=1.0,
        init_velocity_prob=0.0,
        ranges=SteppingStonesVelocityCommandCfg.Ranges(
            lin_vel_x=STEPPING_FORWARD_SPEED_RANGE, lin_vel_y=(0.0, 0.0), ang_vel_z=(0.0, 0.0), heading=None
        ),
    )

    cfg.events.pop("reset_base", None)
    cfg.events.pop("push_robot", None)
    cfg.events["reset_stepping_stones"] = EventTermCfg(func=reset_stepping_stones, mode="reset")

    task_terms = {
        "stone_relative_positions": ObservationTermCfg(
            func=stone_relative_positions, scale=0.25, noise=Unoise(n_min=-0.002, n_max=0.002)
        ),
        "active_stone_mask": ObservationTermCfg(func=active_stone_mask),
        "visited_stone_mask": ObservationTermCfg(func=visited_stone_mask),
        "platform_relative_positions": ObservationTermCfg(
            func=platform_relative_positions, scale=0.25, noise=Unoise(n_min=-0.002, n_max=0.002)
        ),
        "stage": ObservationTermCfg(func=stage_observation),
        "strict_ground_check": ObservationTermCfg(func=strict_ground_observation),
        "foot_contact": ObservationTermCfg(func=foot_contact_observation),
        "settle_progress": ObservationTermCfg(func=settle_progress_observation),
        "route_direction": ObservationTermCfg(func=route_direction_observation),
        "navigation_valid": ObservationTermCfg(func=navigation_valid_observation),
        "remaining_time": ObservationTermCfg(func=remaining_time_observation),
    }
    cfg.observations["actor"].terms.update(task_terms)
    cfg.observations["critic"].terms.update(deepcopy(task_terms))

    for group in cfg.observations.values():
        group.nan_policy = "error"
        for term in group.terms.values():
            bounds = term.clip or (-100.0, 100.0)
            term.clip = (max(bounds[0], -100.0), min(bounds[1], 100.0))
    action_rate = cfg.rewards["action_rate"]
    joint_pos_limits = replace(cfg.rewards["joint_pos_limits"], weight=-5.0)
    cfg.rewards = {
        "stepping_cover": RewardTermCfg(func=cover_reward, weight=12.0),
        "stepping_exit_landing": RewardTermCfg(func=exit_landing_reward, weight=2.0),
        "stepping_exit_front_alignment": RewardTermCfg(func=exit_front_alignment_reward, weight=12.0),
        "stepping_exit_rear_alignment": RewardTermCfg(func=exit_rear_alignment_reward, weight=6.0),
        "stepping_exit_fl_retreat": RewardTermCfg(func=exit_fl_retreat_penalty, weight=-30.0),
        "stepping_exit_rr_overshoot": RewardTermCfg(func=exit_rr_overshoot_penalty, weight=-30.0),
        "stepping_exit_support": RewardTermCfg(func=exit_support_deficit_penalty, weight=-20.0),
        "stepping_exit_level": RewardTermCfg(func=exit_level_reward, weight=4.0),
        "stepping_exit_center": RewardTermCfg(func=exit_center_penalty, weight=-20.0),
        "stepping_exit_arrival": RewardTermCfg(func=exit_arrival_reward, weight=16.0),
        "stepping_exit_balance": RewardTermCfg(func=exit_balance_penalty, weight=-80.0),
        "stepping_exit_stance_shape": RewardTermCfg(func=exit_stance_shape_penalty, weight=-15.0),
        "stepping_exit_height": RewardTermCfg(func=exit_height_penalty, weight=-8.0),
        "stepping_exit_motion": RewardTermCfg(func=exit_motion_penalty, weight=-10.0),
        "stepping_exit_four_support": RewardTermCfg(func=exit_four_support_reward, weight=8.0),
        "stepping_exit_three_support": RewardTermCfg(func=exit_three_support_reward, weight=2.0),
        "stepping_exit_roll": RewardTermCfg(func=exit_roll_penalty, weight=-12.0),
        "stepping_exit_forward_pitch_rate": RewardTermCfg(func=exit_forward_pitch_rate_penalty, weight=-15.0),
        "stepping_exit_stability": RewardTermCfg(func=exit_stability_reward, weight=8.0),
        "stepping_body_progress": RewardTermCfg(func=stepping_body_progress_reward, weight=20.0),
        "stepping_stance_backstroke": RewardTermCfg(func=stepping_stance_backstroke_reward, weight=4.0),
        "stepping_low_clearance": RewardTermCfg(func=stepping_low_clearance_penalty, weight=-4.0),
        "stepping_gap_drop": RewardTermCfg(func=stepping_gap_drop_penalty, weight=-40.0),
        "stepping_gap_descent": RewardTermCfg(func=stepping_gap_descent_penalty, weight=-15.0),
        "stepping_swing_joint_speed": RewardTermCfg(func=stepping_swing_joint_speed_penalty, weight=-12.0),
        "stepping_swing_foot_speed": RewardTermCfg(func=stepping_swing_foot_speed_penalty, weight=-8.0),
        "stepping_swing_height": RewardTermCfg(func=stepping_swing_envelope_penalty, weight=-12.0),
        "stepping_swing_backtrack": RewardTermCfg(func=stepping_swing_backtrack_penalty, weight=-10.0),
        "stepping_landing_speed": RewardTermCfg(func=stepping_landing_speed_penalty, weight=-6.0),
        "stepping_exit_approach": RewardTermCfg(func=stepping_exit_approach_reward, weight=2.0),
        "stepping_same_row_landing": RewardTermCfg(func=stepping_same_row_landing_reward, weight=2.0),
        "stepping_hip_abduction_symmetry": RewardTermCfg(func=stepping_hip_abduction_symmetry_penalty, weight=-4.0),
        "stepping_foot_row_alignment": RewardTermCfg(func=stepping_foot_row_penalty, weight=-4.0),
        "stepping_leg_follow": RewardTermCfg(func=stepping_leg_follow_reward, weight=1.0),
        "stepping_foot_above_spawn_knee": RewardTermCfg(func=stepping_foot_above_spawn_knee_penalty, weight=-10.0),
        "stepping_landing_reach": RewardTermCfg(func=stepping_landing_reach_penalty, weight=-3.0),
        "stepping_foot_side": RewardTermCfg(func=stepping_foot_side_penalty, weight=-2.0),
        "stepping_success": RewardTermCfg(func=success_reward, weight=40.0),
        "stepping_failure": RewardTermCfg(
            func=stepping_failure_reward, weight=-50.0,
            params={"timeout_multiplier": 2.0, "exit_approach_multiplier": 1.6},
        ),
        "stepping_forward_velocity": RewardTermCfg(func=forward_velocity_reward, weight=8.0),
        "stepping_body_stall": RewardTermCfg(
            func=stepping_body_stall_penalty, weight=-20.0,
            params={"grace_s": 0.30, "ramp_s": 0.30, "minimum_speed_fraction": 0.75},
        ),
        "stepping_no_foot_progress": RewardTermCfg(
            func=stepping_no_foot_progress_penalty, weight=-12.0,
            params={"grace_s": 0.80, "ramp_s": 0.40},
        ),
        "stepping_body_pose": RewardTermCfg(func=stepping_pose_penalty, weight=-3.0),
        "stepping_body_pitch": RewardTermCfg(
            func=stepping_body_pitch_penalty, weight=-6.0,
            params={"tolerance_degrees": 3.0, "scale_degrees": 12.0, "exit_nose_down_multiplier": 5.0},
        ),
        "stepping_route_centerline": RewardTermCfg(
            func=stepping_route_centerline_penalty, weight=-4.0,
            params={"yaw_tolerance_degrees": 5.0, "yaw_scale_degrees": 15.0,
                    "lateral_tolerance_m": 0.02, "lateral_scale_m": 0.08},
        ),
        "stepping_hip_pitch_limit": RewardTermCfg(
            func=stepping_hip_pitch_limit_penalty,
            weight=-10.0,
            params={"maximum_degrees": math.degrees(STEPPING_HIP_PITCH_LIMIT_RAD),
                    "margin_degrees": 5.0, "scale_degrees": 5.0},
        ),
        "stepping_startup_right_front_support": RewardTermCfg(
            func=startup_right_front_support_penalty, weight=-12.0,
            params={"early_step_cost_s": 2.0 / 12.0},
        ),
        "stepping_startup_four_foot_hold": RewardTermCfg(
            func=startup_four_foot_hold_penalty, weight=-15.0,
        ),
        "stepping_startup_support": RewardTermCfg(func=startup_integral, weight=12.0, params={"key": "startup_support_time"}),
        "stepping_startup_position": RewardTermCfg(func=startup_integral, weight=-12.0, params={"key": "startup_position_time"}),
        "stepping_startup_front_pair": RewardTermCfg(func=startup_integral, weight=-15.0, params={"key": "startup_both_front_time"}),
        "stepping_startup_pose": RewardTermCfg(func=startup_motion_cost, weight=-8.0, params={"kind": "pose"}),
        "stepping_startup_joint_speed": RewardTermCfg(func=startup_motion_cost, weight=-4.0, params={"kind": "joint_speed"}),
        "stepping_startup_body_speed": RewardTermCfg(func=startup_motion_cost, weight=-6.0, params={"kind": "body_speed"}),
        "stepping_startup_complete": RewardTermCfg(func=startup_event, weight=5.0, params={"key": "startup_completion_pulse"}),
        "stepping_startup_clean_first": RewardTermCfg(func=startup_event, weight=5.0, params={"key": "startup_clean_first_pulse"}),
        "stepping_knee_reverse": RewardTermCfg(func=stepping_knee_reverse_penalty, weight=-20.0),
        "stepping_shin_stone": RewardTermCfg(
            func=stepping_shin_stone_penalty, weight=-8.0, params={"contact_event_cost_s": 5.0 / 8.0},
        ),
        "joint_pos_limits": joint_pos_limits,
        "action_rate": replace(action_rate, weight=-0.01),
    }

    cfg.terminations.pop("time_out", None)
    cfg.terminations.pop("base_height_out_of_range", None)
    cfg.terminations.pop("joint_pos_out_of_limits", None)
    cfg.terminations["stepping_failed"] = TerminationTermCfg(func=stepping_failed)
    cfg.terminations["stepping_settle_timeout"] = TerminationTermCfg(func=stepping_settle_timeout)
    cfg.terminations["stepping_stalled"] = TerminationTermCfg(func=stepping_stalled, params={"timeout_s": 2.5})
    cfg.terminations["stepping_timeout"] = TerminationTermCfg(func=stepping_timeout, time_out=True)
    cfg.terminations["stepping_succeeded"] = TerminationTermCfg(func=stepping_succeeded)

    cfg.metrics["stepping_contact_latch"] = MetricsTermCfg(
        func=collect_stepping_stones_substep, per_substep=True,
        params={"landing_reach_margin_m": LANDING_REACH_MARGIN_M,
                "landing_reach_scale_m": LANDING_REACH_SCALE_M,
                "body_progress_speed_tau_s": BODY_PROGRESS_SPEED_TAU_S,
                "stance_slip_tolerance_mps": STANCE_SLIP_TOLERANCE_MPS,
                "stance_lateral_scale_mps": STANCE_LATERAL_SCALE_MPS,
                "follow_air_time_s": FOLLOW_AIR_TIME_S,
                "follow_entry_distance_m": FOLLOW_ENTRY_DISTANCE_M,
                "follow_stone_distance_m": FOLLOW_STONE_DISTANCE_M,
                "follow_body_progress_m": FOLLOW_BODY_PROGRESS_M,
                "startup_hold_s": STARTUP_HOLD_S,
                "startup_contact_grace_s": STARTUP_CONTACT_GRACE_S,
                "startup_hold_max_xy_m": STARTUP_HOLD_MAX_XY_M,
                "startup_hold_max_up_m": STARTUP_HOLD_MAX_UP_M,
                "low_clearance_m": LOW_CLEARANCE_M,
                "low_clearance_speed_tolerance_mps": LOW_CLEARANCE_SPEED_TOL_MPS,
                "low_clearance_full_speed_mps": LOW_CLEARANCE_FULL_SPEED_MPS,
                "hip_abduction_symmetry_tolerance_degrees": HIP_ABDUCTION_SYMMETRY_TOLERANCE_DEG,
                "hip_abduction_symmetry_scale_degrees": HIP_ABDUCTION_SYMMETRY_SCALE_DEG,
                "foot_row_tolerance_m": FOOT_ROW_TOLERANCE_M,
                "foot_row_scale_m": FOOT_ROW_SCALE_M},
    )
    for key, reduce in (
        ("success", "last"),
        ("failure", "last"),
        ("timeout_failure", "last"),
        ("shin_contact_events", "last"),
        ("covered_fraction", "last"),
        ("body_forward_distance_m", "last"),
        ("peak_foot_above_spawn_knee_m", "last"),
        ("peak_landing_reach_excess_m", "last"),
        ("exit_landed_feet", "last"),
        *((f"exit_{key}", "last") for key in EXIT_DIAGNOSTIC_KEYS),
        ("exit_rr_alignment_event", "last"),
        ("exit_rr_alignment_error_m", "last"),
        ("exit_fl_max_retreat_m", "last"),
        ("exit_rr_max_overshoot_m", "last"),
        ("pending_cover_fraction", "last"),
        ("longest_stall_time_s", "last"),
        ("shin_borrow_time_s", "last"),
        ("knee_nonpositive_time_s", "last"),
        ("peak_knee_reverse_deg", "last"),
        ("startup_left_front_landed", "last"),
        ("startup_wait_expired", "last"),
        ("fr_2_to_4", "last"),
        ("rl_5_to_exit_started", "last"),
        ("rl_5_to_exit_landed", "last"),
        ("rl_5_to_exit_drop_s", "last"),
        ("peak_swing_backtrack_m", "last"),
        ("exit_top_all_confirmed", "last"),
        ("exit_lock_speed_mps", "last"),
        ("exit_lock_support", "last"),
        ("exit_lock_x_m", "last"),
        ("end_pitch_deg", "last"),
        ("end_abs_roll_deg", "last"),
        ("startup_hold_unloaded_s", "last"),
        ("startup_hold_early_steps", "last"),
        ("startup_hold_support_s", "last"),
        ("startup_hold_completed", "last"),
        ("startup_right_front_unloaded_s", "last"),
        ("startup_right_front_early_steps", "last"),
        ("startup_right_front_violation_active", "last"),
        ("foot_progress_fl", "last"),
        ("foot_progress_fr", "last"),
        ("foot_progress_rl", "last"),
        ("foot_progress_rr", "last"),
        ("follow_steps_fl", "last"),
        ("follow_steps_fr", "last"),
        ("follow_steps_rl", "last"),
        ("follow_steps_rr", "last"),
        ("entry_preps_fl", "last"),
        ("entry_preps_fr", "last"),
        ("entry_preps_rl", "last"),
        ("entry_preps_rr", "last"),
        ("peak_foot_unloaded_fl_s", "last"),
        ("peak_foot_unloaded_fr_s", "last"),
        ("peak_foot_unloaded_rl_s", "last"),
        ("peak_foot_unloaded_rr_s", "last"),
        ("low_clearance_motion_fl_s", "last"),
        ("low_clearance_motion_fr_s", "last"),
        ("low_clearance_motion_rl_s", "last"),
        ("low_clearance_motion_rr_s", "last"),
        ("gap_drop_fl_s", "last"),
        ("gap_drop_fr_s", "last"),
        ("gap_drop_rl_s", "last"),
        ("gap_drop_rr_s", "last"),
        ("stone_count", "last"),
        ("stone_gap_m", "last"),
        ("exit_reached", "last"),
        ("exit_current_supported_feet", "last"),
        ("exit_missing_support_time_s", "last"),
        ("exit_left_front_prelock_unloaded_s", "last"),
        ("exit_best_stable_time_s", "last"),
        ("exit_hold_locked", "last"),
        ("exit_hold_offset_m", "last"),
        ("exit_standing_height_error_m", "last"),
        ("forward_speed_mps", "mean"),
        ("body_progress_speed_mps", "mean"),
        ("stance_backstroke_score", "mean"),
        ("body_pitch_error_deg", "mean"),
        ("body_roll_error_deg", "mean"),
        ("hip_abduction_front_pair_error_deg", "mean"),
        ("hip_abduction_rear_pair_error_deg", "mean"),
        ("peak_hip_abduction_pair_error_deg", "last"),
        ("peak_foot_row_error_m", "last"),
        ("foot_row_error_fl_m", "mean"),
        ("foot_row_error_fr_m", "mean"),
        ("foot_row_error_rl_m", "mean"),
        ("foot_row_error_rr_m", "mean"),
        ("route_yaw_error_deg", "mean"),
        ("route_lateral_error_m", "mean"),
        ("peak_foot_clearance_m", "last"),
    ):
        cfg.metrics[f"stepping_{key}"] = MetricsTermCfg(
            func=stepping_metric, params={"key": key}, reduce=reduce
        )
    swing_metrics = ["motor_above_noload_s", "motor_above_noload_drive_s", "motor_above_noload_brake_s"]
    for leg in LEG_NAMES:
        swing_metrics.extend((
            f"swing_peak_joint_speed_{leg}_radps", f"swing_peak_foot_speed_{leg}_mps",
            f"swing_duration_{leg}_s", f"swing_count_{leg}",
            *(f"swing_peak_{kind}_speed_{leg}_radps" for kind in JOINT_TYPES),
        ))
    for key in swing_metrics:
        cfg.metrics[f"stepping_{key}"] = MetricsTermCfg(func=stepping_metric, params={"key": key}, reduce="last")
    cfg.curriculum = {
        "stepping_stone_levels": CurriculumTermCfg(
            func=SteppingStoneCurriculum,
            params={
                "window_size": 256,
                "success_threshold": 0.80,
                "demote_threshold": 0.40,
                "initial_level_cap": 0,
                "promote_at_current_cap": True,
            },
        )
    }

    if play:
        if os.environ.get("POINTLEG_TRACE_RESETS") == "1":
            cfg.recorders["stepping_resets"] = RecorderTermCfg(func=SteppingResetRecorder)
        cfg.seed = 42
        fixed_competition = os.environ.get("POINTLEG_PLAY_COMPETITION_SIX") == "1"
        if fixed_competition:
            configure_competition_six(cfg)
        cfg.events["reset_stepping_stones"].params["randomize_levels"] = not fixed_competition
        cfg.episode_length_s = int(1e9)
        cfg.curriculum = {}
        cfg.events = {
            name: term
            for name, term in cfg.events.items()
            if name in ("reset_scene", "reset_joints", "reset_stepping_stones")
        }
        for group in cfg.observations.values():
            group.enable_corruption = False
        for action in cfg.actions.values():
            if hasattr(action, "min_delay"):
                action.min_delay = action.max_delay = 0
    return cfg
