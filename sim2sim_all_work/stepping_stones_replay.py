"""Build the trained stepping-stone observations from native MuJoCo data."""

import math

import mujoco
import numpy as np
import torch

from pointleg.mdp.stepping_stones import (
    BODY_PROGRESS_SPEED_TAU_S,
    EXIT_CONTACT_TIME_S,
    EXIT_TOP_CONFIRM_S,
    EXIT_HEIGHT_TOL_M,
    EXIT_LINEAR_SPEED_MPS,
    EXIT_ANGULAR_SPEED_RADPS,
    EXIT_APPROACH_SPEED_MPS,
    EXIT_BRAKE_LEAD_M,
    exit_approach_fraction,
    slew_exit_speed,
    EXIT_FOOT_SPEED_MPS,
    EXIT_FRONT_ALIGNMENT_TOL_M,
    EXIT_SURFACE,
    EXIT_SETTLE_TIME_S,
    EXIT_SETTLE_TIMEOUT_S,
    EXIT_TILT_TOL_RAD,
    GROUND_CONTACT_Z_TOL,
    LeftFrontFirstStoneSupport,
    LeftFrontHandoff,
    MIN_FOOT_SUPPORT_N,
    MIN_TOP_NORMAL_Z,
    SHIN_SUPPORT_N,
    SPAWN_X,
    STEPPING_FORWARD_SPEED_RANGE,
    STONE_CONTACT_TIME_S,
    TOP_CONTACT_Z_TOL,
    TOP_EDGE_TOL,
    landing_reach_cost,
    low_clearance_motion_cost,
    hip_abduction_symmetry_errors,
    shin_contact_events,
    stance_backstroke_score,
)
from pointleg.robot_cfg import BASE_BODY_NAME, FOOT_BODY_NAMES, LEG_JOINT_NAMES, LEG_NAMES
from pointleg.terrains.stepping_stones import COMPETITION_STONE_COUNT, MAX_STONES
from pointleg.mdp.fixed_stone_gait import FixedStoneGait
from pointleg.mdp.leg_follow import LEG_FOLLOW_TRACE_FIELDS, LegFollowTracker
from pointleg.mdp.startup_hold import StartupFourFootHold


STEPPING_TASK = "PointLeg-SteppingStones-v0"
LEFT_FRONT = LEG_NAMES.index("fl")
LEFT_REAR = LEG_NAMES.index("rl")
RIGHT_REAR = LEG_NAMES.index("rr")
RIGHT_FRONT = LEG_NAMES.index("fr")
STEPPING_POSTURE_TRACE_FIELDS = (
    tuple(f"{leg}_hip_abduction_deg" for leg in LEG_NAMES)
    + ("front_hip_abduction_pair_error_deg", "rear_hip_abduction_pair_error_deg")
    + tuple(f"{leg}_foot_row_error_m" for leg in LEG_NAMES)
    + ("body_roll_deg",)
)
SWING_SPEED_TRACE_FIELDS = tuple(
    f"swing_{leg}_{field}" for leg in LEG_NAMES for field in (
        "contact_found", "effective_support", "support_surface", "foot_x_m",
        "hip_abduction_radps", "hip_pitch_radps", "knee_radps", "foot_speed_mps",
        "hip_abduction_torque_nm", "hip_pitch_torque_nm", "knee_torque_nm",
    )
)
STEPPING_TRACE_FIELDS = (
    "time_s", "episode_time_s", "episode_index", "rr_foot_x_m", "rr_foot_z_m", "rr_target", "rr_target_x_m",
    "rr_foot_minus_target_x_m", "rr_foot_normal_n", "rr_foot_surface", "rr_foot_supported",
    "rr_foot_contact_x_m", "rr_foot_contact_y_m", "rr_foot_contact_z_m",
    "rr_shin_upward_n", "rr_shin_surface", "rr_shin_contact_x_m", "rr_shin_contact_y_m",
    "rr_shin_contact_z_m", "ground_feet", "failed", "finished",
    "fr_foot_x_m", "fr_foot_z_m", "fr_target", "fr_target_x_m", "fr_foot_minus_target_x_m",
    "fr_foot_normal_n", "fr_foot_surface", "fr_foot_supported",
    "fr_foot_contact_x_m", "fr_foot_contact_y_m", "fr_foot_contact_z_m",
    "fr_shin_upward_n", "fr_stone_landing", "fr_landing_offset_x_m",
    "settling", "exit_stable_time_s", "exit_settle_timeout",
    "lf_foot_normal_n", "lf_shin_upward_n", "lf_foot_supported",
    "rr_transfer_active", "lf_overlap_event", "lf_landing_blocked",
    "lf_stone_landing", "lf_stone_landing_eligible", "lf_new_stone_covered",
    "rr_first_step_complete", "rr_follow_pending",
    "fixed_gait_step", "fixed_gait_swing_legs", "rl_foot_supported", "early_hind_legs",
    "rr_hip_pitch_deg", "rl_before_rr_backswing",
    "startup_left_front_landed", "startup_right_front_hold_violation", "startup_right_front_unloaded_s",
    "startup_right_front_early_steps", "startup_right_front_violation_active",
    "foot_unloaded_fl_s", "foot_unloaded_fr_s", "foot_unloaded_rl_s", "foot_unloaded_rr_s",
    "landing_reach_excess_m", "exit_landed_feet",
    "body_progress_speed_mps",
    "shin_contact_events",
    "stance_backstroke_score",
    "startup_hold_active", "startup_hold_unloaded_s", "startup_hold_early_steps",
    "startup_stand_end_s", "startup_left_landed_s", "startup_right_leave_s", "startup_clean_first_step",
    "rr_low_clearance_motion_cost", "rr_low_clearance_motion_s",
    "exit_missing_support_s", "exit_best_stable_progress",
    "exit_hold_locked", "exit_hold_offset_m", "exit_top_support", "exit_top_landed", "exit_best_stable_s",
    "forward_command_mps", "exit_result",
) + LEG_FOLLOW_TRACE_FIELDS + STEPPING_POSTURE_TRACE_FIELDS + SWING_SPEED_TRACE_FIELDS


def stepping_observation(env, name):
    return torch.tensor(env.stepping.values[name], dtype=torch.float32, device=env.device)[None]


class SteppingStonesReplay:
    def __init__(self, model, data, trace=None, *, standing_height, standing_joint_pos):
        self.model = model
        self.data = data
        self.trace = trace
        course_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "stepping_stones")
        if course_id < 0:
            raise ValueError("Stepping stones requires a --scene containing the stepping_stones body")
        entry_id = model.geom("stones_entry_platform").id
        exit_id = model.geom("stones_exit_platform").id
        self.body_id = model.body(BASE_BODY_NAME).id
        self.hip_body_ids = np.array([model.body(f"{leg}_hip_pitch_Link").id for leg in LEG_NAMES])
        self.knee_body_ids = np.array([model.body(f"{leg}_knee_Link").id for leg in LEG_NAMES])
        self.standing_height = standing_height
        self.standing_joint_pos = standing_joint_pos
        self.joint_qpos_ids = np.array([model.joint(name).qposadr[0] for name in LEG_JOINT_NAMES])
        self.joint_dof_ids = np.array([model.joint(name).dofadr[0] for name in LEG_JOINT_NAMES])
        self.right_rear_hip_pitch_qpos = self.joint_qpos_ids[LEG_JOINT_NAMES.index("rr_hip_pitch_joint")]
        self.body_velocity = np.zeros(6)
        self.foot_velocity = np.zeros((len(LEG_NAMES), 6))
        self.feet = {model.geom(f"{name}_collision").id: i for i, name in enumerate(FOOT_BODY_NAMES)}
        self.shins = {model.geom(f"{leg}_shin_collision").id: i for i, leg in enumerate(LEG_NAMES)}
        self.foot_geoms = tuple(self.feet)
        self.contact_force = np.zeros(6)
        robot_root = model.body_rootid[self.body_id]
        self.terrain_geoms = model.body_rootid[model.geom_bodyid] != robot_root
        stone_ids = [
            int(i) for i in np.flatnonzero(model.geom_bodyid == course_id)
            if model.geom(int(i)).name.startswith("stone_")
        ]
        self.count = len(stone_ids)
        if not 2 <= self.count <= MAX_STONES:
            raise ValueError(f"Stepping-stone scene must have 2 to {MAX_STONES} named stone geoms")
        self.platforms = self._top_centers([entry_id, exit_id])
        axis = self.platforms[1, :2] - self.platforms[0, :2]
        length = np.linalg.norm(axis)
        if length <= 0:
            raise ValueError("Stepping-stone entry and exit must have distinct positions")
        self.direction = axis / length
        self.spawn_offset = SPAWN_X - model.geom_size[entry_id, 0]
        centers = self._top_centers(stone_ids)
        order = np.argsort(centers[:, :2] @ self.direction)
        self.stones = np.empty((MAX_STONES, 3))
        self.stones[:self.count] = centers[order]
        # Training keeps projected slots beyond the last stone and masks them as inactive.
        pitch = np.mean(np.diff(self.stones[:self.count, :2] @ self.direction))
        if pitch <= 0:
            raise ValueError("Stepping stones must advance from entry toward exit")
        for i in range(self.count, MAX_STONES):
            self.stones[i] = self.stones[i - 2]
            self.stones[i, :2] += 2 * pitch * self.direction
        self.stone_indices = {stone_ids[j]: i for i, j in enumerate(order)}
        self.stone_half_width = float(model.geom_size[stone_ids[0], 0])
        self.stone_names = [model.geom(stone_ids[j]).name for j in order]
        lateral = np.array([-self.direction[1], self.direction[0]])
        left_stones = (self.stones[:self.count, :2] - self.platforms[0, :2]) @ lateral > 0
        self.left_stones = torch.from_numpy(left_stones)[None]
        self.right_stones = np.flatnonzero(~left_stones)
        self.stone_x = self.stones[:self.count, :2] @ self.direction
        self.raised_surfaces = set(stone_ids) | {entry_id, exit_id}
        self.entry_id = entry_id
        self.exit_id = exit_id
        self.floor_height = self.platforms[0, 2] - 2 * model.geom_size[entry_id, 2]
        self.left_front_handoff = LeftFrontHandoff(1, "cpu")
        self.first_stone_front_support = LeftFrontFirstStoneSupport(1, "cpu")
        self.leg_follow = LegFollowTracker(1, "cpu")
        self.startup_hold = StartupFourFootHold(1, "cpu")
        self.fixed_enabled = False
        self.fixed_gait = FixedStoneGait(1, "cpu")
        self.handoff_active = torch.ones(1, dtype=torch.bool)
        self.episode_index = -1
        self.reset()

    def _top_centers(self, ids):
        if np.any(self.model.geom_type[ids] != mujoco.mjtGeom.mjGEOM_BOX):
            raise ValueError("Stepping-stone platforms and stones must be box geoms")
        positions = self.data.geom_xpos[ids].copy()
        local_z = self.data.geom_xmat[ids].reshape(-1, 3, 3)[:, :, 2]
        if not np.allclose(local_z, (0, 0, 1), atol=1e-5):
            raise ValueError("Stepping-stone tops must be horizontal")
        positions[:, 2] += self.model.geom_size[ids, 2]
        return positions

    def reset(self):
        self.episode_index += 1
        self.start_time = self.data.time
        self.exit_standing_height = float(self.data.xpos[self.body_id, 2] + self.platforms[1, 2] - self.platforms[0, 2])
        self.body_frontier_x = float(self.data.xpos[self.body_id, :2] @ self.direction)
        self.body_progress_speed_mps = 0.0
        self.body_progress_distance = 0.0
        initial_foot_x = self._course_points(self.data.geom_xpos[list(self.foot_geoms)])[:, 0]
        self.leg_follow.reset(foot_x=torch.tensor(initial_foot_x, dtype=torch.float32)[None])
        initial_feet = self.data.geom_xpos[list(self.foot_geoms)].copy()
        initial_feet[:, 2] -= self.model.geom_size[list(self.foot_geoms), 0]
        self.startup_hold.reset(foot_positions=torch.from_numpy(initial_feet)[None])
        self.startup_hold_active = not self.fixed_enabled
        self.stance_backstroke_score = 0.0
        self.low_clearance_cost = np.zeros(len(LEG_NAMES))
        self.low_clearance_motion_time = np.zeros(len(LEG_NAMES))
        self.command_speed = 0.0
        self.shin_loaded_substeps = torch.zeros(1, 4, dtype=torch.long)
        self.shin_released_substeps = torch.zeros(1, 4, dtype=torch.long)
        self.shin_contact_latched = torch.zeros(1, 4, dtype=torch.bool)
        self.shin_contact_event_count = 0
        self.visited = np.zeros(MAX_STONES, dtype=bool)
        self.exit_visited = np.zeros(4, dtype=bool)
        self.exit_rewarded = np.zeros(4, dtype=bool)
        knees = self.data.xpos[self.knee_body_ids]
        self.max_leg_reach = (np.linalg.norm(knees - self.data.xpos[self.hip_body_ids], axis=1)
                              + np.linalg.norm(self.data.geom_xpos[list(self.foot_geoms)] - knees, axis=1))
        self.stone_steps = np.zeros((4, self.count), dtype=int)
        self.support_steps = np.zeros(4, dtype=int)
        self.support_surface = np.full(4, -1, dtype=int)
        self.effective_support = np.zeros(4, dtype=bool)
        self.foot_unloaded_time = np.zeros(4)
        self.exit_steps = np.zeros(4, dtype=int)
        self.failed = False
        self.finished = False
        self.settling = False
        self.settle_timed_out = False
        self.settle_substeps = 0
        self.stable_substeps = 0
        self.best_stable_substeps = 0
        self.exit_missing_support_time = 0.0
        self._reset_exit_hold()
        self.left_front_handoff.reset(slice(None))
        right_front_geom = self.foot_geoms[RIGHT_FRONT]
        right_front_position = self.data.geom_xpos[right_front_geom].copy()
        right_front_position[2] -= self.model.geom_size[right_front_geom, 0]
        self.first_stone_front_support.reset(
            right_front_position=torch.from_numpy(right_front_position)[None],
        )
        self.startup_right_front_violation = False
        self.fixed_gait.reset(slice(None))
        self.last_surface = [self.entry_id] * len(self.feet)
        self.was_supported = [False] * len(self.feet)
        self.swing_target = [None] * len(self.feet)

    def _foot_contacts(self):
        nearest = [None] * len(self.feet)
        for index, contact in enumerate(self.data.contact):
            first, second = contact.geom
            if first in self.feet and self.terrain_geoms[second]:
                foot, surface, normal = self.feet[first], second, contact.frame[2]
            elif second in self.feet and self.terrain_geoms[first]:
                foot, surface, normal = self.feet[second], first, -contact.frame[2]
            else:
                continue
            if contact.efc_address < 0 or (nearest[foot] is not None and nearest[foot][0] <= contact.dist):
                continue
            nearest[foot] = (contact.dist, surface, normal, contact.pos, index)
        return nearest

    def _shin_load(self):
        load = np.zeros(len(LEG_NAMES))
        contact_force = np.zeros(len(LEG_NAMES))
        strongest_rr = -1.0
        rr_contact = None
        for index, contact in enumerate(self.data.contact):
            first, second = contact.geom
            if first in self.shins and self.terrain_geoms[second]:
                leg, surface, sign = self.shins[first], second, -1
            elif second in self.shins and self.terrain_geoms[first]:
                leg, surface, sign = self.shins[second], first, 1
            else:
                continue
            raised = surface in self.raised_surfaces
            if contact.efc_address < 0 or not raised:
                continue
            mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
            if raised:
                contact_force[leg] = max(contact_force[leg], float(np.linalg.norm(self.contact_force[:3])))
            vertical = max(0., sign * (self.contact_force[:3] @ contact.frame.reshape(3, 3)[:, 2]))
            load[leg] += vertical
            if leg == RIGHT_REAR and vertical > strongest_rr:
                strongest_rr = vertical
                rr_contact = (self.model.geom(surface).name, *contact.pos)
        return load, rr_contact, contact_force

    def _right_foot_trace(self, foot, contact, normal_force, supported):
        geom = self.foot_geoms[foot]
        position = self.data.geom_xpos[geom]
        x = position[:2] @ self.direction
        previous = self.stone_indices.get(self.last_surface[foot], -1)
        if supported and self.was_supported[foot] and previous >= 0:
            target = self.stone_names[previous]
            target_x = self.stone_x[previous]
        else:
            if self.swing_target[foot] is None:
                self.swing_target[foot] = self._next_right_foot_target(self.last_surface[foot], previous)
            target, target_x = self.swing_target[foot]
        foot_contact = (self.model.geom(contact[1]).name, *contact[3]) if contact is not None else ("", "", "", "")
        if supported:
            self.last_surface[foot] = contact[1]
            self.swing_target[foot] = None
        self.was_supported[foot] = supported
        return (
            x, position[2] - self.model.geom_size[geom, 0], target, target_x, x - target_x, normal_force,
            foot_contact[0], int(supported), *foot_contact[1:],
        )

    def _next_right_foot_target(self, last_surface, previous):
        candidates = self.right_stones[self.right_stones > previous]
        if last_surface != self.exit_id and candidates.size:
            stone = candidates[0]
            return self.stone_names[stone], self.stone_x[stone]
        return self.model.geom(self.exit_id).name, self.platforms[1, :2] @ self.direction

    def _posture_trace_values(self):
        angles = self.data.qpos[self.joint_qpos_ids[::3]]
        pair_error = hip_abduction_symmetry_errors(torch.from_numpy(angles)[None])[0].numpy()
        foot_y = self._course_points(self.data.geom_xpos[list(self.foot_geoms)])[:, 1]
        row_y = np.tile(self._course_points(self.stones[:2])[:, 1], 2)
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        roll = math.atan2(rotation[2, 1], rotation[2, 2])
        return (*np.rad2deg(angles), *np.abs(np.rad2deg(pair_error)), *(foot_y - row_y), math.degrees(roll))

    def _swing_speed_trace_values(self, contacts, supported):
        joint_vel = self.data.qvel[self.joint_dof_ids].reshape(4, 3)
        torque = self.data.qfrc_actuator[self.joint_dof_ids].reshape(4, 3)
        positions = self._course_points(self.data.geom_xpos[list(self.foot_geoms)])
        values = []
        for leg, geom in enumerate(self.foot_geoms):
            velocity = np.zeros(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom, velocity, 0)
            values.extend((int(contacts[leg] is not None), int(supported[leg]),
                           int(self.support_surface[leg]), float(positions[leg, 0]),
                           *joint_vel[leg], float(np.linalg.norm(velocity[3:])), *torque[leg]))
        return values

    def _trace_feet(self, contacts, normal_force, supported, shin_load, rr_shin_contact, ground_feet, left_front_trace):
        foot_bottom = self.data.geom_xpos[list(self.foot_geoms)].copy()
        foot_bottom[:, 2] -= self.model.geom_size[list(self.foot_geoms), 0]
        _, reach_excess = landing_reach_cost(
            torch.from_numpy(self.data.xpos[self.hip_body_ids])[None], torch.from_numpy(foot_bottom)[None],
            torch.from_numpy(self.max_leg_reach)[None], torch.from_numpy(self._foot_reference_z(foot_bottom))[None],
            torch.from_numpy(supported)[None],
        )
        rr = self._right_foot_trace(RIGHT_REAR, contacts[RIGHT_REAR], normal_force[RIGHT_REAR], supported[RIGHT_REAR])
        fr = self._right_foot_trace(RIGHT_FRONT, contacts[RIGHT_FRONT], normal_force[RIGHT_FRONT], supported[RIGHT_FRONT])
        fr_stone, fr_offset = "", ""
        contact = contacts[RIGHT_FRONT]
        if not self.failed and supported[RIGHT_FRONT]:
            stone = self.stone_indices.get(contact[1])
            confirmed = math.ceil(STONE_CONTACT_TIME_S / self.model.opt.timestep)
            if stone is not None and self.stone_steps[RIGHT_FRONT, stone] == confirmed:
                fr_stone = self.stone_names[stone]
                fr_offset = contact[3][:2] @ self.direction - self.stone_x[stone]
        gait_step, swing_legs, early_hind = "", "", ""
        gait = self.fixed_gait
        if self.fixed_enabled and gait.ready.item() and not gait.done.item():
            gait_step = gait.phase.item() + 1
            moving = gait.swing_mask(torch.tensor([self.count]))[0].tolist()
            swing_legs = " ".join(leg for leg, can_swing in zip(LEG_NAMES, moving, strict=True) if can_swing)
            early_hind = " ".join(
                leg for leg, time in zip((LEG_NAMES[LEFT_REAR], LEG_NAMES[RIGHT_REAR]),
                                         gait.early_hind_loss_time[0].tolist(), strict=True) if time > 0
            )
        self.trace((
            self.data.time, self.data.time - self.start_time, self.episode_index, *rr,
            shin_load[RIGHT_REAR], *(rr_shin_contact or ("", "", "", "")),
            " ".join(ground_feet), int(self.failed), int(self.finished),
            *fr, shin_load[RIGHT_FRONT], fr_stone, fr_offset,
            int(self.settling), self.stable_substeps * self.model.opt.timestep, int(self.settle_timed_out),
            normal_force[LEFT_FRONT], shin_load[LEFT_FRONT], int(supported[LEFT_FRONT]), *left_front_trace,
            int(self.left_front_handoff.first_right_rear_step_complete.item()),
            int(self.left_front_handoff.right_rear_follow_pending.item()),
            gait_step, swing_legs, int(supported[LEFT_REAR]), early_hind,
            math.degrees(self.data.qpos[self.right_rear_hip_pitch_qpos]),
            int(gait.left_rear_early_swing_time[0].item() > 0) if self.fixed_enabled else "",
            int(self.first_stone_front_support.released.item()),
            int(self.startup_right_front_violation),
            self.first_stone_front_support.violation_time_s.item(),
            int(self.first_stone_front_support.early_steps.item()),
            int(self.first_stone_front_support.violation_active.item()),
            *self.foot_unloaded_time.tolist(),
            float(reach_excess[0]), int(self.exit_rewarded.sum()),
            self.body_progress_speed_mps,
            self.shin_contact_event_count,
            self.stance_backstroke_score,
            int(self.startup_hold_active), float(self.startup_hold.violation_time_s.sum()),
            int(self.startup_hold.early_steps.sum()),
            -1.0 if self.startup_hold.holding.item() else self.startup_hold.hold_time_s.item(),
            # Historical trace columns no longer maintained by the first-stone guard.
            '', '', '',
            float(self.low_clearance_cost[RIGHT_REAR]), float(self.low_clearance_motion_time[RIGHT_REAR]),
            self.exit_missing_support_time,
            self.best_stable_substeps / math.ceil(EXIT_SETTLE_TIME_S / self.model.opt.timestep),
            int(self.exit_hold_locked), self.exit_hold_offset_m,
            "".join(str(int(support)) for support in (self.effective_support & (self.support_surface == EXIT_SURFACE))),
            "".join(str(int(landed)) for landed in self.exit_visited),
            self.best_stable_substeps * self.model.opt.timestep, self.command_speed,
            ("success" if self.finished else "settle_timeout" if self.settle_timed_out else self.failure_reason),
            *self.leg_follow.trace_values(),
            *self._posture_trace_values(),
            *self._swing_speed_trace_values(contacts, supported),
        ))

    def _reset_exit_hold(self):
        self.exit_braking_started = False
        self.exit_brake_fraction = 0.0
        self.exit_command_mps = 0.0
        self.exit_cruise_mps = 0.0
        self.exit_four_support_substeps = 0
        self.exit_hold_lateral_m = 0.0
        self.exit_hold_locked = False
        self.exit_hold_offset_m = 0.0
        self.exit_fl_reference_x = 0.0
        self.body_low_substeps = 0
        self.failure_reason = ""

    def _exit_center_offsets(self):
        return self._exit_offsets(self.data.xpos[self.body_id])

    def _exit_offsets(self, position):
        offset = position[..., :2] - self.platforms[1, :2]
        lateral = np.array([-self.direction[1], self.direction[0]])
        return offset @ self.direction, offset @ lateral

    def _inside_exit_top(self, position):
        forward, lateral = self._exit_offsets(position)
        half_length, half_width = self.model.geom_size[self.exit_id, :2]
        return abs(forward) <= half_length and abs(lateral) <= half_width

    @property
    def six_stone_exit_hold(self):
        return not self.fixed_enabled and self.count == COMPETITION_STONE_COUNT

    def _foot_reference_z(self, foot_bottom):
        return np.full(len(foot_bottom), self.platforms[0, 2])

    def _record_exit_settle(self, on_exit, clean_support):
        if self.failed or self.finished:
            return
        dt = self.model.opt.timestep
        exit_support = on_exit & clean_support
        strict = self.six_stone_exit_hold
        confirm_s = EXIT_TOP_CONFIRM_S if strict else EXIT_CONTACT_TIME_S
        contact_steps = math.ceil(confirm_s / dt - 1.0e-9)
        self.exit_steps = np.where(exit_support, np.minimum(self.exit_steps + 1, contact_steps), 0)
        self.exit_visited |= self.exit_steps >= contact_steps
        covered = self.visited[:self.count].all()
        self.exit_rewarded |= covered & (self.exit_steps >= contact_steps)
        arrived = self.exit_visited.all()
        if self.fixed_enabled:
            self.settling |= covered and self.fixed_gait.done.item() and (arrived or exit_support.all())
        elif strict:
            forward, lateral = self._exit_center_offsets()
            body_on_top = self._inside_exit_top(self.data.xpos[self.body_id])
            half_length = self.model.geom_size[self.exit_id, 0]
            approach = (covered and self.exit_visited[:2].all() and np.isfinite(forward)
                        and forward >= -half_length - EXIT_BRAKE_LEAD_M)
            enter_settle = covered and arrived and not self.settling
            if (approach or enter_settle) and not self.exit_braking_started:
                self.exit_braking_started = True
                self.exit_command_mps = self.exit_cruise_mps
            self.settling |= enter_settle
            if approach:
                self.exit_brake_fraction = max(self.exit_brake_fraction, exit_approach_fraction(forward, half_length))
            if self.settling:
                self.exit_command_mps = 0.0
            elif self.exit_braking_started:
                target = self.exit_cruise_mps + (EXIT_APPROACH_SPEED_MPS - self.exit_cruise_mps) * self.exit_brake_fraction
                self.exit_command_mps = float(slew_exit_speed(np.float64(self.exit_command_mps), target, dt))
            zero_in_effect = (not enter_settle and self.command_speed == 0.0
                              and self.exit_command_mps == 0.0)
            four_on_zero = self.settling and body_on_top and exit_support.all() and zero_in_effect
            self.exit_four_support_substeps = (
                min(self.exit_four_support_substeps + 1, contact_steps) if four_on_zero else 0)
            foot_x = self.data.geom_xpos[list(self.foot_geoms), :2] @ self.direction
            left_x, right_x = foot_x[LEFT_FRONT], foot_x[RIGHT_FRONT]
            if self.exit_four_support_substeps >= contact_steps and not self.exit_hold_locked:
                self.exit_hold_locked = True
                self.exit_hold_offset_m = float(forward)
                self.exit_hold_lateral_m = float(lateral)
                self.exit_fl_reference_x = float(left_x)
            front_aligned = self.exit_hold_locked and max(
                abs(left_x - right_x), abs(right_x - self.exit_fl_reference_x),
                abs(left_x - self.exit_fl_reference_x),
            ) <= EXIT_FRONT_ALIGNMENT_TOL_M + 1.0e-6
        else:
            self.settling |= arrived
            if arrived and self.count < COMPETITION_STONE_COUNT:
                self.finished = True
                return
        if not self.settling:
            return
        self.settle_substeps += 1
        self.exit_missing_support_time += np.count_nonzero(~exit_support) * dt
        stable = covered and exit_support.all() and self._body_is_stable()
        if strict:
            height_ok = abs(self.data.xpos[self.body_id, 2] - self.exit_standing_height) <= EXIT_HEIGHT_TOL_M
            stable = stable and body_on_top and height_ok and zero_in_effect and front_aligned
        if stable and not self.fixed_enabled:
            stable = self._exit_velocities_are_low()
        self.stable_substeps = self.stable_substeps + 1 if stable else 0
        self.best_stable_substeps = max(self.best_stable_substeps, self.stable_substeps)
        self.finished = self.stable_substeps >= math.ceil(EXIT_SETTLE_TIME_S / dt)
        self.settle_timed_out = not self.finished and self.settle_substeps >= math.ceil(EXIT_SETTLE_TIMEOUT_S / dt)
        self.failed |= self.settle_timed_out

    def _check_exit_failure(self):
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        tilt = math.atan2(np.linalg.norm(rotation[2, :2]), rotation[2, 2])
        reference_z = self.platforms[1, 2]
        low = self.data.xpos[self.body_id, 2] < reference_z + 0.18
        self.body_low_substeps = self.body_low_substeps + 1 if low else 0
        body_contact = any(
            contact.efc_address >= 0 and (
                (self.model.geom_bodyid[contact.geom[0]] == self.body_id and self.terrain_geoms[contact.geom[1]])
                or (self.model.geom_bodyid[contact.geom[1]] == self.body_id and self.terrain_geoms[contact.geom[0]])
            ) for contact in self.data.contact
        )
        if body_contact:
            self.failure_reason = "base_ground_contact"
        elif tilt > 1.0:
            self.failure_reason = "bad_orientation"
        elif self.body_low_substeps >= math.ceil(0.10 / self.model.opt.timestep):
            self.failure_reason = "body_too_low"
        self.failed = bool(self.failure_reason)

    def _body_is_stable(self):
        rotation = self.data.xmat[self.body_id].reshape(3, 3)
        tilt = math.atan2(np.linalg.norm(rotation[2, :2]), rotation[2, 2])
        return math.isfinite(tilt) and tilt <= EXIT_TILT_TOL_RAD

    def _exit_velocities_are_low(self):
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.body_id, self.body_velocity, 0,
        )
        if not (np.linalg.norm(self.body_velocity[3:]) <= EXIT_LINEAR_SPEED_MPS
                and np.linalg.norm(self.body_velocity[:3]) <= EXIT_ANGULAR_SPEED_RADPS):
            return False
        for leg, geom in enumerate(self.foot_geoms):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom, self.foot_velocity[leg], 0,
            )
        return bool(np.all(np.linalg.norm(self.foot_velocity[:, 3:], axis=1) <= EXIT_FOOT_SPEED_MPS))

    def _update_stance_backstroke(self, stable_support, shin_load, progress_speed):
        mujoco.mj_objectVelocity(
            self.model, self.data, mujoco.mjtObj.mjOBJ_XBODY, self.body_id, self.body_velocity, 0,
        )
        for leg, geom in enumerate(self.foot_geoms):
            mujoco.mj_objectVelocity(
                self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, geom, self.foot_velocity[leg], 0,
            )
        lateral = np.array([-self.direction[1], self.direction[0]])
        basis = np.stack((self.direction, lateral), axis=1)
        body_velocity = self.body_velocity[3:5] @ basis
        foot_velocity = self.foot_velocity[:, 3:5] @ basis
        foot_bottom = self.data.geom_xpos[list(self.foot_geoms)].copy()
        foot_bottom[:, 2] -= self.model.geom_size[list(self.foot_geoms), 0]
        self.low_clearance_cost = low_clearance_motion_cost(
            torch.from_numpy(foot_bottom)[None], torch.from_numpy(self.foot_velocity[:, 3:6])[None],
            torch.from_numpy(self._foot_reference_z(foot_bottom))[None],
            torch.tensor([not self.settling and not self.failed and not self.finished
                          and not self.fixed_enabled and not self.startup_hold_active]),
        )[0].numpy()
        self.low_clearance_motion_time += (self.low_clearance_cost > 0.0) * self.model.opt.timestep
        self.stance_backstroke_score = float(stance_backstroke_score(
            torch.from_numpy(body_velocity)[None], torch.from_numpy(foot_velocity)[None],
            torch.from_numpy(stable_support)[None], torch.tensor([self.command_speed]),
            torch.tensor([progress_speed]),
            torch.tensor([not self.settling and not self.fixed_enabled and not self.startup_hold_active]),
            torch.tensor([bool(np.any(shin_load >= SHIN_SUPPORT_N))]),
        )[0])

    def _update_leg_follow(self, contacts, surface, stable_support, shin_load):
        foot_x = self._course_points(self.data.geom_xpos[list(self.foot_geoms)])[:, 0]
        allowed = torch.full((1, len(LEG_NAMES)), not self.startup_hold_active, dtype=torch.bool)
        guard = self.first_stone_front_support
        allowed[:, RIGHT_FRONT] &= ~guard.waiting
        self.leg_follow.update(
            torch.tensor(foot_x, dtype=torch.float32)[None],
            torch.tensor([[contact is not None for contact in contacts]]),
            torch.from_numpy(surface)[None], torch.from_numpy(stable_support)[None],
            torch.tensor([self.body_progress_distance]),
            torch.tensor([not self.settling and not self.failed and not self.fixed_enabled]),
            torch.tensor([bool(np.any(shin_load >= SHIN_SUPPORT_N))]), allowed, self.model.opt.timestep,
        )

    def record_substep(self):
        if self.failed:
            return
        self.leg_follow.paid.zero_()
        on_stone = np.zeros_like(self.stone_steps, dtype=bool)
        on_exit = np.zeros_like(self.exit_steps, dtype=bool)
        support_surface = np.full(len(self.feet), -1, dtype=np.int64)
        contacts = self._foot_contacts()
        shin_load, rr_shin_contact, shin_force = self._shin_load()
        events = shin_contact_events(
            torch.as_tensor(shin_force)[None], self.shin_loaded_substeps,
            self.shin_released_substeps, self.shin_contact_latched, self.model.opt.timestep,
        )
        self.shin_contact_event_count += int(events.sum())
        normal_force = np.zeros(len(self.feet))
        clean_support = np.zeros(len(self.feet), dtype=bool)
        ground_feet = []
        for foot, contact in enumerate(contacts):
            if contact is None:
                continue
            _, surface, normal_z, position, index = contact
            mujoco.mj_contactForce(self.model, self.data, index, self.contact_force)
            normal_force[foot] = self.contact_force[0]
            if position[2] <= self.floor_height + GROUND_CONTACT_Z_TOL:
                self.failed = True
                self.failure_reason = "illegal_ground_contact"
                ground_feet.append(LEG_NAMES[foot])
                continue
            stone = self.stone_indices.get(surface)
            top = self.stones[stone] if stone is not None else self.platforms[int(surface == self.exit_id)]
            if surface not in self.raised_surfaces or normal_z > -MIN_TOP_NORMAL_Z:
                continue
            if abs(position[2] - top[2]) > TOP_CONTACT_Z_TOL:
                continue
            delta = position - self.data.geom_xpos[surface]
            local_xy = delta @ self.data.geom_xmat[surface].reshape(3, 3)[:, :2]
            if np.any(np.abs(local_xy) > self.model.geom_size[surface, :2] + TOP_EDGE_TOL):
                continue
            if stone is not None:
                support_surface[foot] = stone + 1
            else:
                support_surface[foot] = EXIT_SURFACE if surface == self.exit_id else 0
            clean_support[foot] = normal_force[foot] >= MIN_FOOT_SUPPORT_N and shin_load[foot] < SHIN_SUPPORT_N
            if surface == self.exit_id:
                on_exit[foot] = True
            elif stone is not None and clean_support[foot]:
                on_stone[foot, stone] = True
        if self.six_stone_exit_hold and not self.failed:
            self._check_exit_failure()
        left_front_trace = ("", "", "", "", "", "")
        self.startup_hold_active = False
        if self.startup_hold.holding.item():
            bottom = self.data.geom_xpos[list(self.foot_geoms)].copy()
            bottom[:, 2] -= self.model.geom_size[list(self.foot_geoms), 0]
            self.startup_hold_active = bool(self.startup_hold.update(
                torch.from_numpy(bottom)[None], torch.from_numpy(support_surface)[None],
                torch.from_numpy(clean_support)[None], torch.tensor([not self.failed and not self.fixed_enabled]),
                self.model.opt.timestep,
            )[0])
        else:
            self.startup_hold.violation.zero_()
            self.startup_hold.early_event.zero_()
        if not self.failed:
            dt = self.model.opt.timestep
            body_x = float(self.data.xpos[self.body_id, :2] @ self.direction)
            clean_progress = (np.count_nonzero(clean_support) >= 2
                              and not np.any(shin_load >= SHIN_SUPPORT_N) and not self.settling
                              and not self.startup_hold_active)
            progress_speed = max(body_x - self.body_frontier_x, 0.0) / dt if clean_progress else 0.0
            self.body_progress_distance += progress_speed * dt
            speed_alpha = 1.0 - math.exp(-dt / BODY_PROGRESS_SPEED_TAU_S)
            self.body_progress_speed_mps = (
                self.body_progress_speed_mps + speed_alpha * (progress_speed - self.body_progress_speed_mps)
                if not self.settling else 0.0
            )
            self.body_frontier_x = max(self.body_frontier_x, body_x)
            holding = violation = blocked = False
            self.effective_support = clean_support.copy()
            changed = self.support_surface != support_surface
            self.support_steps[changed] = 0
            self.support_surface = support_surface.copy()
            eligible = clean_support & ((support_surface == 0) | (not self.startup_hold_active))
            self.support_steps = np.where(eligible, self.support_steps + 1, 0)
            touchdowns = np.zeros_like(on_stone, dtype=bool)
            confirmed = self.support_steps == math.ceil(0.040 / dt)
            stable_support = clean_support & (self.support_steps >= math.ceil(0.040 / dt))
            self.foot_unloaded_time = np.where(
                ~stable_support & (not self.settling), self.foot_unloaded_time + dt, 0.0,
            )
            right_front_geom = self.foot_geoms[RIGHT_FRONT]
            right_front_position = self.data.geom_xpos[right_front_geom].copy()
            right_front_position[2] -= self.model.geom_size[right_front_geom, 0]
            self.startup_right_front_violation = bool(self.first_stone_front_support.update(
                torch.from_numpy(support_surface)[None], torch.from_numpy(clean_support)[None],
                torch.from_numpy(stable_support)[None],
                torch.tensor([not self.finished and not self.startup_hold_active]), dt,
                right_front_position=torch.from_numpy(right_front_position)[None],
            ).item())
            for foot, surface in enumerate(support_surface):
                stone = self.stone_indices.get(surface)
                if stone is not None and confirmed[foot]:
                    touchdowns[foot, stone] = True
            if self.fixed_enabled:
                target = EXIT_SURFACE if self.settling else self.left_front_handoff.left_front_target_surface(self.left_stones)
                holding, violation, blocked_landing, _ = self.left_front_handoff.update(
                    torch.from_numpy(support_surface)[None], torch.from_numpy(clean_support)[None], self.handoff_active, dt,
                    traversing=self.handoff_active & (not self.settling), left_front_target=target,
                )
                blocked = blocked_landing.item()
                self.stone_steps = np.where(on_stone, self.stone_steps + 1, 0)
                self._update_fixed_gait(support_surface, clean_support, dt)
                touchdowns = on_stone & self.fixed_gait.correct_landing[0].numpy()[:, None]
                blocked = False
            else:
                touchdowns = on_stone & stable_support[:, None] & (not self.startup_hold_active)
            if self.trace is not None:
                self._update_stance_backstroke(stable_support, shin_load, progress_speed)
                self._update_leg_follow(contacts, support_surface, stable_support, shin_load)
                lf_stones = np.flatnonzero(touchdowns[LEFT_FRONT])
                lf_stone, lf_eligible, lf_covered = "", "", ""
                if lf_stones.size:
                    stone = lf_stones[0]
                    lf_stone = self.stone_names[stone]
                    lf_eligible = int(not blocked)
                    lf_covered = int(not blocked and not self.visited[stone])
                left_front_trace = (int(holding), int(violation), int(blocked), lf_stone, lf_eligible, lf_covered)
            touchdowns[LEFT_FRONT] &= not blocked
            self.visited[:self.count] |= touchdowns.any(axis=0)
            self._record_exit_settle(on_exit, clean_support)
        elif self.trace is not None:
            self._update_leg_follow(contacts, support_surface, np.zeros(len(self.feet), dtype=bool), shin_load)
        if self.trace is not None:
            self._trace_feet(contacts, normal_force, clean_support, shin_load, rr_shin_contact, ground_feet, left_front_trace)

    def _course_points(self, points):
        relative = points - self.platforms[0]
        lateral = np.array((-self.direction[1], self.direction[0]))
        result = relative.copy()
        result[..., 0] = relative[..., :2] @ self.direction + self.model.geom_size[self.entry_id, 0]
        result[..., 1] = relative[..., :2] @ lateral
        result[..., 2] = relative[..., 2] + .20
        return result

    def _fixed_inputs(self):
        sites = np.array([self.data.site_xpos[self.model.site(f"{leg}_foot_site").id] for leg in LEG_NAMES])
        rotations = np.array([self.data.site_xmat[self.model.site(f"{leg}_foot_site").id] for leg in LEG_NAMES]).reshape(4, 3, 3)
        sites += .025 * (rotations[:, :, 2] - np.array((0., 0., 1.)))
        positions = torch.tensor(self._course_points(sites), dtype=torch.float32)[None]
        stones = torch.tensor(self._course_points(self.stones), dtype=torch.float32)[None]
        exit_start = self._course_points(self.platforms[1])[0] - self.model.geom_size[self.exit_id, 0]
        return positions, stones, torch.tensor([exit_start], dtype=torch.float32)

    def _update_fixed_gait(self, surface, support, dt):
        positions, stones, exit_start = self._fixed_inputs()
        self.fixed_gait.update(positions, torch.tensor(surface)[None], torch.tensor(support)[None],
                               torch.tensor([self.count]), stones, exit_start, self.handoff_active & (not self.settling), dt,
                               stone_half_width=self.stone_half_width,
                               right_rear_hip_pitch=torch.tensor([self.data.qpos[self.right_rear_hip_pitch_qpos]]))

    def command(self, requested_speed):
        use_exit_speed = self.six_stone_exit_hold and self.exit_braking_started
        if (self.failed or (self.settling and not use_exit_speed) or requested_speed <= 0
                or (not self.fixed_enabled and self.startup_hold.holding.item())):
            self.command_speed = 0.0
            return 0.0
        if not use_exit_speed:
            self.exit_cruise_mps = float(np.clip(requested_speed, *STEPPING_FORWARD_SPEED_RANGE))
        self.command_speed = self.exit_command_mps if use_exit_speed else self.exit_cruise_mps
        return self.command_speed

    def refresh_observations(self, episode_length_s):
        root = self.data.xpos[self.body_id]
        heading = self.data.xmat[self.body_id].reshape(3, 3)[:, 0]
        yaw = np.arctan2(heading[1], heading[0])
        if self.fixed_enabled:
            positions, stones, exit_start = self._fixed_inputs()
            active = self.handoff_active & (not self.failed and not self.settling and not self.finished)
            self.fixed_gait.initialize(positions, torch.tensor([self.count]), stones, exit_start, active)
        c, s = np.cos(yaw), np.sin(yaw)
        world_to_heading = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))
        stage = (0, 0, 0, 1) if self.settling else (0, 0, 1, 0)
        settle_progress = (self.stable_substeps / math.ceil(EXIT_SETTLE_TIME_S / self.model.opt.timestep)
                           if self.settling else self.exit_visited.mean())
        remaining = np.clip(1 - (self.data.time - self.start_time) / episode_length_s, 0, 1)
        foot_contact = self.effective_support
        self.values = {
            "stone_relative_positions": ((self.stones - root) @ world_to_heading).reshape(-1),
            "active_stone_mask": np.arange(MAX_STONES) < self.count,
            "visited_stone_mask": self.visited,
            "platform_relative_positions": ((self.platforms - root) @ world_to_heading).reshape(-1),
            "stage": stage,
            "strict_ground_check": (1.0,),
            "foot_contact": foot_contact,
            "settle_progress": (settle_progress,),
            "route_direction": self.direction @ world_to_heading[:2, :2],
            "navigation_valid": (1.0,),
            "remaining_time": (remaining,),
        }
        course_yaw = np.arctan2(self.direction[1], self.direction[0])
        self.values["fixed_gait"] = self.fixed_gait.observation(
            torch.tensor([self.count]), torch.tensor(self._course_points(root), dtype=torch.float32)[None],
            torch.tensor([yaw - course_yaw], dtype=torch.float32),
        )[0].numpy()
