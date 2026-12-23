"""Contact-driven foothold schedule shared by training and native replay."""

import math

import torch


FIXED_GAIT_INFO_KEY = "pointleg_fixed_stone_gait"
FIXED_GAIT_OBS_DIM = 18
EXIT = 9
HOLD = -2
LANDING_TOLERANCE = 0.03
SUPPORT_DRIFT_TOLERANCE = 0.03
PLATFORM_MARGIN = 0.055
FIRST_RIGHT_REAR_GAP = 0.17
SWING_TIME = 0.04
MIN_SWING_CLEARANCE = 0.07
LANDING_TIME = 0.08
LANDING_APPROACH_RADIUS = 0.05
LANDING_WAIT_RAMP_TIME = 0.12
PAIR_OVERLAP_TIME = 0.02
EARLY_HIND_CONFIRM_TIME = 0.02
RIGHT_REAR_BACKSWING_RAD = math.radians(15.0)
FOOT_CLEARANCE = 0.05
REAR_GAP_DROP_SCALE = 0.05
REAR_SUPPORT_DEFICIT_SCALE = 0.10
MIN_FIXED_STONES = 2
MAX_FIXED_STONES = 6


def foothold_schedule(count):
    """Return one-based stone destinations in FL, FR, RL, RR order."""
    if not MIN_FIXED_STONES <= count <= MAX_FIXED_STONES:
        raise ValueError("Fixed gait requires two through six stones")
    surfaces = [0] * 4
    phases = []

    def add(destinations):
        row = [HOLD] * 4
        for leg, target in destinations.items():
            target = EXIT if target > count else target
            if surfaces[leg] != EXIT and (target != surfaces[leg] or target == 0):
                row[leg] = target
                surfaces[leg] = target
        if any(value != HOLD for value in row):
            phases.append(tuple(row))

    add({0: 1, 3: 0})
    add({1: 2, 2: 1})
    next_left = 3
    while any(surface != EXIT for surface in surfaces):
        add({0: next_left})
        add({3: next_left - 1})
        add({2: next_left, 1: next_left + 1})
        next_left += 2
    return phases


def _rear_support_edge_x(support_xy, lateral_position):
    """Intersect the three-foot support triangle with a line parallel to the course."""
    next_xy = support_xy.roll(-1, dims=1)
    x, y = support_xy.unbind(dim=-1)
    next_x, next_y = next_xy.unbind(dim=-1)
    line_y = lateral_position.clamp(min=y.amin(dim=1), max=y.amax(dim=1))[:, None]
    dy = next_y - y
    has_lateral_span = dy.abs() > 1e-6
    fraction = (line_y - y) / torch.where(has_lateral_span, dy, 1.0)
    intersection = torch.where(has_lateral_span, x + fraction * (next_x - x), torch.minimum(x, next_x))
    crosses = (line_y >= torch.minimum(y, next_y)) & (line_y <= torch.maximum(y, next_y))
    return intersection.masked_fill(~crosses, torch.inf).amin(dim=1)


class FixedStoneGait:
    """Advance only after designated swings and supported landings complete."""

    def __init__(self, count, device):
        self.device = device
        self.foot_pairs = torch.triu_indices(4, 4, offset=1, device=device)
        schedules = [foothold_schedule(n) for n in range(MIN_FIXED_STONES, MAX_FIXED_STONES + 1)]
        self.lengths = torch.tensor([len(plan) for plan in schedules], device=device)
        maximum = max(map(len, schedules))
        self.plans = torch.full((len(schedules), maximum + 1, 4), HOLD, dtype=torch.long, device=device)
        for index, plan in enumerate(schedules):
            self.plans[index, :len(plan)] = torch.tensor(plan, device=device)
        self.phase = torch.zeros(count, dtype=torch.long, device=device)
        self.ready = torch.zeros(count, dtype=torch.bool, device=device)
        self.done = torch.zeros_like(self.ready)
        self.age = torch.zeros(count, device=device)
        self.stable = torch.zeros(count, 4, device=device)
        self.air = torch.zeros_like(self.stable)
        self.lifted = torch.zeros(count, 4, dtype=torch.bool, device=device)
        self.swing_attempted = torch.zeros_like(self.lifted)
        self.lift_peak = torch.zeros_like(self.stable)
        self.pair_air = torch.zeros(count, device=device)
        self.pair_lifted = torch.zeros_like(self.ready)
        self.opening_left_front_contact = torch.zeros_like(self.ready)
        self.paired_contact = torch.zeros_like(self.lifted)
        self.released = torch.zeros_like(self.lifted)
        self.origin = torch.zeros(count, 4, 3, device=device)
        self.targets = torch.zeros_like(self.origin)
        self.anchor = torch.zeros_like(self.origin)
        self.support_surface = torch.zeros(count, 4, dtype=torch.long, device=device)
        self.best_progress = torch.zeros(count, device=device)
        self.completed = torch.zeros(count, device=device)
        self.violations = torch.zeros(count, device=device)
        self.left_front_rear_transfer_violations = torch.zeros_like(self.violations)
        self.left_front_rear_transfer_lost_support = torch.zeros_like(self.ready)
        self.early_hind_loss_time = torch.zeros(count, 2, device=device)
        self.early_hind_lost_support_this_step = torch.zeros_like(self.ready)
        self.right_rear_ready_for_left_rear = torch.ones_like(self.ready)
        self.left_rear_airborne = torch.zeros_like(self.ready)
        self.left_rear_early_swing_time = torch.zeros_like(self.age)
        self.left_rear_early_swing_this_step = torch.zeros_like(self.ready)
        self.left_rear_early_on_fourth = torch.zeros_like(self.ready)
        self.right_rear_dropped_this_step = torch.zeros_like(self.ready)
        self.left_front_landing_wait = torch.zeros_like(self.age)
        self.left_front_landing_wait_this_step = torch.zeros_like(self.ready)
        self.correct_landing = torch.zeros_like(self.lifted)
        self.pulses = {
            name: torch.zeros(count, device=device)
            for name in ("progress", "complete", "wrong_lift", "early_hind_lift", "left_rear_before_backswing")
        }
        self.costs = {
            name: torch.zeros(count, device=device)
            for name in ("support", "target", "edge", "clearance", "left_rear_gap", "right_rear_gap",
                         "right_rear_exit_balance", "delay", "backward")
        }

    def reset(self, ids):
        for value in (self.phase, self.ready, self.done, self.age, self.stable, self.air, self.lifted, self.swing_attempted,
                      self.lift_peak, self.pair_air, self.pair_lifted, self.opening_left_front_contact, self.paired_contact,
                      self.released, self.origin, self.targets, self.anchor, self.support_surface,
                      self.best_progress, self.completed, self.violations, self.correct_landing,
                      self.left_front_rear_transfer_violations, self.left_front_rear_transfer_lost_support,
                      self.early_hind_loss_time, self.early_hind_lost_support_this_step,
                      self.left_rear_airborne, self.left_rear_early_swing_time, self.left_rear_early_swing_this_step,
                      self.left_rear_early_on_fourth,
                      self.right_rear_dropped_this_step,
                      self.left_front_landing_wait, self.left_front_landing_wait_this_step):
            value[ids] = 0
        self.right_rear_ready_for_left_rear[ids] = True
        for value in (*self.pulses.values(), *self.costs.values()):
            value[ids] = 0

    def clear_control(self, mask):
        for value in (*self.pulses.values(), *self.costs.values()):
            value.masked_fill_(mask, 0)
        self.left_front_rear_transfer_lost_support.masked_fill_(mask, False)
        self.early_hind_lost_support_this_step.masked_fill_(mask, False)
        self.left_rear_early_swing_this_step.masked_fill_(mask, False)
        self.right_rear_dropped_this_step.masked_fill_(mask, False)
        self.left_front_landing_wait_this_step.masked_fill_(mask, False)

    def _schedule_index(self, counts):
        return counts.clamp(MIN_FIXED_STONES, MAX_FIXED_STONES) - MIN_FIXED_STONES

    def destinations(self, counts):
        return self.plans[self._schedule_index(counts), self.phase]

    def swing_mask(self, counts):
        moving = (self.destinations(counts) != HOLD) & self.ready[:, None] & ~self.done[:, None]
        left_front_settled = self.opening_left_front_contact & (self.stable[:, 0] >= LANDING_TIME - 1e-6)
        moving[:, 0] &= ~left_front_settled
        moving &= ~(self.paired_contact & (self.stable >= LANDING_TIME - 1e-6))
        moving[:, 2] &= (self.right_rear_ready_for_left_rear | self.left_rear_airborne) & (self.left_rear_early_swing_time == 0)
        return moving

    def pending_left_rear_penalty(self):
        elapsed = self.left_rear_early_swing_time
        return (elapsed > 0) & (elapsed < EARLY_HIND_CONFIRM_TIME - 1e-6)

    def initialize(self, positions, counts, stones, exit_start, active):
        """Expose the first targets before contact loads have settled."""
        initialize = active & ~self.ready & torch.isfinite(positions).all(dim=(1, 2))
        self.support_surface[initialize] = 0
        self._set_targets(initialize, positions, counts, stones, exit_start)
        self.ready |= initialize

    def _set_targets(self, mask, positions, counts, stones, exit_start):
        destinations = self.destinations(counts)
        self.origin[mask] = positions[mask]
        self.anchor[mask] = positions[mask]
        target = positions.clone()
        for leg in range(4):
            slot = (destinations[:, leg] - 1).clamp(0, stones.shape[1] - 1)
            stone_target = stones[torch.arange(len(counts), device=self.device), slot]
            target[:, leg] = torch.where((destinations[:, leg] > 0)[:, None], stone_target, target[:, leg])
            if leg == 3:
                entry_x = (positions[:, 1, 0] - FIRST_RIGHT_REAR_GAP).clamp(PLATFORM_MARGIN, 0.80 - PLATFORM_MARGIN)
                target[:, leg, 0] = torch.where(destinations[:, leg] == 0, entry_x, target[:, leg, 0])
            leaving = destinations[:, leg] == EXIT
            target[:, leg, 0] = torch.where(leaving, exit_start + (0.15 if leg < 2 else 0.10), target[:, leg, 0])
            target[:, leg, 1] = torch.where(leaving, 0.20 if leg in (0, 2) else -0.20, target[:, leg, 1])
            target[:, leg, 2] = 0.20
        # Choose a separate foothold beside a leg already supporting on the target stone.
        occupied = (destinations[:, :, None] == self.support_surface[:, None, :]) & (destinations[:, None, :] == HOLD)
        occupied &= ((destinations > 0) & (destinations < EXIT))[:, :, None]
        offsets = target.new_tensor(((0, 0, 0), (-.04, -.04, 0), (-.04, .04, 0), (.04, -.04, 0), (.04, .04, 0)))
        candidates = target[:, :, None, :] + offsets
        separation = torch.linalg.vector_norm(candidates[:, :, :, None, :2] - positions[:, None, None, :, :2], dim=-1)
        clearance = separation.masked_fill(~occupied[:, :, None, :], torch.inf).amin(dim=-1)
        choice = clearance.argmax(dim=-1)
        alternate = candidates.gather(2, choice[:, :, None, None].expand(-1, -1, 1, 3)).squeeze(2)
        shared = occupied.any(dim=-1) & (clearance[:, :, 0] < FOOT_CLEARANCE)
        target = torch.where(shared[:, :, None], alternate, target)
        self.targets[mask] = target[mask]
        self.age[mask] = 0
        self.air[mask] = 0
        self.lifted[mask] = False
        self.swing_attempted[mask] = False
        self.lift_peak[mask] = 0
        self.pair_air[mask] = 0
        self.pair_lifted[mask] = False
        self.opening_left_front_contact[mask] = False
        self.paired_contact[mask] = False
        self.released[mask] = False
        self.early_hind_loss_time[mask] = 0.0
        self.stable[mask] = 0
        self.best_progress[mask] = 0
        self.left_front_landing_wait[mask] = 0

    def update(self, positions, surface, support, counts, stones, exit_start, active, dt, *,
               stone_half_width=0.10, center_of_mass_xy=None, right_rear_hip_pitch=None,
               first_ground_failure=None):
        finite = torch.isfinite(positions).all(dim=(1, 2))
        active = active & finite & ~self.done
        positions = torch.nan_to_num(positions, nan=0.0, posinf=0.0, neginf=0.0)
        self.correct_landing.zero_()
        self.initialize(positions, counts, stones, exit_start, active)
        self.stable = torch.where(support, self.stable + dt, 0.0)
        live = active & self.ready
        destinations = self.destinations(counts)
        moving = destinations != HOLD
        holding = ~moving
        self.age += live * dt
        hold_displacement = torch.linalg.vector_norm(positions[..., :2] - self.anchor[..., :2], dim=-1)
        hold_ok = support & (surface == self.support_surface) & (hold_displacement <= SUPPORT_DRIFT_TOLERANCE)
        all_hold = (hold_ok | moving).all(dim=1)
        foot_distance = torch.linalg.vector_norm(positions[:, self.foot_pairs[0]] - positions[:, self.foot_pairs[1]], dim=-1)
        clear_feet = foot_distance.amin(dim=1) >= FOOT_CLEARANCE - 1e-6
        unauthorized = holding & ~hold_ok & live[:, None]
        events = unauthorized & ~self.released
        self.released = unauthorized
        event_count = events.sum(dim=1).float()
        self.pulses["wrong_lift"] += event_count
        self.violations += event_count
        self.costs["support"] += (unauthorized.sum(dim=1) / holding.sum(dim=1).clamp_min(1)) * dt
        rear_transfer = moving[:, 3] & holding[:, :3].all(dim=1)
        front_solo = moving[:, 0] & holding[:, 1:].all(dim=1)
        self.left_front_rear_transfer_lost_support |= rear_transfer & unauthorized[:, 0]
        self.left_front_rear_transfer_violations += rear_transfer & events[:, 0]
        # Hold both rear feet through the left-front swing and the left rear through the right-rear swing.
        hind_must_hold = torch.stack((front_solo | rear_transfer, front_solo), dim=1)
        early_hind_loss = hind_must_hold & unauthorized[:, 2:]
        self.early_hind_lost_support_this_step |= early_hind_loss.any(dim=1)
        previous_loss_time = self.early_hind_loss_time
        self.early_hind_loss_time = torch.where(early_hind_loss, previous_loss_time + dt, 0.0)
        confirm_at = EARLY_HIND_CONFIRM_TIME - 1e-6
        early_hind_event = (previous_loss_time < confirm_at) & (self.early_hind_loss_time >= confirm_at)
        self.pulses["early_hind_lift"] += early_hind_event.sum(dim=1)
        self.right_rear_ready_for_left_rear.copy_(hold_ok[:, 3])
        if right_rear_hip_pitch is not None:
            self.right_rear_ready_for_left_rear &= right_rear_hip_pitch >= RIGHT_REAR_BACKSWING_RAD
        # The opening right-front/left-rear pair precedes the right rear's first stone touchdown.
        self.right_rear_ready_for_left_rear |= self.support_surface[:, 3] == 0
        check_handoff = live
        if first_ground_failure is not None:
            check_handoff = live | (first_ground_failure & self.ready & finite & ~self.done)
        left_rear_airborne = check_handoff & (surface[:, 2] < 0)
        left_rear_departing = left_rear_airborne & ~self.left_rear_airborne
        early_departure = left_rear_departing & moving[:, 2] & ~self.right_rear_ready_for_left_rear
        left_rear_on_source = hold_ok[:, 2]
        left_rear_lost_support = rear_transfer & ~left_rear_on_source
        previous_time = self.left_rear_early_swing_time
        premature_left_rear = check_handoff & ~left_rear_on_source & ((previous_time > 0) | early_departure | left_rear_lost_support)
        next_time = torch.where(premature_left_rear, previous_time + dt, 0.0)
        self.left_rear_early_swing_time = torch.where(check_handoff, next_time, previous_time)
        self.left_rear_airborne = left_rear_airborne
        self.left_rear_early_swing_this_step |= premature_left_rear
        confirmed_early = (previous_time < confirm_at) & (self.left_rear_early_swing_time >= confirm_at)
        self.pulses["left_rear_before_backswing"] += confirmed_early
        self.left_rear_early_on_fourth |= confirmed_early & rear_transfer & (self.phase == 3)
        distance = torch.linalg.vector_norm(positions[..., :2] - self.targets[..., :2], dim=-1)
        edge_distance = torch.minimum(torch.minimum(positions[..., 0], 0.80 - positions[..., 0]), 0.40 - positions[..., 1].abs())
        right_rear_source = self.support_surface[:, 3]
        right_rear_exit = (right_rear_source > 0) & (right_rear_source < EXIT) & (destinations[:, 3] == EXIT)
        source_index = (right_rear_source - 1).clamp(0, stones.shape[1] - 1)
        source_stone = stones.gather(1, source_index[:, None, None].expand(-1, 1, 3))
        source_offset = (positions[:, 3:4, :2] - source_stone[..., :2]).abs().amax(dim=-1)
        over_source = (source_offset <= stone_half_width).squeeze(1)
        rear_x, rear_y = positions[:, 3, :2].unbind(dim=-1)
        over_exit = (rear_x >= exit_start) & (rear_x <= exit_start + 0.80) & (rear_y.abs() <= 0.40)
        right_rear_gap = ~over_source & ~over_exit
        right_rear_depth = ((0.20 - positions[:, 3, 2]) / REAR_GAP_DROP_SCALE).clamp(0.0, 1.0)
        right_rear_drop = live & right_rear_exit & right_rear_gap & (right_rear_depth > 0)
        self.right_rear_dropped_this_step |= right_rear_drop
        self.costs["right_rear_gap"] += right_rear_depth * right_rear_drop * dt
        if center_of_mass_xy is not None:
            com_x, com_y = center_of_mass_xy.unbind(dim=-1)
            support_edge = _rear_support_edge_x(positions[:, :3, :2], com_y)
            balance_cost = ((support_edge - com_x) / REAR_SUPPORT_DEFICIT_SCALE).clamp(0.0, 1.0)
            ready_for_transfer = rear_transfer & right_rear_exit & all_hold & live & torch.isfinite(center_of_mass_xy).all(dim=1)
            self.costs["right_rear_exit_balance"] += torch.where(ready_for_transfer, balance_cost, 0.0) * dt
        accurate = (distance <= LANDING_TOLERANCE) & (surface == destinations)
        accurate &= (destinations != 0) | (edge_distance >= PLATFORM_MARGIN - 1e-6)
        front_planted = front_solo & self.lifted[:, 0] & accurate[:, 0] & support[:, 0]
        opening_front_supported = live & (self.phase == 0) & accurate[:, 0] & support[:, 0]
        opening_front_released = self.opening_left_front_contact & ~opening_front_supported & live
        # Preserve a valid opening touchdown while the left front stays on its target.
        opening_touchdown = opening_front_supported & self.pair_lifted & self.lifted[:, 0] & all_hold & clear_feet
        self.opening_left_front_contact = (self.opening_left_front_contact | opening_touchdown) & opening_front_supported
        paired_phase = live & (self.phase > 0) & (moving.sum(dim=1) > 1)
        valid_pair_contact = moving & accurate & support & (all_hold & clear_feet & paired_phase)[:, None]
        pair_touchdown = valid_pair_contact & self.lifted & self.pair_lifted[:, None]
        paired_contact_lost = self.paired_contact & ~valid_pair_contact
        self.paired_contact = (self.paired_contact | pair_touchdown) & valid_pair_contact
        airborne = (surface < 0) & moving & live[:, None]
        # Track airborne duration and paired overlap within the current supported swing.
        new_flight = airborne & (self.air == 0)
        invalid_landing = (surface >= 0) & ~accurate
        support_interrupted = (~all_hold[:, None]).expand_as(moving).clone()
        # A front foot that has already touched down can wait for the other feet to recover.
        support_interrupted[:, 0] &= ~front_planted
        invalid_swing = moving & live[:, None] & (new_flight | invalid_landing | support_interrupted | ~clear_feet[:, None])
        invalid_swing &= ~self.paired_contact
        invalid_swing |= paired_contact_lost
        invalid_swing[:, 0] &= ~self.opening_left_front_contact
        invalid_swing[:, 0] |= opening_front_released
        invalid_swing[:, 2] |= premature_left_rear
        self.lifted.masked_fill_(invalid_swing, False)
        self.lift_peak.masked_fill_(invalid_swing, 0)
        self.pair_lifted.masked_fill_(invalid_swing.any(dim=1), False)
        legal_airborne = airborne & (all_hold & clear_feet)[:, None]
        legal_airborne[:, 2] &= ~premature_left_rear
        self.air = torch.where(legal_airborne, self.air + dt, 0.0)
        self.lift_peak = torch.maximum(self.lift_peak, torch.where(legal_airborne, positions[..., 2] - 0.20, 0.0))
        self.lifted |= self.air >= SWING_TIME - 1e-6
        self.swing_attempted |= self.lifted
        overlapping = (legal_airborne | holding).all(dim=1) & live
        self.pair_air = torch.where(overlapping, self.pair_air + dt, 0.0)
        self.pair_lifted |= self.pair_air >= PAIR_OVERLAP_TIME - 1e-6
        coordinated = ((moving.sum(dim=1) == 1) | self.pair_lifted)[:, None].expand_as(moving).clone()
        retry_ready = (self.paired_contact & (self.stable >= LANDING_TIME - 1e-6)).any(dim=1)
        coordinated |= retry_ready[:, None] | self.paired_contact
        coordinated[:, 0] |= self.opening_left_front_contact
        coordinated[:, 3] |= self.opening_left_front_contact & (self.stable[:, 0] >= LANDING_TIME - 1e-6)
        initial_distance = torch.linalg.vector_norm(self.origin[..., :2] - self.targets[..., :2], dim=-1).clamp_min(0.025)
        progress = (1.0 - distance / initial_distance).clamp(0.0, 1.0)
        moving_count = moving.sum(dim=1).clamp_min(1)
        lift_fraction = (self.lift_peak / MIN_SWING_CLEARANCE).clamp(0.0, 1.0)
        goal_delta = self.targets[..., :2] - self.origin[..., :2]
        goal_distance = torch.linalg.vector_norm(goal_delta, dim=-1).clamp_min(0.025)
        toward_goal = ((positions[..., :2] - self.origin[..., :2]) * goal_delta).sum(dim=-1) / goal_distance
        lift_direction = (toward_goal / 0.02).clamp(0.0, 1.0)

        landed = moving & support & accurate & self.lifted & coordinated & (all_hold & clear_feet & live)[:, None]
        keep_stable = ~live[:, None] | landed | (holding & hold_ok)
        self.stable = torch.where(keep_stable, self.stable, 0.0)
        confirmed = landed & (self.stable >= LANDING_TIME - 1e-6)
        self.correct_landing.copy_(confirmed)
        approach_share = torch.where(front_solo, 0.50, 0.75)
        foot_progress = 0.25 * lift_fraction * lift_direction + approach_share[:, None] * progress * self.lifted
        # Reserve half of the right-rear exit progress budget for sustained touchdown.
        right_rear_progress = (0.25 * lift_fraction[:, 3] * lift_direction[:, 3]
                               + 0.25 * progress[:, 3] * self.lifted[:, 3] + 0.50 * confirmed[:, 3])
        right_rear_progress = right_rear_progress.masked_fill(right_rear_drop, 0.0)
        foot_progress[:, 3] = torch.where(right_rear_exit, right_rear_progress, foot_progress[:, 3])
        score = (foot_progress * moving).sum(dim=1) / moving_count + 0.25 * (front_solo & confirmed[:, 0])
        score = torch.where(live & all_hold & clear_feet, score, 0.0)
        improvement = (score - self.best_progress).clamp_min(0.0)
        self.pulses["progress"] += improvement
        self.best_progress = torch.maximum(self.best_progress, score)

        front_near_unloaded = (live & front_solo & self.swing_attempted[:, 0]
                               & (distance[:, 0] <= LANDING_APPROACH_RADIUS) & ~(support & accurate)[:, 0])
        self.left_front_landing_wait = torch.where(front_near_unloaded, self.left_front_landing_wait + dt, 0.0)
        self.left_front_landing_wait_this_step |= front_near_unloaded
        complete = live & all_hold & (confirmed | holding).all(dim=1) & (self.stable >= LANDING_TIME - 1e-6).all(dim=1)
        self.pulses["complete"] += complete.float()
        self.completed += complete.float()
        self.support_surface = torch.where(complete[:, None] & moving, destinations, self.support_surface)

        loaded_error = moving & support & ~accurate & self.swing_attempted
        target_cost = torch.maximum((distance / 0.10).square().clamp_max(1.0), (surface != destinations).float())
        self.costs["target"] += (target_cost * loaded_error).sum(dim=1) / moving_count * live * dt
        platform = surface == 0
        edge_cost = ((PLATFORM_MARGIN - edge_distance) / PLATFORM_MARGIN).clamp(0.0, 1.0).square()
        self.costs["edge"] += (edge_cost * platform * support).amax(dim=1) * live * dt
        desired = MIN_SWING_CLEARANCE * torch.sin(math.pi * progress)
        slots = (destinations - 1).clamp(0, stones.shape[1] - 1)
        stone_near_edge = stones[..., 0].gather(1, slots) - stone_half_width
        near_edge = torch.where(destinations == EXIT, exit_start[:, None], stone_near_edge)
        crossing = (destinations > 0) & (self.origin[..., 0] < near_edge)
        # Keep clearance through the face so the foot can pass over the leading edge.
        edge_distance_x = (positions[..., 0] - near_edge).abs()
        edge_clearance = 0.04 * ((0.12 - edge_distance_x) / 0.09).clamp(0.0, 1.0)
        desired = torch.maximum(desired, edge_clearance * crossing)
        clearance = positions[..., 2] - 0.20
        clearance_cost = ((desired - clearance).clamp_min(0) / MIN_SWING_CLEARANCE).square().clamp_max(1)
        self.costs["clearance"] += (clearance_cost * airborne).sum(dim=1) / moving_count * dt

        # Keep the left rear foot above the gap until it reaches its next support.
        left_rear_surfaces = torch.stack((self.support_surface[:, 2], destinations[:, 2]), dim=1)
        on_stone_id = (left_rear_surfaces > 0) & (left_rear_surfaces < EXIT)
        stone_transfer = on_stone_id.all(dim=1)
        short_course_exit = (counts == 2) & (left_rear_surfaces[:, 0] == 1) & (destinations[:, 2] == EXIT)
        left_rear_slots = (left_rear_surfaces - 1).clamp(0, stones.shape[1] - 1)
        left_rear_stones = stones.gather(1, left_rear_slots[..., None].expand(-1, -1, 3))
        stone_offset = (positions[:, 2:3, :2] - left_rear_stones[..., :2]).abs().amax(dim=-1)
        over_stone = ((stone_offset <= stone_half_width) & on_stone_id).any(dim=1)
        left_rear_x, left_rear_y, left_rear_z = positions[:, 2].unbind(dim=-1)
        over_exit = short_course_exit & (left_rear_x >= exit_start) & (left_rear_x <= exit_start + 0.80)
        over_exit &= left_rear_y.abs() <= 0.40
        depth = ((0.20 - left_rear_z) / REAR_GAP_DROP_SCALE).clamp(0.0, 1.0)
        left_rear_gap = (stone_transfer | short_course_exit) & ~over_stone & ~over_exit
        self.costs["left_rear_gap"] += depth * left_rear_gap * live * dt

        rear_limit = torch.minimum(self.origin[..., 0], self.targets[..., 0]) - 0.01
        backward_cost = ((rear_limit - positions[..., 0]).clamp_min(0.0) / 0.05).square().clamp_max(1.0)
        self.costs["backward"] += (backward_cost * airborne).sum(dim=1) / moving_count * dt
        missing_swing = (moving & ~self.lifted).sum(dim=1) / moving_count
        missing_pair = 0.5 * ((moving_count > 1) & ~self.pair_lifted).float()
        waiting = torch.maximum(missing_swing, missing_pair) * ((self.age - 0.30) / 0.30).clamp(0, 1)
        overdue = ((self.age - 2.0) / 2.0).clamp(0, 1)
        landing_overdue = ((self.left_front_landing_wait - LANDING_TIME) / LANDING_WAIT_RAMP_TIME).clamp(0, 1)
        self.costs["delay"] += torch.maximum(torch.maximum(waiting, overdue), landing_overdue) * live * dt
        self.phase += complete.long()
        lengths = self.lengths[self._schedule_index(counts)]
        self.done |= self.phase >= lengths
        self._set_targets(complete & ~self.done, positions, counts, stones, exit_start)
        return complete

    def observation(self, counts, root_local, heading):
        delta = self.targets - root_local[:, None, :]
        c, s = torch.cos(heading)[:, None], torch.sin(heading)[:, None]
        relative = torch.stack((c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1], delta[..., 2]), dim=-1)
        relative = torch.where(self.ready[:, None, None], relative, 0.0)
        moving = self.swing_mask(counts)
        phase = self.phase.float() / self.lengths[self._schedule_index(counts)]
        return torch.cat((relative.flatten(1), moving.float(), phase[:, None], self.age.clamp_max(4)[:, None] / 4), dim=1)
