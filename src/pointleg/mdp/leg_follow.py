"""Per-leg forward landing credits shared by training and native replay."""

import math

import torch

from ..robot_cfg import LEG_NAMES
from ..terrains.stepping_stones import MAX_STONES


FOLLOW_AIR_TIME_S = 0.020
FOLLOW_ENTRY_DISTANCE_M = 0.10
FOLLOW_STONE_DISTANCE_M = 0.05
FOLLOW_BODY_PROGRESS_M = 0.01
FOLLOW_REASONS = (
    "none", "swing", "not_forward_surface", "short_step", "entry_unavailable",
    "startup_blocked", "waiting_body", "waiting_support", "paid", "exit_reward_separate",
    "candidate_expired", "inactive",
)
FOLLOW_KINDS = ("none", "entry_prep", "stone", "exit")
FOLLOW_TRACE_SUFFIXES = (
    "takeoff_s", "landing_s", "source_surface", "target_surface", "kind", "reason",
    "paid", "entry_count", "step_count",
)
LEG_FOLLOW_TRACE_FIELDS = tuple(
    f"follow_{leg}_{suffix}" for leg in LEG_NAMES for suffix in FOLLOW_TRACE_SUFFIXES
)


class LegFollowTracker:
    """Credit real forward swings independently, with delayed body-follow settlement."""

    _float_fields = (
        "last_ground_x", "swing_x", "frontier_x", "last_paid_body_progress",
        "takeoff_s", "landing_s",
    )
    _int_fields = (
        "air_substeps", "last_surface", "swing_source", "frontier_surface",
        "pending_kind", "pending_surface", "source_surface", "target_surface",
        "kind", "reason", "entry_count", "step_count",
    )
    _bool_fields = ("air_invalid", "swing_active", "swing_invalid", "left_entry", "paid")

    def __init__(self, num_envs, device):
        shape = (num_envs, len(LEG_NAMES))
        for name in self._float_fields:
            setattr(self, name, torch.zeros(shape, device=device))
        for name in self._int_fields:
            setattr(self, name, torch.zeros(shape, dtype=torch.long, device=device))
        for name in self._bool_fields:
            setattr(self, name, torch.zeros(shape, dtype=torch.bool, device=device))
        self.elapsed_s = torch.zeros(num_envs, device=device)
        self.reset()

    def reset(self, env_ids=None, *, foot_x=None):
        ids = slice(None) if env_ids is None else env_ids
        for name in self._float_fields + self._int_fields + self._bool_fields:
            getattr(self, name)[ids] = 0
        self.elapsed_s[ids] = 0.0
        self.landing_s[ids] = -1.0
        self.target_surface[ids] = -1
        self.pending_surface[ids] = -1
        if foot_x is not None:
            self.last_ground_x[ids] = foot_x
            self.swing_x[ids] = foot_x
            self.frontier_x[ids] = foot_x

    def update(
        self, foot_x, contact_found, surface, confirmed_support, body_progress,
        traversing, shin_borrowing, allowed, physics_dt, *, air_time_s=FOLLOW_AIR_TIME_S,
        entry_distance_m=FOLLOW_ENTRY_DISTANCE_M, stone_distance_m=FOLLOW_STONE_DISTANCE_M,
        body_progress_m=FOLLOW_BODY_PROGRESS_M,
    ):
        self.elapsed_s.add_(physics_dt)
        self.paid.zero_()
        active = traversing[:, None]
        confirmed_support = confirmed_support & contact_found & (surface >= 0)
        finite = torch.isfinite(foot_x)
        airborne = active & ~contact_found & finite
        first_air = airborne & (self.air_substeps == 0)
        self.air_invalid.copy_(torch.where(first_air, ~allowed, self.air_invalid | (airborne & ~allowed)))
        self.air_substeps.add_(1).masked_fill_(~airborne, 0)
        new_swing = (airborne & (self.air_substeps >= math.ceil(air_time_s / physics_dt))
                     & ~self.swing_active)
        self.swing_x.copy_(torch.where(first_air & ~self.swing_active, self.last_ground_x, self.swing_x))
        self.swing_source.copy_(torch.where(first_air & ~self.swing_active, self.last_surface, self.swing_source))
        self.takeoff_s.copy_(torch.where(first_air & ~self.swing_active, self.elapsed_s[:, None], self.takeoff_s))
        self.swing_active |= new_swing
        self.swing_invalid.copy_(torch.where(new_swing, self.air_invalid, self.swing_invalid))
        self.swing_invalid |= self.swing_active & ~allowed

        expired = ((new_swing | (confirmed_support & (surface != self.pending_surface)))
                   & (self.pending_kind > 0))
        self.pending_kind.masked_fill_(expired | ~active, 0)
        self.reason.masked_fill_(expired, 10)
        self.reason.masked_fill_(new_swing, 1)
        self.landing_s.masked_fill_(new_swing, -1.0)
        self.target_surface.masked_fill_(new_swing, -1)
        self.kind.masked_fill_(new_swing, 0)
        self.source_surface.copy_(torch.where(new_swing, self.swing_source, self.source_surface))

        landed = self.swing_active & confirmed_support & active & finite
        delta = foot_x - self.swing_x
        entry = (surface == 0) & (self.swing_source == 0)
        entry_available = ~self.left_entry & (self.entry_count == 0)
        stone = ((surface > self.swing_source) & (surface > self.frontier_surface)
                 & (surface > 0) & (surface < MAX_STONES + 1))
        entry_step = entry & entry_available & (delta >= entry_distance_m - 1.0e-6)
        stone_step = (stone & (delta >= stone_distance_m - 1.0e-6)
                      & (foot_x >= self.frontier_x + stone_distance_m - 1.0e-6))
        legal = allowed & ~self.swing_invalid
        candidate = landed & legal & (entry_step | stone_step)
        candidate_kind = torch.where(entry_step, 1, 2)
        self.pending_kind.copy_(torch.where(candidate, candidate_kind, self.pending_kind))
        self.pending_surface.copy_(torch.where(candidate, surface, self.pending_surface))
        self.frontier_surface.copy_(torch.where(candidate & stone_step, surface, self.frontier_surface))
        self.frontier_x.copy_(torch.where(candidate, torch.maximum(self.frontier_x, foot_x), self.frontier_x))

        self.target_surface.copy_(torch.where(landed, surface, self.target_surface))
        self.landing_s.copy_(torch.where(landed, self.elapsed_s[:, None], self.landing_s))
        landing_kind = torch.where(surface == MAX_STONES + 1, 3, torch.where(surface == 0, 1, 2))
        self.kind.copy_(torch.where(landed, landing_kind, self.kind))
        landing_reason = torch.full_like(surface, 2)
        landing_reason.masked_fill_(entry & ~entry_available, 4)
        landing_reason.masked_fill_((entry & entry_available & ~entry_step) | (stone & ~stone_step), 3)
        landing_reason.masked_fill_(surface == MAX_STONES + 1, 9)
        landing_reason.masked_fill_(~legal, 5)
        landing_reason.masked_fill_(candidate, 6)
        self.reason.copy_(torch.where(landed, landing_reason, self.reason))
        self.swing_active &= ~landed
        self.left_entry |= confirmed_support & (surface > 0) & active
        self.last_surface.copy_(torch.where(confirmed_support & active, surface, self.last_surface))
        self.frontier_surface.copy_(torch.where(
            confirmed_support & active, torch.maximum(self.frontier_surface, surface), self.frontier_surface,
        ))
        self.frontier_x.copy_(torch.where(
            confirmed_support & active & finite, torch.maximum(self.frontier_x, foot_x), self.frontier_x,
        ))
        self.last_ground_x.copy_(torch.where(contact_found & finite & active, foot_x, self.last_ground_x))

        pending = self.pending_kind > 0
        body_ready = (torch.isfinite(body_progress)[:, None]
                      & (body_progress[:, None] >= self.last_paid_body_progress + body_progress_m - 1.0e-6))
        safe = ((confirmed_support.sum(dim=1) >= 2) & ~shin_borrowing & traversing)[:, None]
        self.reason.masked_fill_(pending & ~body_ready, 6)
        self.reason.masked_fill_(pending & body_ready & ~(safe & confirmed_support), 7)
        self.paid.copy_(pending & body_ready & safe & confirmed_support & allowed
                        & (surface == self.pending_surface))
        self.entry_count += (self.paid & (self.pending_kind == 1)).long()
        self.step_count += (self.paid & (self.pending_kind == 2)).long()
        self.last_paid_body_progress.copy_(torch.where(self.paid, body_progress[:, None], self.last_paid_body_progress))
        self.pending_kind.masked_fill_(self.paid, 0)
        self.reason.masked_fill_(self.paid, 8)
        self.reason.masked_fill_(~active, 11)
        self.swing_active &= active
        return self.paid

    def trace_values(self, env_id=0):
        values = []
        for leg in range(len(LEG_NAMES)):
            values.extend((
                float(self.takeoff_s[env_id, leg]), float(self.landing_s[env_id, leg]),
                int(self.source_surface[env_id, leg]), int(self.target_surface[env_id, leg]),
                FOLLOW_KINDS[int(self.kind[env_id, leg])], FOLLOW_REASONS[int(self.reason[env_id, leg])],
                int(self.paid[env_id, leg]), int(self.entry_count[env_id, leg]), int(self.step_count[env_id, leg]),
            ))
        return tuple(values)
