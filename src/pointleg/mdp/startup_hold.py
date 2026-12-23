"""Initial four-foot support phase shared by training and replay."""

import math

import torch


STARTUP_HOLD_S = 0.50
STARTUP_CONTACT_GRACE_S = 0.05
STARTUP_HOLD_MAX_XY_M = 0.02
STARTUP_HOLD_MAX_UP_M = 0.01


class StartupFourFootHold:
    """Penalize unloading or moving a foot during the initial support phase."""

    def __init__(self, num_envs, device):
        self.steps = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.holding = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.hold_time_s = torch.zeros(num_envs, device=device)
        self.support_time_s = torch.zeros(num_envs, device=device)
        self.anchor = torch.zeros(num_envs, 4, 3, device=device)
        self.ready = torch.zeros(num_envs, 4, dtype=torch.bool, device=device)
        self.latched = torch.zeros_like(self.ready)
        self.violation = torch.zeros_like(self.ready)
        self.early_event = torch.zeros_like(self.ready)
        self.recovery_steps = torch.zeros(num_envs, 4, dtype=torch.long, device=device)
        self.early_steps = torch.zeros_like(self.recovery_steps)
        self.violation_time_s = torch.zeros(num_envs, 4, device=device)
        self.completed = torch.zeros_like(self.holding)
        self.position_cost = torch.zeros_like(self.hold_time_s)
        self.all_ready = torch.zeros_like(self.holding)

    def reset(self, env_ids=None, *, foot_positions=None):
        ids = slice(None) if env_ids is None else env_ids
        for value in (self.steps, self.hold_time_s, self.support_time_s, self.ready, self.latched,
                      self.violation, self.early_event, self.recovery_steps, self.early_steps,
                      self.violation_time_s, self.completed, self.position_cost, self.all_ready):
            value[ids] = 0
        self.holding[ids] = True
        self.anchor[ids] = 0.0 if foot_positions is None else foot_positions

    def update(
        self, foot_positions, surface, effective_support, active, physics_dt, *, hold_s=STARTUP_HOLD_S,
        contact_grace_s=STARTUP_CONTACT_GRACE_S, max_xy_m=STARTUP_HOLD_MAX_XY_M,
        max_up_m=STARTUP_HOLD_MAX_UP_M,
    ):
        hold_steps = math.ceil(hold_s / physics_dt - 1.0e-9)
        age_s = self.steps.float() * physics_dt
        window = (self.steps < hold_steps) & active
        displacement = foot_positions - self.anchor
        moved = torch.isfinite(displacement).all(dim=-1) & (
            (torch.linalg.vector_norm(displacement[..., :2], dim=-1) > max_xy_m)
            | (displacement[..., 2] > max_up_m)
        )
        entry_support = effective_support & (surface == 0)
        self.ready |= window[:, None] & (entry_support | moved | (age_s[:, None] >= contact_grace_s - 1.0e-6))
        compliant = entry_support & ~moved
        self.all_ready.copy_(compliant.all(dim=1))
        distance_sq = displacement.square().sum(dim=-1)
        self.position_cost.copy_((distance_sq / (distance_sq + 0.05 ** 2)).mean(dim=1).nan_to_num(1.0))
        end = window & (self.steps == hold_steps - 1)
        self.violation.copy_(window[:, None] & self.ready & ~compliant)
        self.early_event.copy_(self.violation & ~self.latched)
        self.early_steps += self.early_event.long()
        self.latched |= self.early_event
        recovery_steps = math.ceil(0.040 / physics_dt)
        self.recovery_steps.add_(1).clamp_max_(recovery_steps).masked_fill_(~compliant, 0)
        self.latched.masked_fill_(self.recovery_steps >= recovery_steps, False)
        self.violation_time_s += self.violation.float() * physics_dt
        self.hold_time_s += window.float() * physics_dt
        self.support_time_s += (window & compliant.all(dim=1)).float() * physics_dt
        self.completed |= end & self.all_ready & (self.support_time_s >= hold_s - contact_grace_s - 1e-6) & ~self.early_steps.any(dim=1)
        self.steps.add_(1).clamp_max_(hold_steps)
        self.holding.copy_(self.steps < hold_steps)
        return window

