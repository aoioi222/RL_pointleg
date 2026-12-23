"""Physical-substep swing speed costs and episode diagnostics for stepping stones."""
from __future__ import annotations

import torch

from ..robot_cfg import ESTIMATED_NO_LOAD_SPEED_RAD_S, LEG_NAMES

# Fixed front-leg P95 references from model_48299.pt on the six-stone course.
# Order: hip abduction, hip pitch, knee, then the foot sphere center speed.
JOINT_SWING_REFERENCE_RADPS = (2.269962082582699, 6.288175794322793, 6.722887318871153)
FOOT_SWING_REFERENCE_MPS = 2.2160933682932313
JOINT_TYPES = ("hip_abduction", "hip_pitch", "knee")


def overspeed_cost(speed, reference):
    """A 10% deadband followed by a quadratic ramp to 150% of reference."""
    return ((speed.abs() / reference - 1.1) / 0.4).clamp(0.0, 1.0).square()


class SwingSpeedTracker:
    def __init__(self, num_envs, device):
        self.joint_reference = torch.tensor(JOINT_SWING_REFERENCE_RADPS, device=device)
        shape = (num_envs, len(LEG_NAMES))
        self.joint_cost_time = torch.zeros(num_envs, device=device)
        self.foot_cost_time = torch.zeros_like(self.joint_cost_time)
        self.peak_joint = torch.zeros(*shape, 3, device=device)
        self.peak_foot = torch.zeros(shape, device=device)
        self.air_time = torch.zeros_like(self.peak_foot)
        self.duration_sum = torch.zeros_like(self.peak_foot)
        self.completed_count = torch.zeros_like(self.peak_foot)
        self.origin = torch.full(shape, -1, dtype=torch.long, device=device)
        self.above_noload_s = torch.zeros_like(self.joint_cost_time)
        self.above_noload_drive_s = torch.zeros_like(self.joint_cost_time)
        self.above_noload_brake_s = torch.zeros_like(self.joint_cost_time)
        self.previous_velocity = torch.zeros_like(self.peak_joint)
        self.previous_valid = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def reset(self, ids):
        for value in (self.joint_cost_time, self.foot_cost_time, self.peak_joint, self.peak_foot,
                      self.air_time, self.duration_sum, self.completed_count, self.above_noload_s,
                      self.above_noload_drive_s, self.above_noload_brake_s, self.previous_velocity,
                      self.previous_valid):
            value[ids] = 0
        self.origin[ids] = -1

    def begin_control_step(self, mask):
        self.joint_cost_time.masked_fill_(mask, 0.0)
        self.foot_cost_time.masked_fill_(mask, 0.0)

    def update(self, joint_velocity, foot_velocity, torque, supported, found, surface,
               confirmed, moving, active, dt):
        valid_joint = torch.isfinite(joint_velocity)
        valid_foot = torch.isfinite(foot_velocity).all(dim=-1)
        velocity = torch.where(valid_joint, joint_velocity, 0.0)
        speed = velocity.abs()
        foot_speed = torch.linalg.vector_norm(torch.where(valid_foot[..., None], foot_velocity, 0.0), dim=-1)
        unloaded = moving[:, None] & ~supported
        joint_cost = overspeed_cost(speed, self.joint_reference).amax(dim=-1)
        foot_cost = overspeed_cost(foot_speed, FOOT_SWING_REFERENCE_MPS)
        self.joint_cost_time += (joint_cost * unloaded).sum(dim=1) * dt
        self.foot_cost_time += (foot_cost * unloaded).sum(dim=1) * dt
        self.peak_joint.copy_(torch.maximum(self.peak_joint, speed * unloaded[..., None]))
        self.peak_foot.copy_(torch.maximum(self.peak_foot, foot_speed * unloaded))

        # Count completed forward swings only after the same effective support confirmation
        # used by coverage. Transient contact does not create an additional landing.
        self.origin.masked_fill_(~moving[:, None], -1)
        self.air_time.masked_fill_(~moving[:, None], 0.0)
        flying = unloaded & ~found & (self.origin >= 0)
        self.air_time += flying * dt
        landed = moving[:, None] & confirmed
        completed = landed & (surface > self.origin) & (self.origin >= 0) & (self.air_time >= 0.020 - 1e-7)
        self.duration_sum += torch.where(completed, self.air_time, 0.0)
        self.completed_count += completed.float()
        self.air_time.masked_fill_(landed, 0.0)
        self.origin.copy_(torch.where(landed, surface, self.origin))

        # MuJoCo computes actuator forces before integrating the current substep.
        # Pair the force with the previous sampled velocity for the power sign.
        over = valid_joint & (speed > ESTIMATED_NO_LOAD_SPEED_RAD_S) & active[:, None, None]
        self.above_noload_s += over.any(dim=(1, 2)) * dt
        motor_over = (self.previous_velocity.abs() > ESTIMATED_NO_LOAD_SPEED_RAD_S
                      ) & self.previous_valid[:, None, None] & active[:, None, None]
        power = torque * self.previous_velocity
        self.above_noload_drive_s += (motor_over & torch.isfinite(power) & (power > 0)).any(dim=(1, 2)) * dt
        self.above_noload_brake_s += (motor_over & torch.isfinite(power) & (power < 0)).any(dim=(1, 2)) * dt
        self.previous_velocity.copy_(velocity)
        self.previous_valid.copy_(active)

    def metric(self, key):
        if key == "motor_above_noload_s":
            return self.above_noload_s
        if key == "motor_above_noload_drive_s":
            return self.above_noload_drive_s
        if key == "motor_above_noload_brake_s":
            return self.above_noload_brake_s
        for leg, name in enumerate(LEG_NAMES):
            if key == f"swing_peak_joint_speed_{name}_radps":
                return self.peak_joint[:, leg].amax(dim=1)
            if key == f"swing_peak_foot_speed_{name}_mps":
                return self.peak_foot[:, leg]
            if key == f"swing_duration_{name}_s":
                return self.duration_sum[:, leg] / self.completed_count[:, leg].clamp_min(1.0)
            if key == f"swing_count_{name}":
                return self.completed_count[:, leg]
            for joint, kind in enumerate(JOINT_TYPES):
                if key == f"swing_peak_{kind}_speed_{name}_radps":
                    return self.peak_joint[:, leg, joint]
        raise KeyError(key)
