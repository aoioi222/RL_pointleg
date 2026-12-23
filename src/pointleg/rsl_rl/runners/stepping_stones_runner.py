"""Keep free-gait stepping-stone checkpoints separate from retired fixed-gait runs."""

import warnings

import torch
from rsl_rl.algorithms import PPO

from mjlab.rl import MjlabOnPolicyRunner

from ...mdp.stepping_stones import FREE_GAIT_INFO_KEY
from ...mdp.fixed_stone_gait import FIXED_GAIT_INFO_KEY


def startup_excess(obs, mean, limit=3.0):
    """Select zero-command traversals, excluding the final ground hold."""
    if obs.shape[-1] != 105 or mean.shape[-1] != 12:
        raise ValueError("SteppingStonesPPO expects 105 observations and 12 actions")
    startup = (obs[..., 6:9] == 0).all(dim=-1) & (obs[..., 93] == 1)
    return (mean - mean.clamp(-limit, limit)) * startup.unsqueeze(-1)


class SteppingStonesPPO(PPO):
    """Discourage large joint targets during the initial zero-command hold."""

    def update(self):
        losses = []
        posture_losses = []

        def regularize(actor, inputs, output):
            mean = actor.output_mean
            if mean.requires_grad:
                obs = inputs[0]["actor"]
                excess = startup_excess(obs, mean.detach())
                posture = startup_excess(obs, mean.detach(), limit=0.2)
                losses.append(excess.square().mean())
                posture_losses.append(posture.square().mean())
                penalty_grad = (0.02 * excess + 0.10 * posture) / mean.numel()
                mean.register_hook(lambda grad: grad + penalty_grad)

        with self.actor.register_forward_hook(regularize):
            result = super().update()
        result["startup_saturation"] = torch.stack(losses).mean().item()
        result["startup_posture"] = torch.stack(posture_losses).mean().item()
        return result


class SteppingStonesOnPolicyRunner(MjlabOnPolicyRunner):
    def save(self, path, infos=None):
        raw = self.env.unwrapped
        extra = {**(infos or {}), FREE_GAIT_INFO_KEY: 1}
        if hasattr(raw, "_stepping_stone_curriculum"):
            extra["stepping_stone_curriculum"] = raw._stepping_stone_curriculum.state_dict()
        super().save(path, infos=extra)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        raw = self.env.unwrapped
        checkpoint = torch.load(path, map_location=map_location or "cpu", weights_only=False)
        infos = checkpoint.get("infos") if isinstance(checkpoint, dict) else None
        if (infos or {}).get(FIXED_GAIT_INFO_KEY):
            raise ValueError("Fixed-gait stepping-stone checkpoints cannot resume the free-gait task. Use pointleg transfer from a flat policy.")
        restore = load_cfg is None or bool(load_cfg.get("iteration", False))
        counter, iteration = raw.common_step_counter, self.current_learning_iteration
        infos = super().load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        course = (infos or {}).get("stepping_stone_curriculum")
        curriculum = getattr(raw, "_stepping_stone_curriculum", None)
        if restore and curriculum is not None:
            if course is not None:
                curriculum.load_state_dict(course)
                if curriculum.highest_unlocked:
                    self.env.reset()
            elif curriculum.highest_unlocked:
                warnings.warn("检查点未保存梅花桩课程，使用初始解锁等级。", stacklevel=2)
        if not restore:
            raw.common_step_counter, self.current_learning_iteration = counter, iteration
        return infos
