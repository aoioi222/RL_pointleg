"""CPU regressions for finite outliers entering the policy and PPO returns."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

import torch
from tensordict import TensorDict
from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.storage import RolloutStorage

from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationManager
from mjlab.rl.vecenv_wrapper import RslRlVecEnvWrapper
from pointleg.config.rl_cfg import stepping_stones_ppo_runner_cfg
from pointleg.config.stepping_stones import make_stepping_stones_env_cfg


class SteppingNumericalSafetyTest(unittest.TestCase):
    def setUp(self):
        self.cfg = make_stepping_stones_env_cfg()
        self.agent = stepping_stones_ppo_runner_cfg()

    def observations(self, data):
        term = deepcopy(self.cfg.observations["actor"].terms["base_ang_vel"])
        term.func = lambda env: data
        term.noise = None
        env = SimpleNamespace(num_envs=len(data), device="cpu")
        group = ObservationGroupCfg(terms={"angular_velocity": term}, nan_policy="error")
        return ObservationManager({"actor": group}, env).compute()["actor"]

    def test_finite_and_infinite_outliers_are_clipped_before_scaling(self):
        result = self.observations(torch.tensor([[1e30, -1e30, float("inf")], [1., 2., 3.]]))
        scale = self.cfg.observations["actor"].terms["base_ang_vel"].scale
        torch.testing.assert_close(result[0], torch.tensor([100., -100., 100.]) * scale)
        torch.testing.assert_close(result[1], torch.tensor([1., 2., 3.]) * scale)
        self.assertEqual(self.cfg.observations["critic"].terms["height_scan"].clip, (-1.0, 1.0))

    def test_nan_is_reported_before_a_policy_update(self):
        with self.assertRaisesRegex(ValueError, "NaN/Inf detected in observation"):
            self.observations(torch.tensor([[float("nan"), 0., 0.]]))

    def test_wrapper_bounds_executed_actions_and_action_rate_reward(self):
        calls = []
        def step(actions):
            calls.append(actions)
            reward = -0.01 * actions.square().sum(dim=1)
            return {"actor": actions}, reward, torch.zeros(2, dtype=torch.bool), torch.zeros(2, dtype=torch.bool), {}
        wrapper = RslRlVecEnvWrapper.__new__(RslRlVecEnvWrapper)
        wrapper.env = SimpleNamespace(step=step, unwrapped=SimpleNamespace(cfg=SimpleNamespace(is_finite_horizon=True)))
        wrapper.clip_actions = self.agent.clip_actions
        wrapper.num_envs = 2
        raw = torch.full((2, 12), 1e30)
        _, reward, _, _ = wrapper.step(raw)
        self.assertTrue((calls[0] == 10.0).all())
        torch.testing.assert_close(reward, torch.full((2,), -12.0))
        self.assertTrue((raw == 1e30).all())

    def test_ppo_minibatch_updates_stay_finite_with_bounded_outliers(self):
        torch.manual_seed(7)
        groups = {"actor": ["actor"], "critic": ["critic"]}
        bounded = self.observations(torch.tensor([[1e30, -1e30, 1e30]] * 8))
        obs = TensorDict({"actor": bounded.repeat(1, 35), "critic": bounded.repeat(1, 127)}, batch_size=[8])
        actor = MLPModel(obs, groups, "actor", 12, hidden_dims=(32,), distribution_cfg=deepcopy(self.agent.actor.distribution_cfg))
        critic = MLPModel(obs, groups, "critic", 1, hidden_dims=(32,))
        storage = RolloutStorage("rl", 8, 4, obs, [12])
        algorithm = PPO(actor, critic, storage, num_learning_epochs=2, num_mini_batches=2, learning_rate=3e-4)
        with torch.inference_mode():
            for _ in range(4):
                actions = algorithm.act(obs)
                reward = -0.01 * actions.clamp(-10., 10.).square().sum(dim=1)
                algorithm.process_env_step(obs, reward, torch.zeros(8, dtype=torch.long), {})
            algorithm.compute_returns(obs)
        losses = algorithm.update()
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in losses.values()))
        for parameter in (*actor.parameters(), *critic.parameters()):
            self.assertTrue(torch.isfinite(parameter).all())
        self.assertTrue(torch.isfinite(actor(obs, stochastic_output=True)).all())


if __name__ == "__main__":
    unittest.main()
