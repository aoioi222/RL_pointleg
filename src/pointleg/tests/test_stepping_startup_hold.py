"""CPU checks for the initial half-second four-foot support phase."""

import unittest
from types import SimpleNamespace

import torch

from mjlab.managers.reward_manager import RewardManager
from pointleg.mdp.startup_hold import StartupFourFootHold
from pointleg.mdp.stepping_stones import SteppingStonesVelocityCommand, stepping_stalled
from pointleg.tests.test_stepping_free_gait import FreeGaitContactFixture


class StartupSaturationTest(unittest.TestCase):
    def test_ppo_update_reduces_saturated_means_only_for_startup(self):
        from rsl_rl.models import MLPModel
        from rsl_rl.storage import RolloutStorage
        from rsl_rl.utils import resolve_callable
        from tensordict import TensorDict
        from pointleg.config.rl_cfg import stepping_stones_ppo_runner_cfg

        obs = TensorDict({"actor": torch.zeros(4, 105), "critic": torch.zeros(4, 381)}, batch_size=[4])
        groups = {"actor": ["actor"], "critic": ["critic"]}
        actor = MLPModel(obs, groups, "actor", 12, hidden_dims=[8],
                         distribution_cfg={"class_name": "GaussianDistribution", "std_type": "log"})
        critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[8])
        algorithm = resolve_callable(stepping_stones_ppo_runner_cfg().algorithm.class_name)
        for mode in ("walking", "settling", "startup"):
            with self.subTest(mode=mode):
                obs["actor"][:, 93] = float(mode != "settling")
                obs["actor"][:, 94] = float(mode == "settling")
                obs["actor"][:, 6] = 0.4 if mode == "walking" else 0.0
                storage = RolloutStorage("rl", 4, 2, obs, [12], "cpu")
                ppo = algorithm(actor, critic, storage, num_learning_epochs=1, num_mini_batches=1, entropy_coef=0)
                with torch.no_grad():
                    for param in list(actor.parameters()) + list(critic.parameters()):
                        param.zero_()
                    actor.mlp[-1].bias[0] = -37
                    actor.mlp[-1].bias[1] = 1.0
                    actor.mlp[-1].bias[2] = 0.1
                    for _ in range(2):
                        ppo.act(obs)
                        ppo.process_env_step(obs, torch.zeros(4), torch.zeros(4), {})
                    ppo.compute_returns(obs)
                result = ppo.update()
                self.assertEqual(result["startup_saturation"] > 0, mode == "startup")
                self.assertEqual(result["startup_posture"] > 0, mode == "startup")
                self.assertEqual(actor.mlp[-1].bias[1].item() < 1.0, mode == "startup")
                self.assertAlmostEqual(actor.mlp[-1].bias[2].item(), 0.1)
                self.assertEqual(actor.mlp[-1].bias[0].item() > -37, mode == "startup")


class StartupHoldTest(unittest.TestCase):
    def setUp(self):
        self.hold = StartupFourFootHold(2, "cpu")
        self.feet = torch.zeros(2, 4, 3)
        self.surface = torch.zeros(2, 4, dtype=torch.long)
        self.support = torch.ones(2, 4, dtype=torch.bool)
        self.active = torch.ones(2, dtype=torch.bool)
        self.hold.reset(foot_positions=self.feet)

    def advance(self, count=1):
        events = torch.zeros(2, 4, dtype=torch.long)
        held = torch.zeros(2, dtype=torch.long)
        for _ in range(count):
            held += self.hold.update(self.feet, self.surface, self.support, self.active, 0.005).long()
            events += self.hold.early_event.long()
        return events, held

    def test_four_feet_support_for_exactly_one_hundred_substeps_has_no_cost(self):
        events, held = self.advance(100)
        self.assertFalse(events.any())
        self.assertEqual(held.tolist(), [100, 100])
        self.assertFalse(self.hold.holding.any())
        torch.testing.assert_close(self.hold.support_time_s, torch.full((2,), 0.50))

    def test_each_leg_unloading_is_detected_and_does_not_retrigger_while_unloaded(self):
        for leg in range(4):
            with self.subTest(leg=leg):
                self.setUp()
                self.advance()
                self.support[0, leg] = False
                events, _ = self.advance(10)
                self.assertEqual(int(events.sum()), 1)
                self.assertEqual(int(self.hold.early_steps[0, leg]), 1)
                self.assertAlmostEqual(float(self.hold.violation_time_s[0, leg]), 0.05, places=6)

    def test_initial_contact_establishment_grace_is_bounded(self):
        self.support.zero_()
        self.assertFalse(self.advance(10)[0].any())
        self.assertEqual(int(self.advance()[0].sum()), 8)

    def test_first_contact_ends_grace_for_that_leg(self):
        self.advance()
        self.support[0, 2] = False
        self.assertEqual(int(self.advance()[0].sum()), 1)

    def test_active_upward_motion_ends_grace_immediately(self):
        self.support[0, 0] = False
        self.feet[0, 0, 2] = 0.015
        self.assertEqual(int(self.advance()[0].sum()), 1)

    def test_horizontal_motion_ends_grace_and_loaded_sliding_is_also_invalid(self):
        self.feet[0, 3, 0] = 0.025
        self.assertEqual(int(self.advance()[0].sum()), 1)
        self.assertTrue(self.hold.violation[0, 3])

    def test_small_spawn_settling_does_not_count_as_a_step(self):
        self.support.zero_()
        self.feet[:, :, 2] = -0.002
        self.assertFalse(self.advance(6)[0].any())
        self.support.fill_(True)
        self.assertFalse(self.advance(10)[0].any())

    def test_support_on_a_stone_during_the_hold_is_invalid(self):
        self.advance()
        self.surface[0, 0] = 1
        self.assertEqual(int(self.advance()[0].sum()), 1)

    def test_a_new_event_needs_forty_milliseconds_of_recovery(self):
        self.advance()
        self.support[0, 0] = False
        self.assertEqual(int(self.advance()[0].sum()), 1)
        self.support[0, 0] = True
        self.advance(3)
        self.support[0, 0] = False
        self.assertFalse(self.advance()[0].any())
        self.support[0, 0] = True
        self.advance(8)
        self.support[0, 0] = False
        self.assertEqual(int(self.advance()[0].sum()), 1)

    def test_constraint_ends_at_the_boundary_without_latching_a_longer_hold(self):
        self.advance(100)
        self.support.zero_()
        self.feet[:, :, 0] = 0.3
        events, held = self.advance(20)
        self.assertFalse(events.any())
        self.assertFalse(held.any())
        self.assertFalse(self.hold.violation.any())

    def test_partial_reset_preserves_other_environment(self):
        self.advance(100)
        self.hold.reset(torch.tensor([0]), foot_positions=torch.full((1, 4, 3), 0.20))
        self.assertEqual(self.hold.holding.tolist(), [True, False])
        self.assertEqual(float(self.hold.hold_time_s[1]), float(self.hold.support_time_s[1]))
        torch.testing.assert_close(self.hold.anchor[0], torch.full((4, 3), 0.20))

    def test_inactive_environment_has_no_penalty(self):
        self.active.zero_()
        self.support.zero_()
        self.assertFalse(self.advance(20)[0].any())
        self.assertFalse(self.hold.violation_time_s.any())

    def test_early_front_swing_does_not_block_later_motion_or_other_resets(self):
        self.advance(95)
        self.support[:, [0, 2]] = False
        self.advance(5)
        self.hold.reset(torch.tensor([0]), foot_positions=self.feet[:1])
        self.advance(12)
        self.assertEqual(self.hold.holding.tolist(), [True, False])
        self.assertFalse(self.hold.violation[1].any())
        self.assertFalse(self.hold.completed[1])
        self.assertAlmostEqual(self.hold.violation_time_s[1, 0].item(), 0.025)


class StartupHoldIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.hold = self.state["startup_hold"]
        self.hold.reset(foot_positions=self.robot.site_pos_w)
        self.tick = 0
        self.command = SimpleNamespace(_env=self.env, robot=self.env.scene["robot"])
        for name in ("is_standing_env", "is_forward_env", "is_heading_env", "is_world_env",
                     "is_lateral_env", "is_yaw_env", "is_backward_env"):
            setattr(self.command, name, torch.zeros(1, dtype=torch.bool))
        for name in ("vel_command_b", "vel_command_w", "progress_direction_w"):
            setattr(self.command, name, torch.zeros(1, 3))
        self.env.command_manager.get_command = lambda name: self.command.vel_command_b
        self.apply_command()

    def apply_command(self):
        SteppingStonesVelocityCommand._apply_task_command(self.command)

    def advance(self, count):
        for _ in range(count):
            if self.tick % 4 == 0:
                self.env.common_step_counter += 1
                self.env.episode_length_buf += 1
            self.tick += 1
            self.collect()
            if self.tick % 4 == 0:
                self.apply_command()

    def reward(self, name):
        return RewardManager({name: self.cfg.rewards[name]}, self.env).compute(0.02)

    def test_command_is_zero_then_resumes_without_a_new_observation_dimension(self):
        self.assertEqual(float(self.command.vel_command_b[0, 0]), 0.0)
        self.advance(98)
        self.assertEqual(float(self.command.vel_command_b[0, 0]), 0.0)
        self.advance(4)
        self.assertAlmostEqual(float(self.command.vel_command_b[0, 0]), float(self.state["episode_speed"][0]), places=6)

    def test_early_lift_cost_tracks_duration_without_a_large_one_off_charge(self):
        self.feet.found[0, 0] = 0
        self.robot.site_pos_w[0, 0, 2] += 0.015
        self.advance(1)
        self.assertAlmostEqual(float(self.reward("stepping_startup_four_foot_hold")[0]), -0.075, places=5)
        self.advance(3)
        self.assertAlmostEqual(float(self.reward("stepping_startup_four_foot_hold")[0]), -0.3, places=5)
        self.advance(4)
        self.assertAlmostEqual(float(self.reward("stepping_startup_four_foot_hold")[0]), -0.3, places=5)

    def test_two_front_feet_are_charged_together_only_during_overlap(self):
        self.advance(4)
        self.feet.found[0, [0, 1]] = 0
        self.advance(4)
        reward_name = "stepping_startup_four_foot_hold"
        self.assertAlmostEqual(float(self.reward(reward_name)[0]), -0.6, places=5)
        self.assertAlmostEqual(self.reward("stepping_startup_front_pair").item(), -0.3, places=5)
        self.feet.found[0, 0] = 1
        self.advance(4)
        self.assertAlmostEqual(float(self.reward(reward_name)[0]), -0.3, places=5)
        self.assertEqual(self.reward("stepping_startup_front_pair").item(), 0.0)

    def test_partial_retraction_improves_position_score_even_outside_deadband(self):
        self.robot.site_pos_w[0, 0, 0] += 0.30
        self.advance(4)
        far = self.reward("stepping_startup_position").item()
        self.robot.site_pos_w[0, 0, 0] -= 0.20
        self.advance(4)
        self.assertGreater(self.reward("stepping_startup_position").item(), far)

    def test_motion_costs_end_with_hold_even_when_motion_persists(self):
        self.robot.joint_vel = torch.ones_like(self.robot.joint_pos)
        self.robot.joint_pos[:, 1] += 0.25
        self.robot.root_link_ang_vel_w[:, 0] = 0.6
        self.advance(100)
        names = ("stepping_startup_pose", "stepping_startup_joint_speed", "stepping_startup_body_speed")
        for name in names:
            self.assertLess(self.reward(name).item(), 0)
        self.advance(4)
        for name in names:
            self.assertEqual(self.reward(name).item(), 0)

    def test_clean_hold_then_left_first_events_are_paid_only_once(self):
        self.advance(100)
        self.assertAlmostEqual(self.reward("stepping_startup_complete").item(), 5.0)
        self.assertAlmostEqual(self.reward("stepping_startup_support").item(), 0.24, places=5)
        self.feet.found[0, 0] = 0
        self.advance(4)
        self.assertEqual(self.reward("stepping_startup_complete").item(), 0.0)
        self.feet.found[0, 0] = 1
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.advance(8)
        self.assertAlmostEqual(self.reward("stepping_startup_clean_first").item(), 5.0)
        self.advance(4)
        self.assertEqual(self.reward("stepping_startup_clean_first").item(), 0.0)

    def test_mandatory_wait_does_not_advance_stall_timers_or_receive_positive_motion_reward(self):
        self.robot.root_link_lin_vel_w[:, 0] = 0.4
        self.robot.root_link_pos_w[:, 0] += 0.02
        self.advance(98)
        self.assertEqual(float(self.state["body_progress_distance"][0]), 0.0)
        self.assertEqual(float(self.state["foot_progress_age"][0]), 0.0)
        self.assertEqual(float(self.state["stall_age"][0]), 0.0)
        for name in ("stepping_forward_velocity", "stepping_body_progress", "stepping_stance_backstroke",
                     "stepping_body_stall", "stepping_no_foot_progress"):
            self.assertEqual(float(self.reward(name)[0]), 0.0)
        self.assertFalse(stepping_stalled(self.env, timeout_s=2.5).item())

    def test_hold_cannot_release_the_left_front_first_stone_gate_early(self):
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.robot.site_pos_w[0, 0].copy_(self.feet.pos[0, 0])
        self.advance(100)
        self.assertEqual(self.reward("stepping_cover").item(), 0.0)
        self.advance(7)
        self.assertFalse(self.guard.released.item())
        self.assertFalse(self.state["visited"][0, 0])
        self.advance(1)
        self.assertTrue(self.guard.released.item())
        self.assertTrue(self.state["visited"][0, 0])
        self.assertEqual(self.reward("stepping_startup_clean_first").item(), 0.0)

    def test_two_early_front_swings_do_not_poison_right_front_second_to_fourth(self):
        self.state["active_count"].fill_(4)
        self.state["right_platform_start"].fill_(2.1)
        self.advance(60)
        self.feet.found[0, :2] = 0
        self.advance(40)
        self.feet.pos[0, :2] = self.state["stone_centers"][0, :2]
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found.fill_(1)
        self.robot.root_link_pos_w[:, 0] += 0.10
        self.advance(8)
        self.assertTrue(self.state["visited"][0, :2].all())
        self.assertFalse(self.guard.waiting.item())
        self.assertFalse(self.guard.violation_active.item())
        self.assertEqual(self.reward("stepping_startup_clean_first").item(), 0.0)
        self.assertEqual(self.reward("stepping_leg_follow").item(), 0.0)
        self.feet.found[0, 1] = 0
        self.advance(4)
        self.robot.root_link_pos_w[:, 0] += 0.10
        self.feet.pos[0, 1] = self.state["stone_centers"][0, 3]
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found[0, 1] = 1
        self.advance(7)
        self.assertFalse(self.state["visited"][0, 3])
        self.assertEqual(self.reward("stepping_same_row_landing").item(), 0.0)
        self.advance(1)
        self.assertTrue(self.state["visited"][0, 3])
        self.assertEqual(self.state["foot_progress_count"][0, :2].tolist(), [1, 2])
        self.assertEqual(self.reward("stepping_startup_right_front_support").item(), 0.0)
        self.assertAlmostEqual(self.reward("stepping_leg_follow").item(), 1.0)
        self.assertAlmostEqual(self.reward("stepping_same_row_landing").item(), 2.0)
        self.advance(4)
        self.assertEqual(self.reward("stepping_same_row_landing").item(), 0.0)
        self.assertEqual(self.state["fr_2_to_4"].item(), 1.0)

    def test_a_swing_started_during_hold_cannot_receive_a_later_follow_credit(self):
        self.feet.found[0, 3] = 0
        self.robot.site_pos_w[0, 3, 2] += 0.015
        self.advance(102)
        self.robot.root_link_pos_w[:, 0] += 0.02
        self.feet.pos[0, 3] = self.state["stone_centers"][0, 1]
        self.robot.site_pos_w[0, 3].copy_(self.feet.pos[0, 3])
        self.feet.found[0, 3] = 1
        self.advance(8)
        self.assertEqual(float(self.reward("stepping_leg_follow")[0]), 0.0)
        self.assertFalse(self.state["leg_follow"].step_count.any())

    def test_low_speed_warmup_excludes_the_required_wait(self):
        self.advance(102)
        self.assertEqual(float(self.reward("stepping_body_stall")[0]), 0.0)
        self.advance(12)
        self.assertEqual(float(self.reward("stepping_body_stall")[0]), 0.0)


class NativeStartupCommandTest(unittest.TestCase):
    def test_free_gait_uses_the_hold_cue_but_legacy_fixed_gait_does_not(self):
        from sim2sim_all_work.stepping_stones_replay import SteppingStonesReplay
        native = SteppingStonesReplay.__new__(SteppingStonesReplay)
        native.failed = native.settling = native.fixed_enabled = False
        native.count = 4
        native.startup_hold = StartupFourFootHold(1, "cpu")
        self.assertEqual(native.command(0.4), 0.0)
        native.fixed_enabled = True
        self.assertEqual(native.command(0.4), 0.4)
        native.fixed_enabled = False
        for _ in range(100):
            native.startup_hold.update(torch.zeros(1, 4, 3), torch.zeros(1, 4, dtype=torch.long),
                                       torch.ones(1, 4, dtype=torch.bool), torch.tensor([True]), 0.005)
        self.assertEqual(native.command(0.4), 0.4)


if __name__ == "__main__":
    unittest.main()
