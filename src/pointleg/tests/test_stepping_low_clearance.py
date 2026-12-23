"""CPU checks for low foot motion during free-gait traversal."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mjlab.managers.reward_manager import RewardManager
from pointleg.mdp.stepping_stones import gap_costs, low_clearance_motion_cost, stepping_metric, swing_height_limit
from pointleg.tests.test_stepping_free_gait import FreeGaitContactFixture


class LowClearanceCostTest(unittest.TestCase):
    def setUp(self):
        self.feet = torch.zeros(2, 4, 3)
        self.feet[..., 2] = 0.2
        self.velocity = torch.zeros_like(self.feet)
        self.top = torch.full((2,), 0.2)
        self.active = torch.ones(2, dtype=torch.bool)

    def cost(self):
        return low_clearance_motion_cost(self.feet, self.velocity, self.top, self.active)

    def test_stationary_support_feet_have_no_cost(self):
        self.assertFalse(self.cost().any())

    def test_one_low_moving_foot_is_charged_independently(self):
        self.velocity[0, 3, 0] = 0.15
        cost = self.cost()
        self.assertAlmostEqual(float(cost[0, 3]), 1.0)
        self.assertEqual(int((cost > 0).sum()), 1)

    def test_forward_backward_and_lateral_scraping_are_detected(self):
        for axis, speed in ((0, 0.15), (0, -0.15), (1, 0.15)):
            self.velocity.zero_()
            self.velocity[0, 3, axis] = speed
            self.assertAlmostEqual(float(self.cost()[0, 3]), 1.0)

    def test_vertical_lifting_and_lowering_do_not_pay_or_cost(self):
        self.velocity[..., 2] = 0.5
        self.assertFalse(self.cost().any())
        self.velocity[..., 2] = -0.5
        self.assertFalse(self.cost().any())

    def test_motion_noise_is_exempt_and_fast_motion_cost_is_bounded(self):
        self.velocity[0, :, 0] = torch.tensor([0.0, 0.029, 0.15, 10.0])
        torch.testing.assert_close(self.cost()[0], torch.tensor([0.0, 0.0, 1.0, 1.0]))

    def test_clearance_smoothly_reduces_cost_without_forcing_a_landing_height(self):
        self.velocity[..., 0] = 0.15
        self.feet[0, :, 2] += torch.tensor([0.0, 0.01, 0.02, 0.06])
        torch.testing.assert_close(self.cost()[0], torch.tensor([1.0, 0.5625, 0.25, 0.0]))

    def test_world_height_offset_does_not_change_clearance(self):
        self.velocity[..., 0] = 0.15
        expected = self.cost()
        self.feet[1, :, 2] += 2.0
        self.top[1] += 2.0
        torch.testing.assert_close(self.cost(), expected)

    def test_inactive_environment_does_not_affect_other_environment(self):
        self.velocity[..., 0] = 0.15
        self.active[0] = False
        self.assertFalse(self.cost()[0].any())
        self.assertTrue((self.cost()[1] > 0).all())

    def test_invalid_foot_data_is_finite_and_other_feet_still_count(self):
        self.velocity[..., 0] = 0.15
        self.feet[0, 0, 2] = float("nan")
        self.velocity[0, 1, 0] = float("inf")
        cost = self.cost()
        self.assertTrue(torch.isfinite(cost).all())
        self.assertFalse(cost[0, :2].any())
        self.assertTrue((cost[0, 2:] > 0).all())


class GapDropTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.guard.released.fill_(True)
        self.state["active_count"].fill_(6)
        self.state["visited"].fill_(True)
        self.state["stone_half_size"].fill_(0.10)
        for index in range(8):
            self.state["stone_centers"][0, index] = torch.tensor(
                [0.95 + 0.30 * index, 0.2 if index % 2 == 0 else -0.2, 0.2],
            )
        self.state["right_platform_start"].fill_(2.7)
        self.robot.root_link_pos_w[0, 0] = 2.50
        self.feet.pos[0] = torch.tensor([[2.85, 0.2, 0.2], [2.85, -0.2, 0.2],
                                         [2.15, 0.2, 0.2], [2.15, -0.2, 0.15]])
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found[0, 3] = 0
        self.rewards = RewardManager({"stepping_gap_drop": self.cfg.rewards["stepping_gap_drop"]}, self.env)

    def test_fourth_to_sixth_gap_drop_costs_even_without_horizontal_motion(self):
        self.robot.site_lin_vel_w[0, 3, 2] = -0.3
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.512, places=5)
        self.assertAlmostEqual(float(stepping_metric(self.env, "gap_drop_rr_s")[0]), 0.02)
        self.assertEqual(float(stepping_metric(self.env, "gap_drop_rl_s")[0]), 0.0)
        self.assertFalse(self.state["failure"].item())
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertFalse(self.state["exit_floor_started"].item())

    def test_slow_lowering_and_hover_in_gap_still_cost(self):
        self.robot.site_lin_vel_w.zero_()
        self.collect(4)
        self.assertLess(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_normal_descent_over_sixth_stone_or_exit_is_allowed(self):
        for position in ((2.45, -0.2, 0.19), (2.8, -0.2, 0.19), (1.85, -0.2, 0.19)):
            with self.subTest(position=position):
                self.env.common_step_counter += 1
                self.robot.site_pos_w[0, 3] = torch.tensor(position)
                self.collect(4)
                self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_above_top_crossing_and_lifting_have_no_drop_cost(self):
        self.robot.site_pos_w[0, 3, 2] = 0.24
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_contact_flicker_does_not_clear_drop_cost(self):
        for step in range(4):
            self.feet.found[0, 3] = step % 2
            self.feet.force[0, 3, 0] = 0.0
            self.collect()
        self.assertLess(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_cost_is_cleared_each_control_step_and_allows_recovery(self):
        self.collect(4)
        self.env.common_step_counter += 1
        self.robot.site_pos_w[0, 3, 2] = 0.24
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_inactive_stones_and_other_environments_cannot_hide_a_gap(self):
        feet = self.robot.site_pos_w.repeat(2, 1, 1)
        feet[:, 3] = torch.tensor([2.45, -0.2, 0.14])
        cost, _, _, _, _ = gap_costs(
            feet, self.state["stone_centers"].repeat(2, 1, 1), torch.tensor([0.1, 0.1]),
            torch.tensor([4, 6]), torch.tensor([2.7, 2.7]), torch.zeros(2, 4, dtype=torch.bool),
            torch.tensor([True, True]), torch.zeros(2, 4),
        )
        self.assertAlmostEqual(cost[0, 3].item(), 1.0, places=6)
        self.assertEqual(cost[1, 3].item(), 0.0)
        feet[0, 3, 2] = float("nan")
        cost, _, _, _, _ = gap_costs(
            feet, self.state["stone_centers"].repeat(2, 1, 1), torch.tensor([0.1, 0.1]),
            torch.tensor([4, 6]), torch.tensor([2.7, 2.7]), torch.zeros(2, 4, dtype=torch.bool),
            torch.tensor([True, False]), torch.zeros(2, 4),
        )
        self.assertTrue(torch.isfinite(cost).all())
        self.assertEqual(cost[1].sum().item(), 0.0)

    def test_right_front_descent_before_the_edge_and_safe_landing(self):
        self.feet.found[0, 1] = 0
        self.robot.site_lin_vel_w[0, 1, 2] = -0.4
        name = "stepping_gap_descent"
        rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
        for x, z, expected in [(1.6, 0.31, 0), (1.6, 0.275, 0), (1.6, 0.25, -0.15), (1.6, 0.24, -0.30),
                               (1.76, 0.24, -0.15), (1.78, 0.22, 0), (1.85, 0.20, 0)]:
            with self.subTest(x=x, z=z):
                self.env.common_step_counter += 1
                self.robot.site_pos_w[0, 1] = torch.tensor([x, -0.2, z])
                self.collect(4)
                self.assertAlmostEqual(rewards.compute(0.02).item(), expected, places=5)

    def test_hover_under_five_centimeters_costs_without_downward_motion(self):
        self.robot.site_pos_w[0, 3, 2] = 0.225
        self.robot.site_lin_vel_w.zero_()
        self.collect(4)
        self.assertAlmostEqual(self.state["low_clearance_cost_time"].item(), 0.005, places=6)
        self.assertEqual(self.state["gap_descent_cost_time"].item(), 0.0)

    def test_terminal_ground_contact_records_the_specific_leg(self):
        self.feet.found[0, 3] = 1
        self.feet.pos[0, 3, 2] = 0.0
        self.collect()
        self.assertTrue(self.state["failure"].item())
        self.assertEqual(self.state["failure_ground_feet"][0].tolist(), [False, False, False, True])


class SwingEnvelopeTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.state["active_count"].fill_(6)
        self.state["right_platform_start"].fill_(2.7)
        self.guard.released.fill_(True)
        self.feet.pos[0, 2] = self.state["stone_centers"][0, 4]
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.collect(8)
        self.feet.found[0, 2] = 0

    def swing(self, x, height, vz=0.0):
        self.env.common_step_counter += 1
        self.robot.site_pos_w[0, 2] = torch.tensor([x, 0.2, 0.2 + height])
        self.robot.site_lin_vel_w[0, 2, 2] = vz
        self.collect(4)

    def reward(self, name):
        return RewardManager({name: self.cfg.rewards[name]}, self.env).compute(0.02).item()

    def test_ceiling_is_independent_of_direction_and_top_distance(self):
        self.assertEqual(self.cfg.rewards["stepping_swing_height"].func.__name__, "stepping_swing_envelope_penalty")
        inset = torch.tensor([0.10, 0.05, 0.0, -0.10, -0.20, -0.40])
        torch.testing.assert_close(swing_height_limit(inset), torch.full_like(inset, 0.10))
        self.swing(2.2, 0.16)
        self.assertAlmostEqual(self.reward("stepping_swing_height"), -0.12, places=5)
        self.swing(2.5, 0.16)
        self.assertAlmostEqual(self.reward("stepping_swing_height"), -0.12, places=5)
        self.swing(2.5, 0.08, -0.4)
        self.assertEqual(self.reward("stepping_swing_height"), 0.0)
        self.assertEqual(self.reward("stepping_gap_descent"), 0.0)

    def test_top_support_is_exempt_but_floor_swing_is_not_a_legal_target(self):
        self.feet.found[0, 2] = 1
        self.feet.pos[0, 2, 0] = 2.30
        self.swing(2.30, 0.0)
        self.assertFalse(self.state["rl_5_to_exit_started"].item())
        self.state["visited"].fill_(True)
        self.state["exit_visited"][0, 2] = True
        self.feet.found[0, 2] = 0
        self.swing(3.60, 0.18, -0.4)
        self.assertLess(self.reward("stepping_swing_height"), 0.0)
        self.swing(3.60, -0.10, -0.4)
        self.assertLess(self.reward("stepping_gap_descent"), 0.0)
        self.assertLess(self.reward("stepping_gap_drop"), 0.0)

    def test_fifth_to_exit_detects_slow_drop_then_releases_inside_platform(self):
        self.swing(2.50, 0.03)
        self.assertAlmostEqual(self.reward("stepping_gap_descent"), -0.15, places=5)
        self.swing(2.68, 0.03, -0.4)
        self.assertAlmostEqual(self.reward("stepping_gap_descent"), -0.60, places=5)
        self.swing(2.71, 0.03, -0.4)
        self.assertAlmostEqual(self.reward("stepping_gap_descent"), -0.30, places=5)
        self.swing(2.76, 0.01, -0.4)
        self.assertEqual(self.reward("stepping_gap_descent"), 0.0)
        self.assertEqual(stepping_metric(self.env, "rl_5_to_exit_started").item(), 1.0)
        self.feet.found[0, 2] = 1
        self.feet.pos[0, 2] = torch.tensor([2.76, 0.2, 0.2])
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.force[0, 2, 0] = 6.0
        self.collect(8)
        self.feet.force[0, 2, 0] = 8.0
        self.collect(7)
        self.assertEqual(stepping_metric(self.env, "rl_5_to_exit_landed").item(), 0.0)
        self.collect()
        self.assertEqual(stepping_metric(self.env, "rl_5_to_exit_landed").item(), 1.0)

    def test_forward_swing_and_small_retraction_do_not_pay_backtrack_cost(self):
        self.swing(2.19, 0.08)
        self.assertEqual(self.reward("stepping_swing_backtrack"), 0.0)
        self.swing(2.12, 0.08)
        self.assertAlmostEqual(self.reward("stepping_swing_backtrack"), -0.2, places=5)
        self.swing(2.45, 0.08)
        self.assertEqual(self.reward("stepping_swing_backtrack"), 0.0)
        self.swing(2.37, 0.08)
        self.assertAlmostEqual(self.reward("stepping_swing_backtrack"), -0.2, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "peak_swing_backtrack_m").item(), 0.08, places=5)

    def test_approach_reward_is_bounded_and_rejects_low_swing(self):
        self.swing(2.5, 0.03)
        self.assertEqual(self.reward("stepping_exit_approach"), 0.0)
        self.swing(2.525, 0.06)
        self.assertAlmostEqual(self.reward("stepping_exit_approach"), 1.0, places=5)
        self.swing(2.4, 0.06)
        self.assertEqual(self.reward("stepping_exit_approach"), 0.0)
        self.swing(2.525, 0.06)
        self.assertEqual(self.reward("stepping_exit_approach"), 0.0)
        self.swing(2.75, 0.06)
        self.assertAlmostEqual(self.reward("stepping_exit_approach"), 1.0, places=5)

    def test_slow_and_fast_landing_inside_platform(self):
        self.swing(2.76, 0.03, -0.15)
        self.assertEqual(self.reward("stepping_landing_speed"), 0.0)
        self.swing(2.76, 0.03, -0.60)
        self.assertAlmostEqual(self.reward("stepping_landing_speed"), -0.06, places=5)

    def test_side_contact_cannot_hide_the_drop(self):
        self.feet.found[0, 2] = 1
        self.feet.normal[0, 2] = torch.tensor([1.0, 0.0, 0.0])
        self.feet.pos[0, 2] = torch.tensor([2.7, 0.2, 0.16])
        self.swing(2.675, -0.04, -0.4)
        self.assertAlmostEqual(self.reward("stepping_gap_descent"), -0.60, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "rl_5_to_exit_drop_s").item(), 0.02)
        self.assertFalse(self.state["rl_5_to_exit_landed"].item())

    def test_other_sources_and_counts_do_not_get_last_transfer_multiplier(self):
        for source, count in ((3, 6), (5, 4), (5, 2)):
            self.state["leg_follow"].last_surface[0, 2] = source
            self.state["active_count"].fill_(count)
            self.swing(2.65, 0.03, -0.4)
            self.assertAlmostEqual(self.reward("stepping_gap_descent"), -0.30, places=5)
            self.assertFalse(self.state["rl_5_to_exit_started"].item())

    def test_startup_and_settling_are_exempt(self):
        self.state["startup_hold"].reset(foot_positions=self.robot.site_pos_w)
        self.swing(2.5, 0.24)
        self.assertEqual(self.reward("stepping_swing_height"), 0.0)
        self.state["startup_hold"].steps.fill_(100)
        self.state["startup_hold"].holding.zero_()
        self.state["stage"].fill_(3)
        self.swing(2.5, 0.24)
        self.assertEqual(self.reward("stepping_swing_height"), 0.0)
        self.assertFalse(self.state["rl_5_to_exit_started"].item())


class LowClearanceIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        name = "stepping_low_clearance"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
        self.robot.site_lin_vel_w[0, 3, 0] = 0.15

    def reward(self):
        return float(self.rewards.compute(self.env.step_dt)[0])

    def test_full_control_step_integrates_cost_and_logs_only_the_moving_leg(self):
        self.collect(4)
        self.assertAlmostEqual(self.reward(), -0.08, places=6)
        self.assertAlmostEqual(float(stepping_metric(self.env, key="low_clearance_motion_rr_s")[0]), 0.02)
        self.assertEqual(float(stepping_metric(self.env, key="low_clearance_motion_rl_s")[0]), 0.0)

    def test_loaded_weak_unloaded_and_side_contact_motion_are_all_detected(self):
        for contact in ("loaded", "weak", "unloaded", "side"):
            with self.subTest(contact=contact):
                self.setUp()
                if contact == "weak":
                    self.feet.force[0, 3, 0] = 6.0
                elif contact == "unloaded":
                    self.feet.found[0, 3] = 0.0
                elif contact == "side":
                    self.feet.normal[0, 3] = torch.tensor([-1.0, 0.0, 0.0])
                self.collect(4)
                self.assertAlmostEqual(self.reward(), -0.08, places=6)

    def test_contact_flicker_cannot_clear_the_cost(self):
        for step in range(4):
            self.feet.found[0, 3] = step % 2
            self.collect()
        self.assertAlmostEqual(self.reward(), -0.08, places=6)

    def test_new_control_step_clears_cost_but_keeps_episode_duration(self):
        self.collect(4)
        self.env.common_step_counter += 1
        self.robot.site_lin_vel_w.zero_()
        self.collect(4)
        self.assertEqual(self.reward(), 0.0)
        self.assertAlmostEqual(float(self.state["low_clearance_motion_time"][0, 3]), 0.02)

    def test_body_motion_past_stationary_stance_feet_is_not_dragging(self):
        self.robot.site_lin_vel_w.zero_()
        self.robot.root_link_lin_vel_w[0, 0] = 0.4
        for _ in range(4):
            self.robot.root_link_pos_w[0, 0] += 0.002
            self.collect()
        self.assertEqual(self.reward(), 0.0)

    def test_rotating_sole_site_without_sphere_translation_is_not_dragging(self):
        self.robot.site_ang_vel_w[0, 3, 1] = 10.0
        self.robot.site_lin_vel_w[0, 3, 0] = -0.25
        self.collect(4)
        self.assertEqual(self.reward(), 0.0)

    def test_low_motion_does_not_erase_a_valid_landing_on_another_leg(self):
        self.guard.released.fill_(True)
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.robot.site_pos_w[0, 0] = self.feet.pos[0, 0]
        self.collect(8)
        self.assertTrue(self.state["visited"][0, 0])
        self.assertLess(self.reward(), 0.0)

    def test_startup_hold_and_exit_settling_are_exempt(self):
        self.state["startup_hold"].reset(foot_positions=self.robot.site_pos_w)
        self.collect(4)
        self.assertEqual(self.reward(), 0.0)
        self.setUp()
        self.state["stage"].fill_(3)
        self.collect(4)
        self.assertEqual(self.reward(), 0.0)


class NativeLowClearanceTest(unittest.TestCase):
    def test_native_diagnostics_share_cost_without_a_physics_model(self):
        from sim2sim_all_work.stepping_stones_replay import SteppingStonesReplay
        native = SteppingStonesReplay.__new__(SteppingStonesReplay)
        native.count = 4
        native.model = SimpleNamespace(geom_size=np.full((4, 3), 0.025), opt=SimpleNamespace(timestep=0.005))
        native.data = SimpleNamespace(geom_xpos=np.tile([0.0, 0.0, 0.225], (4, 1)))
        native.foot_geoms = tuple(range(4))
        native.body_id = 4
        native.direction = np.array([1.0, 0.0])
        native.platforms = np.array([[0.0, 0.0, 0.2]])
        native.command_speed = 0.4
        native.body_velocity = np.zeros(6)
        native.foot_velocity = np.zeros((4, 6))
        native.low_clearance_motion_time = np.zeros(4)
        native.settling = native.failed = native.finished = native.fixed_enabled = native.startup_hold_active = False

        def velocity(model, data, obj_type, obj_id, result, local):
            result.fill(0.0)
            if obj_id == 3:
                result[3] = 0.15

        with patch("sim2sim_all_work.stepping_stones_replay.mujoco.mj_objectVelocity", side_effect=velocity):
            native._update_stance_backstroke(np.ones(4, dtype=bool), np.zeros(4), 0.0)
        self.assertAlmostEqual(float(native.low_clearance_cost[3]), 1.0)
        self.assertAlmostEqual(float(native.low_clearance_motion_time[3]), 0.005)
        self.assertEqual(float(native.low_clearance_cost[:3].sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
