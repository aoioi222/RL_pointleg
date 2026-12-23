"""CPU checks for the free-gait stepping-stone contract."""

import unittest
from dataclasses import replace
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

import torch

from mjlab.entity import Entity
from mjlab.managers.reward_manager import RewardManager
from mjlab.utils.lab_api.math import matrix_from_quat
from pointleg.config.stepping_stones import make_stepping_stones_env_cfg
from pointleg.mdp.stepping_stones import (
    LeftFrontFirstStoneSupport,
    _geometry_tables,
    _state,
    collect_stepping_stones_substep,
    free_forward_foot_progress,
    free_support_confirmation,
    hip_pitch_limit_cost,
    knee_min_flexion_cost,
    landing_reach_cost,
    reset_stepping_stones,
    shin_contact_events,
    stance_backstroke_score,
    stepping_metric,
    stepping_stalled,
)
from pointleg.robot_cfg import FOOT_BODY_NAMES, LEG_NAMES, get_robot_cfg, get_robot_crawl_cfg
from pointleg.tests.test_stepping_stones import Robot, Scene
from pointleg.transfer import _TransferEnv


class FreeGaitSupportTest(unittest.TestCase):
    def setUp(self):
        self.surface = torch.full((1, 4), -1, dtype=torch.long)
        self.steps = torch.zeros((1, 4), dtype=torch.long)

    def update(self, surface, effective):
        return free_support_confirmation(
            self.surface, self.steps, torch.tensor([surface]), torch.tensor([effective]), confirm_steps=4,
        )

    def test_any_leg_can_be_first_confirmed_landing(self):
        for leg in range(4):
            self.surface.fill_(-1)
            self.steps.zero_()
            result = torch.zeros((1, 4), dtype=torch.bool)
            surface = [-1, -1, -1, -1]
            effective = [False, False, False, False]
            surface[leg] = leg + 1
            effective[leg] = True
            for _ in range(4):
                result = self.update(surface, effective)
            self.assertTrue(result[0, leg])
            self.assertEqual(int(result.sum()), 1)

    def test_weak_or_shin_loaded_contact_never_confirms(self):
        for _ in range(3):
            self.update([1, -1, -1, -1], [True, False, False, False])
        result = self.update([1, -1, -1, -1], [False, False, False, False])
        self.assertFalse(result.any())
        self.assertEqual(int(self.steps[0, 0]), 0)

    def test_surface_change_requires_a_new_full_confirmation_window(self):
        for _ in range(3):
            self.update([1, -1, -1, -1], [True, False, False, False])
        result = self.update([2, -1, -1, -1], [True, False, False, False])
        self.assertFalse(result.any())
        for _ in range(3):
            result = self.update([2, -1, -1, -1], [True, False, False, False])
        self.assertTrue(result[0, 0])

    def test_forward_progress_rejects_stationary_and_backward_cycles(self):
        confirmed = torch.tensor([[True, True, True, True]])
        frontier = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        body = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        stationary = free_forward_foot_progress(confirmed, torch.tensor([[1.10] * 4]), torch.tensor([0.50]), frontier, body)
        backward = free_forward_foot_progress(confirmed, torch.tensor([[0.95] * 4]), torch.tensor([0.70]), frontier, body)
        forward = free_forward_foot_progress(confirmed, torch.tensor([[1.05] * 4]), torch.tensor([0.51]), frontier, body)
        self.assertFalse(stationary.any())
        self.assertFalse(backward.any())
        self.assertTrue(forward.all())

    def test_hip_pitch_limit_penalizes_both_directions_from_the_same_margin(self):
        angles = torch.deg2rad(torch.tensor([
            [85.0, -85.0, 20.0, 0.0],
            [87.5, 10.0, 74.0, -10.0],
            [-87.5, 10.0, 74.0, -10.0],
            [90.0, -90.0, 70.0, -60.0],
            [95.0, -120.0, 70.0, -60.0],
        ]))
        cost = hip_pitch_limit_cost(angles, maximum_degrees=90.0, margin_degrees=5.0, scale_degrees=5.0)
        torch.testing.assert_close(cost, torch.tensor([0.0, 0.25, 0.25, 1.0, 4.0]))


class FreeGaitConfigurationTest(unittest.TestCase):
    def test_play_can_pin_final_competition_scene_for_exit_diagnostics(self):
        with patch.dict(os.environ, {"POINTLEG_PLAY_COMPETITION_SIX": "1", "POINTLEG_TRACE_RESETS": "1"}):
            play = make_stepping_stones_env_cfg(play=True)
            training = make_stepping_stones_env_cfg()
        with patch.dict(os.environ, {"POINTLEG_PLAY_COMPETITION_SIX": "0"}):
            default_play = make_stepping_stones_env_cfg(play=True)
        generator = play.scene.terrain.terrain_generator
        self.assertEqual((generator.num_rows, generator.num_cols), (1, 1))
        self.assertEqual(generator.difficulty_range, (1.0, 1.0))
        self.assertEqual(generator.sub_terrains["competition_stones"].count_and_gap(1.0), (6, 0.10))
        env = SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(cfg=play.scene.terrain)), device="cpu")
        _, _, _, counts = _geometry_tables(env)
        self.assertEqual(counts.tolist(), [[6]])
        self.assertIn("stepping_resets", play.recorders)
        self.assertFalse(play.events["reset_stepping_stones"].params["randomize_levels"])
        self.assertTrue(default_play.events["reset_stepping_stones"].params["randomize_levels"])
        self.assertEqual(training.scene.terrain.terrain_generator.num_rows, 3)

    def test_free_gait_reward_and_observation_contract(self):
        cfg = make_stepping_stones_env_cfg()
        self.assertEqual(len(cfg.rewards), 60)
        self.assertEqual(cfg.rewards["stepping_exit_front_alignment"].weight, 12.0)
        self.assertEqual(cfg.rewards["stepping_exit_rear_alignment"].weight, 6.0)
        self.assertEqual(cfg.rewards["stepping_hip_abduction_symmetry"].weight, -4.0)
        self.assertEqual(cfg.rewards["stepping_foot_row_alignment"].weight, -4.0)
        self.assertEqual(cfg.rewards["stepping_exit_stance_shape"].weight, -15.0)
        self.assertEqual(cfg.rewards["stepping_exit_support"].weight, -20.0)
        self.assertEqual(cfg.rewards["stepping_exit_stability"].weight, 8.0)
        self.assertIn("stepping_stance_backstroke", cfg.rewards)
        self.assertEqual(cfg.rewards["stepping_low_clearance"].weight, -4.0)
        self.assertEqual(cfg.rewards["stepping_landing_reach"].weight, -3.0)
        self.assertEqual(cfg.rewards["stepping_exit_landing"].weight, 2.0)
        self.assertEqual(cfg.rewards["stepping_body_pitch"].weight, -6.0)
        self.assertIn("stepping_body_pitch_error_deg", cfg.metrics)
        self.assertEqual(cfg.rewards["stepping_route_centerline"].weight, -4.0)
        self.assertIn("stepping_foot_above_spawn_knee", cfg.rewards)
        self.assertEqual(cfg.rewards["stepping_knee_reverse"].weight, -20.0)
        self.assertLess(cfg.rewards["stepping_startup_right_front_support"].weight, 0.0)
        self.assertEqual(cfg.rewards["stepping_hip_pitch_limit"].params["maximum_degrees"], 90.0)
        self.assertNotIn("stepping_hip_backward_limit", cfg.rewards)
        self.assertNotIn("fixed_gait", cfg.observations["actor"].terms)
        self.assertEqual(cfg.commands["twist"].ranges.lin_vel_x, (0.35, 0.45))
        self.assertEqual(cfg.episode_length_s, 30.0)
        terrain = cfg.scene.terrain.terrain_generator.sub_terrains["competition_stones"]
        self.assertEqual([terrain.count_and_gap(level) for level in (0.0, 0.5, 1.0)], [(2, 0.1), (4, 0.1), (6, 0.1)])
        self.assertTrue(cfg.terminations["stepping_timeout"].time_out)
        self.assertNotIn("joint_pos_out_of_limits", cfg.terminations)

    def test_transfer_contract_uses_free_gait_dimensions(self):
        env = _TransferEnv("PointLeg-SteppingStones-v0")
        self.assertEqual((env.actor_observations, env.critic_observations, env.num_actions), (105, 381, 12))


class FreeGaitContactFixture:
    def setUp(self):
        self.cfg = make_stepping_stones_env_cfg()
        scene = Scene(robot=Robot(1, 0.565))
        scene.env_origins = torch.zeros(1, 3)
        scene.terrain = SimpleNamespace(cfg=self.cfg.scene.terrain)
        self.feet = SimpleNamespace(
            found=torch.ones(1, 4),
            pos=torch.tensor([[[0.65, 0.2, 0.2], [0.65, -0.2, 0.2],
                               [0.15, 0.2, 0.2], [0.15, -0.2, 0.2]]]),
            normal=torch.tensor([0.0, 0.0, -1.0]).repeat(1, 4, 1),
            force=torch.tensor([10.0, 0.0, 0.0]).repeat(1, 4, 1),
        )
        self.shin = SimpleNamespace(found=torch.zeros(1, 16), pos=torch.zeros(1, 16, 3),
                                    force=torch.zeros(1, 16, 3))
        scene["stepping_foot_contact"] = SimpleNamespace(
            primary_names=list(FOOT_BODY_NAMES), data=self.feet,
        )
        scene["stepping_shin_contact"] = SimpleNamespace(
            primary_names=[f"{leg}_shin_collision" for leg in LEG_NAMES], data=self.shin,
        )
        self.env = SimpleNamespace(
            scene=scene, num_envs=1, device="cpu", step_dt=0.02, physics_dt=0.005,
            common_step_counter=0, command_manager=SimpleNamespace(
                get_command=lambda name: torch.tensor([[0.4, 0.0, 0.0]]),
            ),
            episode_length_buf=torch.zeros(1, dtype=torch.long),
        )
        self.state = _state(self.env)
        centers, exit_starts, sizes, _ = self.state["geometry_tables"]
        self.state["stone_centers"][0] = centers[0, 0]
        self.state["right_platform_start"][0] = exit_starts[0, 0]
        self.state["stone_half_size"][0] = sizes[0]
        self.state["startup_spawn_z"][0] = 0.565
        scene["robot"].data.root_link_pos_w[0, 0] = 0.33
        scene["robot"].data.site_pos_w.copy_(self.feet.pos)
        self.state["spawn_front_foot_x"][0] = self.feet.pos[0, :, 0].max()
        self.state["spawn_knee_height_w"].fill_(0.40)
        name = "stepping_startup_right_front_support"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
        self.guard = self.state["first_stone_front_support"]
        self.guard.reset(right_front_position=scene["robot"].data.site_pos_w[:, 1])
        self.state["leg_follow"].reset(foot_x=self.feet.pos[..., 0])
        self.state["startup_hold"].reset(foot_positions=self.feet.pos)
        self.state["startup_hold"].steps.fill_(100)
        self.state["startup_hold"].holding.zero_()

    def collect(self, steps=1):
        for _ in range(steps):
            collect_stepping_stones_substep(self.env)


class SwingSpeedIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def test_physics_substeps_charge_only_the_unloaded_rear_leg(self):
        from pointleg.mdp.swing_speed import FOOT_SWING_REFERENCE_MPS, JOINT_SWING_REFERENCE_RADPS

        robot = self.env.scene["robot"].data
        rr_ids = [self.state[key][3] for key in ("hip_abduction_ids", "hip_pitch_ids", "knee_ids")]
        robot.joint_vel[:, rr_ids] = torch.tensor(JOINT_SWING_REFERENCE_RADPS) * 1.6
        robot.site_lin_vel_w[:, 3, 0] = FOOT_SWING_REFERENCE_MPS * 1.6
        self.feet.found[:, 3] = 0
        names = ("stepping_swing_joint_speed", "stepping_swing_foot_speed")
        manager = RewardManager({name: self.cfg.rewards[name] for name in names}, self.env)
        self.collect(4)
        self.assertAlmostEqual(float(manager.compute(0.02)[0]), -0.40, places=5)
        self.env.common_step_counter += 1
        self.feet.found[:, 3] = 1
        self.collect(4)
        self.assertEqual(float(manager.compute(0.02)[0]), 0.0)


class StartupFrontSupportTest(FreeGaitContactFixture, unittest.TestCase):
    def test_left_front_and_hind_legs_can_lift_but_right_front_unloading_is_charged(self):
        self.collect()
        self.feet.found[0, [0, 2, 3]] = 0
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.env.common_step_counter += 1
        self.feet.force[0, 1, 0] = 6.0
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]),
                               self.cfg.rewards["stepping_startup_right_front_support"].weight * 0.02 - 2.0, places=5)
        self.assertFalse(self.state["failure"].any())

    def test_first_stone_requires_full_load_window_then_right_front_is_free(self):
        self.collect()
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.collect(7)
        self.assertFalse(self.guard.released.item())
        self.collect()
        self.assertTrue(self.guard.released.item())
        self.env.common_step_counter += 1
        self.feet.found.zero_()
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_side_contact_weak_load_shin_support_or_another_stone_cannot_release(self):
        for invalid in ("weak", "side", "shin", "other_stone", "other_leg"):
            with self.subTest(invalid=invalid):
                self.setUp()
                self.collect()
                self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
                if invalid == "weak":
                    self.feet.force[0, 0, 0] = 7.0
                elif invalid == "side":
                    self.feet.normal[0, 0] = torch.tensor([1.0, 0.0, 0.0])
                elif invalid == "shin":
                    self.shin.found[0, 0] = 1
                    self.shin.pos[0, 0] = self.feet.pos[0, 0]
                    self.shin.force[0, 0, 2] = -9.0
                elif invalid == "other_stone":
                    self.feet.pos[0, 0] = self.state["stone_centers"][0, 1]
                else:
                    self.feet.pos[0, 2] = self.feet.pos[0, 0]
                    self.feet.pos[0, 0] = torch.tensor([0.65, 0.2, 0.2])
                self.collect(12)
                self.assertFalse(self.guard.released.item())
                self.env.common_step_counter += 1
                self.feet.found[0, 1] = 0
                self.collect(4)
                self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]),
                                       self.cfg.rewards["stepping_startup_right_front_support"].weight * 0.02 - 2.0, places=5)

    def test_weak_contact_interrupts_left_front_confirmation(self):
        self.collect()
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.collect(7)
        self.feet.force[0, 0, 0] = 7.0
        self.collect()
        self.feet.force[0, 0, 0] = 10.0
        self.collect(7)
        self.assertFalse(self.guard.released.item())
        self.collect()
        self.assertTrue(self.guard.released.item())

    def test_initial_contact_grace_is_bounded_even_without_any_right_front_load(self):
        self.feet.found[0, 1] = 0
        self.collect(19)
        self.assertEqual(float(self.guard.violation_time_s[0]), 0.0)
        self.collect()
        self.assertGreater(float(self.guard.violation_time_s[0]), 0.0)
        self.assertFalse(self.guard.released.item())

    def test_partial_reset_preserves_other_environments(self):
        guard = LeftFrontFirstStoneSupport(2, "cpu")
        guard.reset(right_front_position=torch.tensor([[0.65, -0.2, 0.2], [4.65, -0.2, 0.2]]))
        surface = torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]])
        support = torch.ones(2, 4, dtype=torch.bool)
        active = torch.ones(2, dtype=torch.bool)
        guard.update(surface, support, support, active, 0.005)
        support[1, 1] = False
        guard.update(surface, support, support, active, 0.005)
        second_time = guard.violation_time_s[1].clone()
        guard.reset(torch.tensor([0]))
        self.assertFalse(guard.released.any())
        self.assertFalse(guard.right_front_ready[0])
        self.assertTrue(guard.right_front_ready[1])
        self.assertEqual(guard.violation_time_s[1], second_time)
        self.assertTrue(guard.violation_active[1])
        self.assertEqual(int(guard.early_steps[1]), 1)
        self.assertEqual(int(guard.early_steps[0]), 0)
        self.assertTrue(torch.isnan(guard.right_front_start_position[0]).all())
        torch.testing.assert_close(guard.right_front_start_position[1], torch.tensor([4.65, -0.2, 0.2]))

    def test_short_support_loss_is_integrated_by_physical_duration(self):
        self.collect()
        self.env.common_step_counter += 1
        self.feet.found[0, 1] = 0
        self.collect(2)
        self.feet.found[0, 1] = 1
        self.collect(2)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]),
                               self.cfg.rewards["stepping_startup_right_front_support"].weight * 0.01 - 2.0, places=5)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_swing_before_first_contact_ends_spawn_grace_immediately(self):
        self.feet.found[0, 1] = 0
        self.env.scene["robot"].data.site_pos_w[0, 1, 2] += 0.015
        self.collect()
        self.assertLess(float(self.guard.age_s[0]), 0.10)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -2.06, places=5)
        self.assertEqual(int(self.guard.early_steps[0]), 1)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.24, places=5)
        self.assertEqual(int(self.guard.early_steps[0]), 1)

    def test_horizontal_reach_ends_grace_but_small_spawn_settling_does_not(self):
        self.feet.found[0, 1] = 0
        position = self.env.scene["robot"].data.site_pos_w[0, 1]
        position[2] -= 0.002
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.env.common_step_counter += 1
        position[0] += 0.025
        self.collect()
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -2.06, places=5)

    def test_left_front_confirmation_ends_an_existing_right_front_charge(self):
        self.collect()
        self.feet.found[0, 1] = 0
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.collect(8)
        self.assertTrue(self.guard.released.item())
        self.assertFalse(self.guard.violation_active.item())
        self.assertEqual(int(self.guard.early_steps.item()), 1)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_landing_on_another_surface_before_release_is_still_a_violation(self):
        self.collect()
        self.feet.pos[0, 1] = self.state["stone_centers"][0, 1]
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -2.24, places=5)
        self.assertTrue(self.guard.violation_active.item())

    def test_a_second_swing_after_confirmed_entry_recovery_is_a_new_event(self):
        self.collect()
        self.feet.found[0, 1] = 0
        self.collect()
        self.feet.found[0, 1] = 1
        self.collect(8)
        self.assertFalse(self.guard.violation_active.item())
        self.env.common_step_counter += 1
        self.feet.found[0, 1] = 0
        self.collect()
        self.assertEqual(int(self.guard.early_steps[0]), 2)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -2.06, places=5)

    def test_missed_first_stone_expires_after_right_front_confirms_second(self):
        self.collect()
        self.feet.found[0, 1] = 0
        self.collect(4)
        self.feet.found[0, 1] = 1
        self.collect(4)
        self.feet.pos[0, 1] = self.state["stone_centers"][0, 1]
        self.collect(4)
        self.assertTrue(self.guard.violation_active.item())
        self.collect(4)
        self.assertFalse(self.guard.violation_active.item())
        self.assertTrue(self.guard.expired.item())
        self.assertFalse(self.guard.released.item())
        self.env.common_step_counter += 1
        self.feet.found[0, 1] = 0
        self.collect(4)
        self.assertEqual(self.rewards.compute(0.02).item(), 0.0)

    def test_wait_is_bounded_and_expiry_does_not_count_as_a_landing(self):
        guard = LeftFrontFirstStoneSupport(2, "cpu")
        surface = torch.zeros(2, 4, dtype=torch.long)
        support = torch.ones_like(surface, dtype=torch.bool)
        support[:, 1] = False
        active = torch.ones(2, dtype=torch.bool)
        for _ in range(201):
            guard.update(surface, support, support, active, 0.005)
        self.assertTrue(guard.expired.all())
        self.assertFalse(guard.released.any())
        self.assertFalse(guard.violation_active.any())
        guard.reset(torch.tensor([0]))
        self.assertEqual(guard.waiting.tolist(), [True, False])


class BodyForwardProgressTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.state["body_frontier_x"].copy_(self.robot.root_link_pos_w[:, 0])
        self.state["stall_anchor_x"].copy_(self.robot.root_link_pos_w[:, 0])

    def reward(self, name):
        return RewardManager({name: self.cfg.rewards[name]}, self.env)

    def move(self, speed, control_steps):
        self.robot.root_link_lin_vel_w[:, 0] = speed
        for _ in range(control_steps):
            self.env.common_step_counter += 1
            self.env.episode_length_buf += 1
            for _ in range(4):
                self.robot.root_link_pos_w[:, 0] += speed * self.env.physics_dt
                self.collect()

    def test_body_advance_can_earn_speed_reward_after_foot_progress_expires(self):
        self.env.episode_length_buf.fill_(100)
        self.state["foot_progress_age"].fill_(2.0)
        self.move(0.20, 1)
        self.assertGreater(float(self.state["body_progress_pulse"][0]), 0.0)
        self.assertGreater(float(self.state["foot_progress_age"][0]), 1.0)
        reward = self.reward("stepping_forward_velocity").compute(0.02)
        self.assertAlmostEqual(float(reward[0]), 0.12, places=5)

    def test_motion_below_the_previous_frontier_does_not_unlock_positive_reward(self):
        self.env.episode_length_buf.fill_(100)
        self.state["foot_progress_age"].fill_(2.0)
        self.state["body_frontier_x"] += 0.10
        self.move(0.20, 1)
        self.assertEqual(float(self.state["body_progress_pulse"][0]), 0.0)
        self.assertEqual(float(self.reward("stepping_forward_velocity").compute(0.02)[0]), 0.0)

    def test_shin_borrow_or_single_support_blocks_positive_but_retains_backward_cost(self):
        self.env.episode_length_buf.fill_(100)
        self.state["foot_progress_age"].fill_(2.0)
        self.state["body_progress_pulse"].fill_(0.004)
        self.state["effective_support"].fill_(True)
        self.state["shin_support_this_step"].fill_(True)
        rewards = self.reward("stepping_forward_velocity")
        self.robot.root_link_lin_vel_w[:, 0] = 0.20
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)
        self.robot.root_link_lin_vel_w[:, 0] = -0.10
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -0.09, places=5)
        self.state["shin_support_this_step"].zero_()
        self.state["effective_support"][:, 1:] = False
        self.robot.root_link_lin_vel_w[:, 0] = 0.20
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)

    def test_slow_progress_is_penalized_even_when_it_keeps_refreshing_the_anchor(self):
        self.move(0.08, 100)
        self.assertLess(float(self.state["stall_age"][0]), 0.30)
        self.assertAlmostEqual(float(self.state["body_progress_speed_mps"][0]), 0.08, places=3)
        reward = self.reward("stepping_body_stall").compute(0.02)
        self.assertAlmostEqual(float(reward[0]), -0.293333, places=3)

    def test_commanded_forward_speed_has_no_low_speed_cost(self):
        self.move(0.40, 50)
        self.assertEqual(float(self.reward("stepping_body_stall").compute(0.02)[0]), 0.0)

    def test_revisiting_old_positions_does_not_sustain_progress_speed(self):
        self.move(0.20, 10)
        self.assertGreater(float(self.state["body_progress_speed_mps"][0]), 0.10)
        for _ in range(5):
            self.move(-0.20, 5)
            self.move(0.20, 5)
        self.assertLess(float(self.state["body_progress_speed_mps"][0]), 0.002)

    def test_low_speed_cost_uses_the_existing_startup_grace_and_ramp(self):
        self.env.episode_length_buf.fill_(10)
        rewards = self.reward("stepping_body_stall")
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)
        self.env.episode_length_buf.fill_(22)
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -20.0 * (0.44 - 0.30) / 0.30 * 0.02, places=5)
        self.env.episode_length_buf.fill_(30)
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -0.40, places=5)


class StanceBackstrokeScoreTest(unittest.TestCase):
    def setUp(self):
        self.body = torch.tensor([[0.4, 0.0, 0.0]])
        self.feet = torch.zeros(1, 4, 3)
        self.support = torch.tensor([[False, True, True, True]])
        self.command = torch.tensor([0.4])
        self.progress = torch.tensor([0.4])
        self.active = torch.tensor([True])
        self.shin = torch.tensor([False])

    def score(self):
        return float(stance_backstroke_score(
            self.body, self.feet, self.support, self.command, self.progress, self.active, self.shin,
        )[0])

    def test_stationary_stance_feet_allow_the_body_to_advance(self):
        self.assertAlmostEqual(self.score(), 1.0, places=6)
        self.body[0, 0] = 0.2
        self.progress.fill_(0.2)
        self.assertAlmostEqual(self.score(), 0.5, places=6)

    def test_two_three_and_four_stance_feet_have_the_same_normalization(self):
        for count in (2, 3, 4):
            self.support.zero_()
            self.support[0, :count] = True
            self.assertAlmostEqual(self.score(), 1.0, places=6)

    def test_single_support_is_not_rewarded(self):
        self.support[0, 1:3] = False
        self.assertEqual(self.score(), 0.0)

    def test_airborne_foot_motion_does_not_change_the_score(self):
        self.feet[0, 0] = torch.tensor([-3.0, 2.0, 4.0])
        self.assertAlmostEqual(self.score(), 1.0, places=6)

    def test_returning_to_an_old_body_position_cannot_pay(self):
        self.progress.zero_()
        self.assertEqual(self.score(), 0.0)

    def test_backstroke_is_capped_by_real_new_body_progress(self):
        self.feet[:, :, 0] = -0.04
        self.progress.fill_(0.1)
        self.assertAlmostEqual(self.score(), 0.25, places=6)

    def test_dragging_feet_backward_while_body_is_static_is_penalized(self):
        self.body.zero_()
        self.progress.zero_()
        self.feet[:, :, 0] = -0.2
        self.assertAlmostEqual(self.score(), -1.0, places=6)

    def test_forward_and_sideways_world_sliding_are_also_penalized(self):
        for axis in (0, 1):
            self.feet.zero_()
            self.feet[:, :, axis] = 0.2
            self.assertAlmostEqual(self.score(), -1.0, places=6)

    def test_sideways_relative_motion_reduces_alignment_quality(self):
        self.body[0, 1] = 0.30
        self.assertAlmostEqual(self.score(), math.exp(-4.0), places=6)

    def test_body_rotation_without_translation_cannot_create_a_score(self):
        self.body.zero_()
        self.progress.zero_()
        self.assertEqual(self.score(), 0.0)

    def test_shin_borrowing_and_settling_are_exempt(self):
        self.shin.fill_(True)
        self.assertEqual(self.score(), 0.0)
        self.shin.zero_()
        self.active.zero_()
        self.assertEqual(self.score(), 0.0)

    def test_stopped_or_invalid_commands_and_body_velocity_are_finite_zero(self):
        for command in (0.0, float("nan")):
            self.command.fill_(command)
            self.assertEqual(self.score(), 0.0)
        self.command.fill_(0.4)
        self.body[0, 0] = float("nan")
        self.assertEqual(self.score(), 0.0)


class StanceBackstrokeIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.state["body_frontier_x"].copy_(self.robot.root_link_pos_w[:, 0])
        self.rewards = RewardManager({"stepping_stance_backstroke": self.cfg.rewards["stepping_stance_backstroke"]}, self.env)

    def move_substeps(self, count):
        self.robot.root_link_lin_vel_w[:, 0] = 0.4
        for _ in range(count):
            self.robot.root_link_pos_w[:, 0] += 0.4 * self.env.physics_dt
            self.collect()

    def test_loading_must_be_confirmed_for_forty_milliseconds(self):
        self.move_substeps(7)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.move_substeps(1)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 0.02, places=5)

    def test_full_control_step_integration_and_next_step_clearing(self):
        self.collect(8)
        self.env.common_step_counter += 1
        self.move_substeps(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 0.08, places=5)
        self.env.common_step_counter += 1
        self.robot.root_link_lin_vel_w.zero_()
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_sphere_center_velocity_removes_the_rotating_sole_site_offset(self):
        self.collect(8)
        self.robot.site_ang_vel_w[:, :, 1] = 10.0
        self.robot.site_lin_vel_w[:, :, 0] = -0.25
        self.env.common_step_counter += 1
        self.move_substeps(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 0.08, places=5)

    def test_world_sliding_is_charged_during_confirmed_stance(self):
        self.collect(8)
        self.robot.site_lin_vel_w[:, :, 0] = 0.1
        self.env.common_step_counter += 1
        self.move_substeps(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.08, places=5)

    def test_weak_load_and_side_contact_never_enter_confirmed_stance(self):
        for invalid in ("weak", "side"):
            with self.subTest(invalid=invalid):
                self.setUp()
                if invalid == "weak":
                    self.feet.force[:, :, 0] = 7.0
                else:
                    self.feet.normal[:, :, 2] = 0.0
                self.move_substeps(12)
                self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)


class LandingReachTest(FreeGaitContactFixture, unittest.TestCase):
    def sample(self, foot_x=0.45, hip_x=0.0, foot_z=0.38, supported=False):
        hips = torch.tensor([[[hip_x, 0.0, 0.67]] * 4])
        feet = torch.tensor([[[foot_x, 0.0, foot_z]] * 4])
        return landing_reach_cost(
            hips, feet, torch.full((1, 4), 0.5512), torch.tensor([0.20]),
            torch.full((1, 4), supported),
        )

    def test_recorded_overreach_is_penalized_and_body_following_or_foot_retraction_helps(self):
        bad, _ = self.sample()
        followed, _ = self.sample(hip_x=0.10)
        retracted, _ = self.sample(foot_x=0.35)
        self.assertGreater(float(bad[0]), 1.0)
        self.assertLess(float(followed[0]), float(bad[0]))
        torch.testing.assert_close(followed, retracted)

    def test_lifting_or_lowering_the_foot_cannot_change_projected_landing_reach(self):
        high, _ = self.sample(foot_z=0.50)
        low, _ = self.sample(foot_z=0.20)
        torch.testing.assert_close(high, low)
        safe, _ = self.sample(foot_x=0.20, foot_z=0.50)
        self.assertEqual(float(safe[0]), 0.0)

    def test_confirmed_support_is_exempt_and_cost_has_a_cap(self):
        cost, excess = self.sample(supported=True)
        self.assertEqual(float(cost[0]), 0.0)
        self.assertEqual(float(excess[0]), 0.0)
        cost, _ = self.sample(foot_x=2.0)
        self.assertEqual(float(cost[0]), 2.0)

    def test_ground_height_and_world_translation_are_handled_together(self):
        hips = torch.tensor([[[0.0, 0.0, 0.67]] * 4])
        feet = torch.tensor([[[0.45, 0.0, 0.38]] * 4])
        reach = torch.full((1, 4), 0.5512)
        support = torch.zeros(1, 4, dtype=torch.bool)
        expected, _ = landing_reach_cost(hips, feet, reach, torch.tensor([0.20]), support)
        shift = torch.tensor([4.0, -2.0, 3.0])
        actual, _ = landing_reach_cost(hips + shift, feet + shift, reach, torch.tensor([3.20]), support)
        torch.testing.assert_close(actual, expected)

    def test_physics_substep_cost_is_integrated_and_clears_next_control_step(self):
        self.state["max_leg_reach"].fill_(0.55)
        robot = self.env.scene["robot"].data
        robot.body_link_pos_w[:, self.state["hip_body_ids"]] = torch.tensor([0.0, 0.0, 0.60])
        name = "stepping_landing_reach"
        rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
        self.feet.found[0, 0] = 0
        self.collect()
        self.feet.found[0, 0] = 1
        self.collect(3)
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -0.03, places=6)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)


class ExitLandingTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.state["visited"][0, :2] = True
        name = "stepping_exit_landing"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)

    def place_on_exit(self, leg):
        self.feet.pos[0, leg] = torch.tensor([float(self.state["right_platform_start"][0]) + 0.10, 0.20, 0.20])

    def test_each_leg_earns_a_single_landing_event_after_eighty_ms(self):
        total = 0.0
        for leg in range(4):
            self.env.common_step_counter += 1
            self.place_on_exit(leg)
            self.collect(15)
            self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
            self.collect()
            total += float(self.rewards.compute(0.02)[0])
            self.env.common_step_counter += 1
            self.collect(8)
            self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertAlmostEqual(total, 8.0, places=5)

    def test_weak_side_or_shin_contacts_do_not_count(self):
        for invalid in ("weak", "side", "shin"):
            with self.subTest(invalid=invalid):
                self.setUp()
                self.place_on_exit(0)
                if invalid == "weak":
                    self.feet.force[0, 0, 0] = 6.0
                elif invalid == "side":
                    self.feet.normal[0, 0] = torch.tensor([1.0, 0.0, 0.0])
                else:
                    self.shin.found[0, 0] = 1
                    self.shin.pos[0, 0] = self.feet.pos[0, 0]
                    self.shin.force[0, 0, 2] = -9.0
                self.collect(20)
                self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
                self.assertFalse(self.state["exit_rewarded"].any())

    def test_cover_must_be_complete_and_a_still_supported_early_arrival_can_then_earn(self):
        self.state["visited"].zero_()
        self.place_on_exit(0)
        self.collect(20)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.state["visited"][0, :2] = True
        self.env.common_step_counter += 1
        self.collect()
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 2.0, places=5)

    def test_repeated_exit_touchdowns_do_not_pay_again(self):
        self.place_on_exit(0)
        self.collect(16)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 2.0, places=5)
        self.env.common_step_counter += 1
        self.feet.found[0, 0] = 0
        self.collect(4)
        self.feet.found[0, 0] = 1
        self.collect(16)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)


class UnsupportedFootTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        name = "stepping_no_foot_progress"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)

    def advance(self, control_steps):
        for _ in range(control_steps):
            self.env.common_step_counter += 1
            self.collect(4)

    def test_normal_short_swing_is_unpenalized(self):
        self.feet.found[0, 0] = 0
        self.advance(30)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertAlmostEqual(float(self.state["foot_unloaded_time"][0, 0]), 0.60, places=5)

    def test_other_leg_progress_does_not_clear_the_hover_diagnostic(self):
        self.feet.found[0, 0] = 0
        robot = self.env.scene["robot"].data
        for step in range(61):
            if step % 10 == 0:
                self.feet.pos[0, 2, 0] += 0.06
                robot.root_link_pos_w[0, 0] += 0.02
            self.advance(1)
        self.assertGreater(int(self.state["foot_progress_count"][0, 2]), 0)
        self.assertLess(float(self.state["foot_progress_age"][0]), 0.25)
        self.assertGreater(float(self.state["foot_unloaded_time"][0, 0]), 1.20)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertGreater(float(stepping_metric(self.env, key="peak_foot_unloaded_fl_s")[0]), 1.20)

    def test_weak_contact_or_brief_touch_cannot_clear_the_timer(self):
        self.feet.found[0, 0] = 0
        self.advance(65)
        self.feet.found[0, 0] = 1
        self.feet.force[0, 0, 0] = 6.0
        self.advance(2)
        self.assertGreater(float(self.state["foot_unloaded_time"][0, 0]), 1.30)
        self.feet.force[0, 0, 0] = 10.0
        self.collect(7)
        self.assertGreater(float(self.state["foot_unloaded_time"][0, 0]), 1.30)
        self.collect()
        self.assertEqual(float(self.state["foot_unloaded_time"][0, 0]), 0.0)

    def test_all_four_legs_use_independent_timers(self):
        for leg in range(4):
            with self.subTest(leg=leg):
                self.setUp()
                self.feet.found[0, leg] = 0
                self.advance(65)
                self.state["foot_progress_age"].zero_()
                self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
                supported_legs = [index for index in range(4) if index != leg]
                self.assertTrue((self.state["foot_unloaded_time"][0, supported_legs] == 0).all())

    def test_settling_is_exempt(self):
        self.feet.found[0, 0] = 0
        self.advance(65)
        self.state["stage"].fill_(3)
        self.advance(1)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertFalse(self.state["foot_unloaded_time"].any())

    def test_static_body_with_three_support_feet_is_already_penalized(self):
        self.feet.found[0, 0] = 0
        self.state["stall_anchor_x"].fill_(float(self.env.scene["robot"].data.root_link_pos_w[0, 0]))
        names = ("stepping_forward_velocity", "stepping_body_progress", "stepping_cover",
                 "stepping_body_stall", "stepping_no_foot_progress")
        manager = RewardManager({name: self.cfg.rewards[name] for name in names}, self.env)
        self.advance(80)
        self.assertEqual(int(self.state["effective_support"].sum()), 3)
        self.assertAlmostEqual(float(manager.compute(0.02)[0]), -0.64, places=5)
        self.assertFalse(stepping_stalled(self.env, timeout_s=2.5).item())
        self.advance(45)
        self.assertTrue(stepping_stalled(self.env, timeout_s=2.5).item())


    def test_slow_airborne_motion_cannot_refresh_confirmed_foot_progress(self):
        self.feet.found[0, 0] = 0
        self.advance(8)
        count = self.state["foot_progress_count"].clone()
        for _ in range(65):
            self.env.scene["robot"].data.site_pos_w[0, 0, 0] += 0.001
            self.advance(1)
        torch.testing.assert_close(self.state["foot_progress_count"], count)
        self.assertGreater(float(self.state["foot_progress_age"][0]), 1.2)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.24, places=5)
        self.advance(52)
        self.assertTrue(stepping_stalled(self.env, timeout_s=2.5).item())


class TimeoutFailureTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.env.reset_terminated = torch.zeros(1, dtype=torch.bool)
        self.env.reset_time_outs = torch.zeros(1, dtype=torch.bool)
        self.flags = {name: torch.zeros(1, dtype=torch.bool) for name in (
            "stepping_failed", "stepping_stalled", "stepping_settle_timeout", "stepping_timeout",
        )}
        self.env.termination_manager = SimpleNamespace(
            active_terms=list(self.flags), get_term=lambda name: self.flags[name],
        )
        self.rewards = RewardManager({"stepping_failure": self.cfg.rewards["stepping_failure"]}, self.env)

    def test_episode_timeout_is_charged_and_remains_a_truncation(self):
        self.env.reset_time_outs.fill_(True)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -100.0, places=5)
        self.assertFalse(self.env.reset_terminated.any())
        self.assertTrue(self.env.reset_time_outs.all())
        self.assertEqual(float(stepping_metric(self.env, "failure")[0]), 1.0)
        self.assertEqual(float(stepping_metric(self.env, "timeout_failure")[0]), 1.0)

    def test_stall_and_settle_timeouts_are_each_charged_once(self):
        for name in ("stepping_stalled", "stepping_settle_timeout"):
            with self.subTest(name=name):
                self.setUp()
                self.env.reset_terminated.fill_(True)
                self.flags[name].fill_(True)
                self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -100.0, places=5)

    def test_physical_failure_keeps_its_base_penalty(self):
        self.env.reset_terminated.fill_(True)
        self.state["failure"].fill_(True)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -50.0, places=5)

    def test_overlapping_failure_flags_do_not_multiply_the_timeout_charge(self):
        self.env.reset_time_outs.fill_(True)
        self.env.reset_terminated.fill_(True)
        self.state["failure"].fill_(True)
        for flag in self.flags.values():
            flag.fill_(True)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -100.0, places=5)

    def test_success_at_the_deadline_is_not_a_timeout_failure(self):
        self.env.reset_time_outs.fill_(True)
        self.env.reset_terminated.fill_(True)
        self.state["success"].fill_(True)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertEqual(float(stepping_metric(self.env, "failure")[0]), 0.0)

    def test_nonterminal_step_is_not_charged(self):
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)


class ShinContactEventTest(unittest.TestCase):
    def setUp(self):
        self.loaded = torch.zeros(2, 4, dtype=torch.long)
        self.released = torch.zeros_like(self.loaded)
        self.latched = torch.zeros(2, 4, dtype=torch.bool)
        self.force = torch.zeros(2, 4)

    def collect(self, steps=1):
        count = torch.zeros(2, 4, dtype=torch.long)
        for _ in range(steps):
            count += shin_contact_events(self.force, self.loaded, self.released, self.latched, 0.005)
        return count

    def test_brush_or_short_moderate_contact_is_not_an_event(self):
        self.force[0, 0] = 7.9
        self.assertFalse(self.collect(20).any())
        self.force[0, 0] = 8.0
        self.assertFalse(self.collect(3).any())
        self.force.zero_()
        self.assertFalse(self.collect(4).any())

    def test_continuous_contact_is_counted_once_per_leg(self):
        self.force[0, 2] = 10.0
        self.force[1, 1] = 10.0
        self.assertFalse(self.collect(3).any())
        events = self.collect(1)
        self.assertEqual(int(events.sum()), 2)
        self.assertTrue(events[0, 2])
        self.assertTrue(events[1, 1])
        self.assertFalse(self.collect(20).any())

    def test_impact_needs_confirmed_release_before_another_charge(self):
        self.force[0, 0] = 25.0
        self.assertEqual(int(self.collect().sum()), 1)
        self.force.zero_()
        self.collect(3)
        self.force[0, 0] = 25.0
        self.assertFalse(self.collect().any())
        self.force.zero_()
        self.collect(4)
        self.force[0, 0] = 25.0
        self.assertEqual(int(self.collect().sum()), 1)


class ShinCollisionRewardTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.rewards = RewardManager({"stepping_shin_stone": self.cfg.rewards["stepping_shin_stone"]}, self.env)
        self.shin.found[0, 0] = 1
        self.shin.pos[0, 0] = torch.tensor([0.80, 0.0, 0.20])

    def test_lateral_impact_adds_five_points_without_repeated_events(self):
        self.shin.force[0, 0, 0] = 30.0
        self.collect()
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -5.04, places=5)
        self.assertEqual(float(self.state["shin_contact_events"][0]), 1.0)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.16, places=5)
        self.assertEqual(float(self.state["shin_contact_events"][0]), 1.0)

    def test_force_outside_the_raised_surfaces_cannot_charge_a_collision(self):
        self.shin.pos[0, 0, 2] = 0.50
        self.shin.force[0, 0, 0] = 30.0
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertEqual(float(self.state["shin_contact_events"][0]), 0.0)


class RouteCenterlineTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.name = "stepping_route_centerline"
        self.rewards = RewardManager({self.name: self.cfg.rewards[self.name]}, self.env)
        self.robot = self.env.scene["robot"].data

    def value(self, yaw_deg, lateral_m):
        self.robot.heading_w[0] = math.radians(yaw_deg)
        self.robot.root_link_pos_w[0, 1] = lateral_m
        return float(self.rewards.compute(0.02)[0])

    def test_deadbands_and_both_yaw_directions(self):
        self.assertEqual(self.value(0, 0), 0.0)
        self.assertEqual(self.value(5, 0.02), 0.0)
        for angle in (-20, 20, 340):
            self.assertAlmostEqual(self.value(angle, 0.0), -0.08, places=5)

    def test_left_right_offset_and_shifted_world_origin(self):
        self.env.scene.env_origins[0, 1] = 4.0
        self.state["stone_centers"][0, :2, 1] = torch.tensor([0.3, -0.1])
        for offset in (-0.10, 0.10):
            self.assertAlmostEqual(self.value(0, 4.1 + offset), -0.08, places=5)
        self.assertEqual(self.value(0, 4.1), 0.0)

    def test_settling_success_and_failure_are_exempt(self):
        for field in ("stage", "failure", "success"):
            original = self.state[field].clone()
            self.state[field].fill_(3 if field == "stage" else True)
            self.assertEqual(self.value(20, 0.10), 0.0)
            self.state[field].copy_(original)

    def test_standing_still_cannot_collect_positive_alignment_reward(self):
        self.robot.root_link_lin_vel_w.zero_()
        self.assertEqual(self.value(0, 0), 0.0)
        self.assertLess(self.value(15, 0), 0.0)


class BodyPitchTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        name = "stepping_body_pitch"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
        self.robot = self.env.scene["robot"].data

    def value(self, pitch_degrees, roll_degrees=0.0):
        pitch = math.radians(pitch_degrees)
        roll = math.radians(roll_degrees)
        self.robot.projected_gravity_b[0] = torch.tensor([
            math.sin(pitch), -math.sin(roll) * math.cos(pitch), -math.cos(roll) * math.cos(pitch),
        ])
        return float(self.rewards.compute(0.02)[0])

    def test_horizontal_deadband_and_both_pitch_directions(self):
        for angle in (0.0, -3.0, 3.0):
            self.assertAlmostEqual(self.value(angle), 0.0)
        for angle in (-9.0, 9.0):
            self.assertAlmostEqual(self.value(angle), -0.03, places=6)
        for angle in (-60.0, -15.0, 15.0, 60.0):
            self.assertAlmostEqual(self.value(angle), -0.12, places=6)

    def test_roll_and_heading_do_not_change_pitch_cost(self):
        for yaw in (-120.0, 0.0, 90.0):
            self.robot.heading_w[0] = math.radians(yaw)
            for roll in (-30.0, 0.0, 30.0):
                self.assertAlmostEqual(self.value(0.0, roll), 0.0)
                self.assertAlmostEqual(self.value(9.0, roll), -0.03, places=6)

    def test_six_stone_settling_increases_nose_down_cost_even_when_stationary(self):
        self.robot.root_link_lin_vel_w.zero_()
        self.state["active_count"].fill_(6)
        self.state["stage"].fill_(2)
        self.assertAlmostEqual(self.value(15.0), -0.12, places=6)
        self.state["stage"].fill_(3)
        self.assertAlmostEqual(self.value(15.0), -0.60, places=6)
        self.assertAlmostEqual(self.value(-15.0), -0.12, places=6)
        self.assertEqual(self.value(0.0), 0.0)
        self.state["active_count"].fill_(4)
        self.assertAlmostEqual(self.value(15.0), -0.12, places=6)

    def test_terminal_and_nonfinite_samples_do_not_emit_rewards(self):
        for field in ("failure", "success"):
            self.state[field].fill_(True)
            self.assertEqual(self.value(15.0), 0.0)
            self.state[field].fill_(False)
        self.env.reset_terminated = torch.ones(1, dtype=torch.bool)
        self.assertEqual(self.value(15.0), 0.0)
        self.env.reset_terminated.zero_()
        self.robot.projected_gravity_b.fill_(float("nan"))
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_pitch_metric_reports_absolute_degrees(self):
        self.value(-12.0, 20.0)
        self.assertAlmostEqual(float(stepping_metric(self.env, key="body_pitch_error_deg")[0]), 12.0, places=5)


class KneeFlexionTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.angles = self.env.scene["robot"].data.joint_pos
        self.knees = self.state["knee_ids"]
        self.angles[:, self.knees] = torch.deg2rad(torch.tensor(-30.0))
        name = "stepping_knee_reverse"
        self.rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)

    def test_minimum_flexion_and_normal_standing_are_unpenalized(self):
        self.angles[:, self.knees] = torch.deg2rad(torch.tensor([-20.0, -80.0, -60.0, -30.0]))
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertEqual(float(self.state["knee_nonpositive_time_s"][0]), 0.0)

    def test_positive_flexion_below_minimum_is_penalized(self):
        self.angles[0, self.knees[0]] = torch.deg2rad(torch.tensor(-10.0))
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.025)
        self.assertEqual(float(self.state["knee_nonpositive_time_s"][0]), 0.0)

    def test_exactly_straight_is_penalized(self):
        self.angles[0, self.knees[0]] = 0.0
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.1)

    def test_all_four_knees_are_checked_in_stance_and_swing(self):
        for leg in range(4):
            for supported in (True, False):
                with self.subTest(leg=leg, supported=supported):
                    self.env.common_step_counter += 1
                    self.angles[:, self.knees] = torch.deg2rad(torch.tensor(-30.0))
                    self.angles[0, self.knees[leg]] = torch.deg2rad(torch.tensor(5.0))
                    self.feet.found[0, leg] = float(supported)
                    self.collect(4)
                    self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.4)
                    self.feet.found[0, leg] = 1.0

    def test_short_reverse_is_charged_and_recovery_clears_next_control_step(self):
        self.angles[0, self.knees[3]] = torch.deg2rad(torch.tensor(5.0))
        self.collect()
        self.angles[0, self.knees[3]] = torch.deg2rad(torch.tensor(-30.0))
        self.collect(3)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.1)
        self.assertAlmostEqual(float(self.state["knee_nonpositive_time_s"][0]), 0.005)
        self.assertAlmostEqual(float(self.state["peak_knee_reverse_deg"][0]), 5.0, places=5)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)

    def test_settling_is_penalized_without_a_knee_termination(self):
        self.state["stage"].fill_(3)
        self.angles[:, self.knees] = torch.deg2rad(torch.tensor(5.0))
        self.collect(4)
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), -0.4)
        self.assertFalse(self.state["failure"].any())
        self.assertNotIn("joint_pos_out_of_limits", self.cfg.terminations)

    def test_reverse_severity_grows_and_uses_the_worst_leg_with_a_cap(self):
        angles = torch.deg2rad(torch.tensor([
            [0.0, -30.0, -30.0, -30.0],
            [2.5, -30.0, -30.0, -30.0],
            [5.0, -30.0, -30.0, -30.0],
            [20.0, 10.0, 5.0, 20.0],
        ]))
        torch.testing.assert_close(knee_min_flexion_cost(angles), torch.tensor([0.25, 0.4375, 1.0, 1.0]))


class ThighPitchLimitTest(unittest.TestCase):
    def test_physical_limits_only_change_stepping_stone_hip_pitch(self):
        cfg = make_stepping_stones_env_cfg()
        stepping = Entity(cfg.scene.entities["robot"]).spec.compile()
        flat = Entity(get_robot_cfg()).spec.compile()
        crawl = Entity(get_robot_crawl_cfg()).spec.compile()
        for leg in LEG_NAMES:
            name = f"{leg}_hip_pitch_joint"
            joint_id = stepping.joint(name).id
            torch.testing.assert_close(torch.tensor(stepping.jnt_range[joint_id]),
                                       torch.tensor([-math.pi / 2, math.pi / 2], dtype=torch.float64))
            self.assertTrue(stepping.jnt_limited[joint_id])
            self.assertAlmostEqual(float(flat.jnt_range[flat.joint(name).id, 1]), 2.58)
            self.assertAlmostEqual(float(crawl.jnt_range[crawl.joint(name).id, 1]), 2.58)
            self.assertLess(abs(float(stepping.key_qpos[0, stepping.jnt_qposadr[joint_id]])), math.pi / 2)
            for suffix in ("hip_abduction_joint", "knee_joint"):
                other = f"{leg}_{suffix}"
                torch.testing.assert_close(torch.tensor(stepping.jnt_range[stepping.joint(other).id]),
                                           torch.tensor(flat.jnt_range[flat.joint(other).id]))

    def test_sim2sim_switch_applies_and_restores_each_tasks_physical_limits(self):
        from sim2sim_all_work.pointleg_sim2sim import PointLegSimulation

        sim = SimpleNamespace(
            model=Entity(get_robot_cfg()).spec.compile(), mj_data=object(), _initial_task="PointLeg-Flat-v0",
            _action_delay=0, _stepping_trace=None, control_dt=0.02,
        )
        def observations(groups, env):
            return SimpleNamespace(group_obs_dim={"actor": (105 if env.stepping else 45,)}, reset=lambda: None)

        with patch("sim2sim_all_work.pointleg_sim2sim.CpuRobot"), \
             patch("sim2sim_all_work.pointleg_sim2sim.ActionManager"), \
             patch("sim2sim_all_work.pointleg_sim2sim.ObservationManager", side_effect=observations), \
             patch("sim2sim_all_work.pointleg_sim2sim.SteppingStonesReplay") as replay:
            replay.return_value.values = {}
            for task in ("PointLeg-SteppingStones-v0", "PointLeg-Crawl-v0",
                         "PointLeg-SteppingStones-v0", "PointLeg-Flat-v0"):
                PointLegSimulation._configure_task(sim, task)
                expected = math.pi / 2 if task == "PointLeg-SteppingStones-v0" else 2.58
                for leg in LEG_NAMES:
                    limits = sim.model.jnt_range[sim.model.joint(f"{leg}_hip_pitch_joint").id]
                    self.assertAlmostEqual(float(limits[0]), -expected)
                    self.assertAlmostEqual(float(limits[1]), expected)

    def test_position_targets_clip_to_the_new_soft_limits_in_both_directions(self):
        fixture = FreeGaitContactFixture()
        fixture.setUp()
        robot = fixture.env.scene["robot"]
        model = Entity(fixture.cfg.scene.entities["robot"]).spec.compile()
        factor = fixture.cfg.scene.entities["robot"].articulation.soft_joint_pos_limit_factor
        hips = fixture.state["hip_pitch_ids"]
        for leg, index in zip(LEG_NAMES, hips, strict=True):
            limits = torch.tensor(model.jnt_range[model.joint(f"{leg}_hip_pitch_joint").id])
            robot.data.soft_joint_pos_limits[0, index] = limits * factor
        action = replace(fixture.cfg.actions["leg_joint_pos"], min_delay=0, max_delay=0).build(fixture.env)
        for direction in (-1.0, 1.0):
            action.reset()
            action.process_actions(torch.full((1, 12), direction * 1.0e5))
            action.apply_actions()
            torch.testing.assert_close(robot.position_target[0, hips],
                                       torch.full((4,), direction * math.radians(85.5)))

    def test_pitch_penalty_applies_to_all_hips_during_traversal_and_settling(self):
        fixture = FreeGaitContactFixture()
        fixture.setUp()
        name = "stepping_hip_pitch_limit"
        rewards = RewardManager({name: fixture.cfg.rewards[name]}, fixture.env)
        angles = fixture.env.scene["robot"].data.joint_pos
        for stage in (2, 3):
            fixture.state["stage"].fill_(stage)
            for hip in fixture.state["hip_pitch_ids"]:
                for direction in (-1.0, 1.0):
                    angles.zero_()
                    angles[0, hip] = direction * math.pi / 2
                    self.assertAlmostEqual(float(rewards.compute(0.02)[0]),
                                           fixture.cfg.rewards[name].weight * 0.02, places=5)


class FootHeightAndBodyProgressTest(FreeGaitContactFixture, unittest.TestCase):
    def reward(self, name):
        return RewardManager({name: self.cfg.rewards[name]}, self.env)

    def stationary_first_landing(self):
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.collect(8)

    def test_each_foot_uses_its_own_fixed_spawn_knee_ceiling(self):
        robot = self.env.scene["robot"].data
        self.state["spawn_knee_height_w"][0] = torch.tensor([0.36, 0.38, 0.40, 0.42])
        name = "stepping_foot_above_spawn_knee"
        rewards = self.reward(name)
        for stage in (2, 3):
            self.state["stage"].fill_(stage)
            for leg in range(4):
                self.env.common_step_counter += 1
                robot.site_pos_w[..., 2] = 0.20
                robot.site_pos_w[0, leg, 2] = self.state["spawn_knee_height_w"][0, leg] + 0.025
                self.collect(4)
                self.assertAlmostEqual(float(rewards.compute(0.02)[0]), self.cfg.rewards[name].weight * 0.25 * 0.02, places=5)

    def test_current_knee_motion_cannot_raise_or_lower_the_ceiling(self):
        robot = self.env.scene["robot"].data
        robot.site_pos_w[0, 0, 2] = 0.45
        rewards = self.reward("stepping_foot_above_spawn_knee")
        for knee_z in (0.2, 0.8):
            self.env.common_step_counter += 1
            robot.body_link_pos_w[0, self.state["knee_body_ids"][0], 2] = knee_z
            self.collect(4)
            self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -0.2, places=5)

    def test_ceiling_boundary_and_one_substep_excess(self):
        robot = self.env.scene["robot"].data
        rewards = self.reward("stepping_foot_above_spawn_knee")
        robot.site_pos_w[0, 3, 2] = 0.40
        self.collect(4)
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)
        self.env.common_step_counter += 1
        robot.site_pos_w[0, 3, 2] = 0.46
        self.collect()
        robot.site_pos_w[0, 3, 2] = 0.20
        self.collect(3)
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), -0.05, places=5)
        self.env.common_step_counter += 1
        self.collect(4)
        self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)

    def test_stationary_front_landing_records_coverage_without_paying(self):
        self.stationary_first_landing()
        self.assertTrue(self.state["visited"][0, 0])
        self.assertEqual(float(self.state["body_progress_distance"][0]), 0.0)
        self.assertEqual(float(self.reward("stepping_cover").compute(0.02)[0]), 0.0)
        self.assertEqual(float(self.state["cover_quality"][0, 0]), 1.0)

    def test_body_following_releases_earned_coverage_without_a_second_landing(self):
        self.stationary_first_landing()
        rewards = self.reward("stepping_cover")
        robot = self.env.scene["robot"].data
        required = float(self.state["stone_centers"][0, 0, 0] - self.state["spawn_front_foot_x"][0])
        total = 0.0
        for fraction in (0.5, 1.0):
            self.env.common_step_counter += 1
            robot.root_link_pos_w[0, 0] = 0.33 + required * fraction
            self.collect(4)
            paid = float(rewards.compute(0.02)[0])
            self.assertAlmostEqual(paid, 3.0, places=4)
            total += paid
        self.assertAlmostEqual(total, 6.0, places=4)

    def test_returning_to_old_body_position_does_not_pay_again(self):
        self.stationary_first_landing()
        robot = self.env.scene["robot"].data
        rewards = self.reward("stepping_cover")
        self.env.common_step_counter += 1
        robot.root_link_pos_w[0, 0] = 0.8
        self.collect(4)
        self.assertAlmostEqual(float(rewards.compute(0.02)[0]), 6.0, places=5)
        for x in (0.5, 0.8, 0.5, 0.8):
            self.env.common_step_counter += 1
            robot.root_link_pos_w[0, 0] = x
            self.collect(4)
            self.assertEqual(float(rewards.compute(0.02)[0]), 0.0)

    def test_both_front_legs_covering_stones_cannot_pay_while_body_is_stationary(self):
        self.feet.pos[0, 0] = self.state["stone_centers"][0, 0]
        self.feet.pos[0, 1] = self.state["stone_centers"][0, 1]
        self.collect(8)
        self.assertTrue(self.state["visited"][0, :2].all())
        self.assertEqual(float(self.reward("stepping_cover").compute(0.02)[0]), 0.0)
        self.assertEqual(int(self.state["stage"][0]), 2)
        self.env.common_step_counter += 1
        self.env.scene["robot"].data.root_link_pos_w[0, 0] = 1.0
        self.collect(4)
        self.assertAlmostEqual(float(self.reward("stepping_cover").compute(0.02)[0]), 12.0, places=4)

    def test_body_motion_without_two_clean_support_feet_cannot_fund_coverage(self):
        self.stationary_first_landing()
        self.env.common_step_counter += 1
        self.feet.found[0, 1:] = 0
        self.env.scene["robot"].data.root_link_pos_w[0, 0] = 0.8
        self.collect(4)
        self.assertEqual(float(self.state["body_progress_distance"][0]), 0.0)
        self.assertEqual(float(self.reward("stepping_cover").compute(0.02)[0]), 0.0)

    def test_reset_recomputes_knee_ceiling_from_spawn_geometry_and_clears_pending_credit(self):
        terrain = self.env.scene.terrain
        terrain.terrain_levels = torch.zeros(1, dtype=torch.long)
        terrain.terrain_types = torch.zeros(1, dtype=torch.long)
        terrain.get_geometry_levels = lambda levels, types: levels
        self.env.scene.env_origins[0, 2] = 3.0
        robot = self.env.scene["robot"]
        robot.data.default_joint_vel = torch.zeros_like(robot.data.default_joint_pos)
        robot.write_joint_state_to_sim = lambda position, velocity, env_ids: None
        knee_offsets = torch.tensor([-0.16, -0.17, -0.18, -0.19])
        foot_offsets = torch.tensor([[[0.34, 0.2, -0.36], [0.34, -0.2, -0.36],
                                      [-0.17, 0.2, -0.36], [-0.17, -0.2, -0.36]]])
        def forward():
            robot.data.site_pos_w.copy_(robot.data.root_link_pos_w[:, None, :] + foot_offsets)
            robot.data.body_link_pos_w[:, self.state["knee_body_ids"], 2] = robot.data.root_link_pos_w[:, 2:3] + knee_offsets

        self.env.sim = SimpleNamespace(forward=forward)
        self.state["cover_quality"].fill_(1.0)
        self.state["cover_paid_quality"].fill_(0.5)
        self.state["foot_above_knee_cost_time"].fill_(1.0)
        self.state["foot_unloaded_time"].fill_(1.0)
        self.state["peak_foot_unloaded_time"].fill_(1.0)
        self.state["landing_reach_cost_time"].fill_(1.0)
        self.state["peak_landing_reach_excess_m"].fill_(1.0)
        self.state["exit_rewarded"].fill_(True)
        self.state["exit_landing_pulse"].fill_(1.0)
        self.state["exit_support_cost_time"].fill_(1.0)
        self.state["exit_center_cost_time"].fill_(1.0)
        self.state["exit_balance_cost_time"].fill_(1.0)
        self.state["startup_hold_cost_time"].fill_(1.0)
        self.state["exit_missing_support_time"].fill_(1.0)
        self.state["exit_stability_pulse"].fill_(1.0)
        self.state["body_progress_speed_mps"].fill_(1.0)
        self.state["stance_backstroke_score_time"].fill_(1.0)
        self.state["low_clearance_cost_time"].fill_(1.0)
        self.state["gap_drop_cost_time"].fill_(1.0)
        self.state["gap_descent_cost_time"].fill_(1.0)
        self.state["same_row_landing_pulse"].fill_(1.0)
        self.state["fr_2_to_4"].fill_(1.0)
        self.state["gap_drop_time"].fill_(1.0)
        self.state["failure_ground_feet"].fill_(True)
        self.state["failure_low_body"].fill_(True)
        self.state["failure_tilt"].fill_(True)
        self.state["low_clearance_motion_time"].fill_(1.0)
        self.state["hip_abduction_symmetry_cost_time"].fill_(1.0)
        self.state["foot_row_cost_time"].fill_(1.0)
        self.state["hip_abduction_pair_error_deg"].fill_(1.0)
        self.state["foot_row_error_m"].fill_(1.0)
        self.state["peak_hip_abduction_pair_error_deg"].fill_(1.0)
        self.state["peak_foot_row_error_m"].fill_(1.0)
        self.state["shin_contact_pulse"].fill_(1.0)
        self.state["shin_contact_events"].fill_(1.0)
        self.state["shin_support_latched"].fill_(True)
        reset_stepping_stones(self.env, torch.tensor([0]))
        torch.testing.assert_close(self.state["spawn_knee_height_w"][0],
                                   robot.data.root_link_pos_w[0, 2] + knee_offsets)
        self.assertFalse(self.state["cover_quality"].any())
        self.assertFalse(self.state["cover_paid_quality"].any())
        self.assertFalse(self.state["foot_above_knee_cost_time"].any())
        self.assertFalse(self.state["foot_unloaded_time"].any())
        self.assertFalse(self.state["peak_foot_unloaded_time"].any())
        self.assertFalse(self.state["landing_reach_cost_time"].any())
        self.assertFalse(self.state["peak_landing_reach_excess_m"].any())
        self.assertFalse(self.state["exit_rewarded"].any())
        self.assertFalse(self.state["exit_landing_pulse"].any())
        self.assertFalse(self.state["exit_support_cost_time"].any())
        self.assertFalse(self.state["exit_center_cost_time"].any())
        self.assertFalse(self.state["exit_balance_cost_time"].any())
        self.assertFalse(self.state["startup_hold_cost_time"].any())
        self.assertFalse(self.state["exit_missing_support_time"].any())
        self.assertFalse(self.state["exit_stability_pulse"].any())
        self.assertFalse(self.state["body_progress_speed_mps"].any())
        self.assertFalse(self.state["stance_backstroke_score_time"].any())
        self.assertFalse(self.state["low_clearance_cost_time"].any())
        self.assertFalse(self.state["gap_drop_cost_time"].any())
        self.assertFalse(self.state["gap_descent_cost_time"].any())
        self.assertFalse(self.state["same_row_landing_pulse"].any())
        self.assertFalse(self.state["fr_2_to_4"].any())
        self.assertFalse(self.state["gap_drop_time"].any())
        self.assertFalse(self.state["failure_ground_feet"].any())
        self.assertFalse(self.state["failure_low_body"].any())
        self.assertFalse(self.state["failure_tilt"].any())
        self.assertFalse(self.state["low_clearance_motion_time"].any())
        self.assertFalse(self.state["hip_abduction_symmetry_cost_time"].any())
        self.assertFalse(self.state["foot_row_cost_time"].any())
        self.assertFalse(self.state["hip_abduction_pair_error_deg"].any())
        self.assertFalse(self.state["foot_row_error_m"].any())
        self.assertFalse(self.state["peak_hip_abduction_pair_error_deg"].any())
        self.assertFalse(self.state["peak_foot_row_error_m"].any())
        self.assertFalse(self.state["shin_contact_pulse"].any())
        self.assertFalse(self.state["shin_contact_events"].any())
        self.assertFalse(self.state["shin_support_latched"].any())
        self.assertTrue(self.state["startup_hold"].holding.all())
        self.assertFalse(self.state["startup_hold"].steps.any())
        self.assertTrue(torch.isfinite(self.state["max_leg_reach"]).all())
        anchor = self.state["first_stone_front_support"].right_front_start_position
        rotation = matrix_from_quat(robot.written[:, 3:7])
        expected_anchor = robot.written[:, :3] + torch.bmm(rotation, foot_offsets[:, 1, :, None]).squeeze(-1)
        torch.testing.assert_close(anchor, expected_anchor)
        expected_feet = robot.written[:, None, :3] + torch.bmm(rotation, foot_offsets.transpose(1, 2)).transpose(1, 2)
        torch.testing.assert_close(self.state["startup_hold"].anchor, expected_feet)


if __name__ == "__main__":
    unittest.main()
