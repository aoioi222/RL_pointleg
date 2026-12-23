"""CPU checks for six-stone exit-top settling and policy handoff."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from mjlab.managers.reward_manager import RewardManager
from mjlab.managers.termination_manager import TerminationManager, TerminationTermCfg
from pointleg.mdp.stepping_stones import (
    SteppingResetRecorder, SteppingStonesVelocityCommand, exit_support_margin, stepping_metric, stepping_stalled,
)
from pointleg.mdp.startup_hold import StartupFourFootHold
from pointleg.terrains.stepping_stones import PLATFORM_SIZE
from pointleg.tests.test_stepping_free_gait import FreeGaitContactFixture


class ExitSuccessTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.state["active_count"].fill_(6)
        self.state["episode_speed"].fill_(0.4)
        self.state["visited"].fill_(True)
        self.state["exit_visited"].fill_(False)
        self.guard.released.fill_(True)
        self.robot = self.env.scene["robot"].data
        self.exit_x = float(self.state["right_platform_start"][0] + PLATFORM_SIZE / 2)
        self.robot.root_link_pos_w[0, 0] = self.exit_x
        self.feet.pos[:, :, 0] = self.exit_x
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.env.max_episode_length = 1500
        names = ("stepping_failed", "stepping_settle_timeout", "stepping_stalled",
                 "stepping_timeout", "stepping_succeeded")
        self.terms = {name: self.cfg.terminations[name] for name in names}
        self.env.termination_manager = TerminationManager(self.terms, self.env)
        self.tick = 0
        self.twist = self.env.command_manager.get_command("twist")
        self.env.command_manager.get_command = lambda name: self.twist


    def advance(self, count):
        for _ in range(count):
            if self.tick % 4 == 0:
                self.env.common_step_counter += 1
                self.env.episode_length_buf += 1
            self.tick += 1
            self.collect()
            if self.tick % 4 == 0:
                self.twist[0, 0] = self.commanded_speed()


    def tilt(self, degrees):
        angle = math.radians(degrees)
        self.robot.projected_gravity_b[0] = torch.tensor([math.sin(angle), 0.0, -math.cos(angle)])


    def terminal_reward(self):
        self.env.termination_manager.compute()
        self.env.reset_terminated = self.env.termination_manager.terminated.clone()
        self.env.reset_time_outs = self.env.termination_manager.time_outs.clone()
        manager = RewardManager({name: self.cfg.rewards[name] for name in (
            "stepping_success", "stepping_failure",
        )}, self.env)
        return float(manager.compute(0.02)[0])


    def prepare_three_exit_supports(self):
        self.feet.found[0, 3] = 0
        self.state["exit_visited"].zero_()


    def commanded_speed(self):
        command = SimpleNamespace(_env=self.env, robot=self.env.scene["robot"])
        for name in ("is_standing_env", "is_forward_env", "is_heading_env", "is_world_env",
                     "is_lateral_env", "is_yaw_env", "is_backward_env"):
            setattr(command, name, torch.zeros(1, dtype=torch.bool))
        for name in ("vel_command_b", "vel_command_w", "progress_direction_w"):
            setattr(command, name, torch.zeros(1, 3))
        SteppingStonesVelocityCommand._apply_task_command(command)
        return float(command.vel_command_b[0, 0])


    def shaping_reward(self, name):
        return float(RewardManager({name: self.cfg.rewards[name]}, self.env).compute(self.env.step_dt)[0])


    def advance_stability_reward(self, count):
        reward = 0.0
        for _ in range(count):
            self.advance(1)
            if self.tick % 4 == 0:
                reward += self.shaping_reward("stepping_exit_stability")
        return reward



    def move_feet_to_floor(self, legs, x_offset=0.30, y=0.0):
        self.feet.pos[0, legs, :] = torch.tensor([self.exit_x + PLATFORM_SIZE / 2 + x_offset, y, 0.0])
        self.robot.site_pos_w.copy_(self.feet.pos)

    def wait_for_zero_command(self):
        for _ in range(30):
            if self.commanded_speed() == 0.0:
                return
            self.advance(4)
        self.fail("exit command did not come to zero")

    def begin_top_settling(self):
        self.advance(8)
        self.assertEqual(self.state["stage"].item(), 3)
        self.wait_for_zero_command()
        self.advance(8)
        self.assertTrue(self.state["exit_hold_locked"].item())
        self.state["exit_stable_substeps"].zero_()
        self.state["exit_best_stable_substeps"].zero_()

    def prepare_final_rear_transfer(self, left_rear_on_exit=True):
        centers, exit_starts, sizes, _ = self.state["geometry_tables"]
        self.state["stone_centers"][0] = centers[0, -1]
        self.state["right_platform_start"][0] = exit_starts[0, -1]
        self.state["stone_half_size"][0] = sizes[0]
        self.exit_x = float(self.state["right_platform_start"][0] + PLATFORM_SIZE / 2)
        self.robot.root_link_pos_w[0, 0] = self.exit_x
        self.feet.pos[0, :2, 0] = self.exit_x + 0.15
        self.feet.pos[0, 2] = self.state["stone_centers"][0, 4]
        self.feet.pos[0, 3] = self.state["stone_centers"][0, 5]
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(8)
        self.assertEqual(self.state["leg_follow"].last_surface[0, 3].item(), 6)
        self.assertFalse(self.state["exit_hold_locked"].item())
        if left_rear_on_exit:
            self.feet.pos[0, 2, 0] = self.exit_x - 0.15
            self.robot.site_pos_w.copy_(self.feet.pos)
            self.advance(8)
        self.feet.found[0, 3] = 0
        self.advance(4)

    def land_final_rear(self, error):
        self.feet.pos[0, 3, 0] = self.feet.pos[0, 2, 0] + error
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found[0, 3] = 1

    def test_final_rear_alignment_rewards_landing_before_lock_once(self):
        name = "stepping_exit_rear_alignment"
        for error, expected in ((0.0, 6.0), (-0.05, 3.0), (0.05, 3.0), (0.10, 0.0), (0.30, 0.0)):
            with self.subTest(error=error):
                self.setUp()
                self.prepare_final_rear_transfer()
                # A 30 cm error aligns the right rear with the left front, not the left rear.
                self.land_final_rear(error)
                self.advance(7)
                self.assertEqual(self.shaping_reward(name), 0.0)
                self.assertFalse(self.state["exit_hold_locked"].item())
                self.advance(1)
                self.assertAlmostEqual(self.shaping_reward(name), expected, places=4)
                self.assertEqual(self.state["stage"].item(), 3)
                self.assertFalse(self.state["exit_hold_locked"].item())
                self.assertEqual(stepping_metric(self.env, "exit_rr_alignment_event").item(), 1.0)
                self.assertAlmostEqual(stepping_metric(self.env, "exit_rr_alignment_error_m").item(),
                                       abs(error), places=5)
                self.feet.found[0, 3] = 0
                self.advance(4)
                self.land_final_rear(0.0)
                self.advance(8)
                self.assertEqual(self.shaping_reward(name), 0.0)

    def test_exit_left_front_unloading_is_charged_while_waiting_for_right_rear(self):
        self.feet.found[0, [0, 3]] = 0
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_support"), 0.0)
        self.feet.found[0, 0] = 1
        self.advance(8)
        self.assertTrue(self.state["exit_visited"][0, 0].item())
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertEqual(self.shaping_reward("stepping_exit_support"), 0.0)
        self.feet.found[0, 0] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.4)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_left_front_prelock_unloaded_s").item(), 0.02)
        self.feet.found[0, 0] = 1
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_support"), 0.0)
        self.assertFalse(self.state["exit_hold_locked"].item())

    def test_final_rear_alignment_defers_saved_landing_until_four_support(self):
        self.prepare_final_rear_transfer()
        self.land_final_rear(0.0)
        self.feet.found[0, [0, 2]] = 0
        self.feet.pos[0, 2, 0] -= 0.15
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(8)
        self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
        self.assertEqual(stepping_metric(self.env, "exit_rr_alignment_event").item(), 0.0)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.feet.found.fill_(1)
        self.advance(8)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_rear_alignment"), 6.0)
        self.assertEqual(stepping_metric(self.env, "exit_rr_alignment_event").item(), 1.0)

    def test_pending_rear_alignment_can_settle_with_zero_command(self):
        self.prepare_final_rear_transfer()
        self.state["stage"][0] = 3
        self.state["exit_braking_started"][0] = True
        self.state["exit_command_mps"][0] = 0.0
        self.twist.zero_()
        self.state["exit_visited"][0, 3] = True
        self.land_final_rear(0.05)
        self.advance(7)
        self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
        self.advance(1)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_rear_alignment"), 3.0, places=4)
        self.assertEqual(self.commanded_speed(), 0.0)
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)

    def test_final_rear_alignment_waits_for_left_rear_to_leave_stone_five(self):
        self.prepare_final_rear_transfer(left_rear_on_exit=False)
        name = "stepping_exit_rear_alignment"
        self.assertEqual(self.state["leg_follow"].last_surface[0, 2].item(), 5)
        self.feet.pos[0, 3, 0] = self.exit_x - 0.15
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found[0, 3] = 1
        self.advance(8)
        self.assertTrue(torch.isfinite(self.state["exit_rear_first_landing_x"][0, 1]).item())
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertEqual(self.shaping_reward(name), 0.0)
        self.assertEqual(stepping_metric(self.env, "exit_rr_alignment_event").item(), 0.0)
        self.feet.found[0, 2] = 0
        self.advance(4)
        self.feet.pos[0, 2, 0] = self.exit_x - 0.15
        self.feet.pos[0, 3, 0] += 0.12
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.feet.found[0, 2] = 1
        self.advance(7)
        self.assertEqual(self.shaping_reward(name), 0.0)
        self.advance(1)
        self.assertAlmostEqual(self.shaping_reward(name), 6.0)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_rr_max_overshoot_m").item(), 0.12, places=5)
        self.assertEqual(self.state["stage"].item(), 3)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.advance(4)
        self.assertEqual(self.shaping_reward(name), 0.0)

    def test_final_rear_alignment_requires_confirmed_top_load(self):
        self.prepare_final_rear_transfer()
        self.land_final_rear(0.0)
        self.feet.force[0, 3, 0] = 7.9
        self.advance(12)
        self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.feet.force[0, 3, 0] = 8.0
        self.advance(8)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_rear_alignment"), 6.0)

    def test_final_rear_alignment_ignores_other_sources_and_shorter_courses(self):
        for count, source in ((6, 4), (4, 6), (2, 6)):
            with self.subTest(count=count, source=source):
                self.setUp()
                self.prepare_final_rear_transfer()
                self.state["active_count"].fill_(count)
                self.state["leg_follow"].last_surface[0, 3] = source
                self.land_final_rear(0.0)
                self.advance(16)
                self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
                self.assertEqual(stepping_metric(self.env, "exit_rr_alignment_event").item(), 0.0)
                self.assertTrue(self.state["exit_visited"].all())

    def test_exit_shaping_ignores_shorter_courses_and_wrong_left_rear_source(self):
        for count in (2, 4, 6):
            with self.subTest(count=count):
                self.setUp()
                self.prepare_final_rear_transfer(left_rear_on_exit=False)
                self.state["active_count"].fill_(count)
                self.state["leg_follow"].last_surface[0, 2] = 3
                self.feet.pos[0, 0, 0] -= 0.12
                self.feet.pos[0, 2, 0] = self.exit_x - 0.15
                self.land_final_rear(0.12)
                self.advance(16)
                self.assertEqual(self.shaping_reward("stepping_exit_rr_overshoot"), 0.0)
                self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
                self.assertFalse(torch.isfinite(self.state["exit_rear_first_landing_x"][0, 0]).item())
                if count < 6:
                    self.assertEqual(self.shaping_reward("stepping_exit_fl_retreat"), 0.0)
                    self.assertEqual(stepping_metric(self.env, "exit_fl_max_retreat_m").item(), 0.0)

    def test_left_front_retreat_uses_furthest_confirmed_front_landing_after_body_entry(self):
        self.prepare_final_rear_transfer()
        name = "stepping_exit_fl_retreat"
        self.robot.root_link_pos_w[0, 0] = self.exit_x - PLATFORM_SIZE / 2 - 0.01
        # Establish a fresh terminal history with the body still outside the exit.
        self.state["exit_fl_retreat_active"].zero_()
        old_frontier = self.state["exit_fl_frontier_x"].item()
        self.feet.found[0, 0] = 0
        self.feet.pos[0, 0, 0] = old_frontier + 0.10
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(8)
        self.assertEqual(self.state["exit_fl_frontier_x"].item(), old_frontier)
        self.feet.found[0, 0] = 1
        self.advance(8)
        frontier = self.state["exit_fl_frontier_x"].item()
        self.assertAlmostEqual(frontier, old_frontier + 0.10, places=5)
        self.assertEqual(self.shaping_reward(name), 0.0)
        self.feet.pos[0, 0, 0] = frontier - 0.10
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(4)
        self.assertEqual(self.shaping_reward(name), 0.0)
        self.robot.root_link_pos_w[0, 0] = self.exit_x
        self.feet.found[0, 0] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward(name), -0.60, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)
        self.feet.found[0, 0] = 1
        self.advance(8)
        self.assertAlmostEqual(self.shaping_reward(name), -0.60, places=5)
        self.assertEqual(self.shaping_reward("stepping_exit_support"), 0.0)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_fl_max_retreat_m").item(), 0.10, places=5)

    def test_right_rear_overshoot_charges_swing_and_settling_against_frozen_reference(self):
        self.prepare_final_rear_transfer()
        name = "stepping_exit_rr_overshoot"
        self.land_final_rear(0.12)
        self.feet.found[0, 3] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward(name), -0.60, places=5)
        self.feet.found[0, 3] = 1
        self.begin_top_settling()
        self.assertEqual(self.shaping_reward("stepping_exit_rear_alignment"), 0.0)
        self.feet.pos[0, 2, 0] += 0.12
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(8)
        self.assertAlmostEqual(self.shaping_reward(name), -0.60, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_rr_max_overshoot_m").item(), 0.12, places=5)
        self.feet.pos[0, 3, 0] -= 0.10
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(4)
        self.assertEqual(self.shaping_reward(name), 0.0)

    def test_individual_confirmations_allow_recovery_without_locking_pose(self):
        self.feet.found[0, 2:] = 0
        self.advance(8)
        self.feet.found[0, 0] = 0
        self.feet.found[0, 2:] = 1
        self.advance(8)
        self.assertTrue(self.state["exit_visited"].all())
        self.assertEqual(self.state["stage"].item(), 3)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertEqual(self.commanded_speed(), 0.0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_landing"), 6.0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_arrival"), 4.0)
        self.assertGreater(self.shaping_reward("stepping_exit_three_support"), 0.0)
        self.assertEqual(self.shaping_reward("stepping_exit_four_support"), 0.0)
        self.wait_for_zero_command()

        for leg in (0, 1) * 5:
            self.feet.found.fill_(1)
            self.feet.found[0, leg] = 0
            self.advance(4)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertFalse(self.state["success"].item())

        self.feet.found.fill_(1)
        self.advance(7)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.advance(1)
        self.assertTrue(self.state["exit_hold_locked"].item())
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_arrival"), 12.0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_landing"), 6.0)
        self.feet.found[0, 3] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.4)
        self.feet.found.fill_(1)
        self.advance(8)
        self.assertEqual(self.shaping_reward("stepping_exit_arrival"), 0.0)
        self.assertEqual(self.shaping_reward("stepping_exit_landing"), 0.0)
        self.advance(192)
        self.assertTrue(self.state["success"].item())

    def test_limited_command_does_not_reaccelerate_after_retreat(self):
        self.robot.root_link_pos_w[0, 0] = self.exit_x + 0.14
        self.feet.found[0, 3] = 0
        self.state["visited"][0, 5] = False
        self.advance(8)
        self.assertAlmostEqual(self.commanded_speed(), 0.4)
        self.state["visited"][0, 5] = True
        self.advance(4)
        self.assertAlmostEqual(self.commanded_speed(), 0.4 - 0.8 * 0.020, places=6)
        self.assertEqual(self.state["exit_brake_fraction"].item(), 1.0)
        self.robot.root_link_pos_w[0, 0] -= 0.20
        self.advance(80)
        self.assertAlmostEqual(self.commanded_speed(), 0.10, places=6)
        self.state["body_progress_pulse"].fill_(0.01)
        self.assertEqual(self.shaping_reward("stepping_body_progress"), 0.0)
        self.assertEqual(self.shaping_reward("stepping_exit_arrival"), 0.0)

    def test_all_four_landings_can_stop_before_the_shifted_braking_zone(self):
        self.robot.root_link_pos_w[0, 0] = self.exit_x - 0.335
        self.advance(7)
        self.assertAlmostEqual(self.commanded_speed(), 0.4)
        self.advance(1)
        self.assertTrue(self.state["exit_visited"].all().item())
        self.assertEqual(self.state["stage"].item(), 3)
        self.assertEqual(self.commanded_speed(), 0.0)
        self.advance(8)
        self.assertTrue(self.state["exit_hold_locked"].item())

    def test_braking_rewards_support_before_final_rear_transfer(self):
        centers, exit_starts, sizes, _ = self.state["geometry_tables"]
        self.state["stone_centers"][0] = centers[0, -1]
        self.state["right_platform_start"][0] = exit_starts[0, -1]
        self.state["stone_half_size"][0] = sizes[0]
        self.exit_x = float(exit_starts[0, -1] + PLATFORM_SIZE / 2)
        self.robot.root_link_pos_w[0, 0] = self.exit_x - 0.165
        self.feet.pos[0, :2, 0] = self.exit_x
        self.feet.pos[0, 2] = centers[0, -1, 4]
        self.feet.found[0, 3] = 0
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(12)
        self.assertEqual(self.state["stage"].item(), 2)
        self.assertTrue(self.state["exit_braking_started"].item())
        self.assertLess(self.commanded_speed(), 0.40)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_three_support"), 0.04, places=5)
        self.assertEqual(self.shaping_reward("stepping_exit_support"), 0.0)
        self.feet.found[0, 1] = 0
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_three_support"), 0.0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)

    def test_tilt_delays_arrival_bonus_without_relocking(self):
        self.tilt(30)
        self.advance(8)
        self.assertEqual(self.shaping_reward("stepping_exit_arrival"), 0.0)
        self.wait_for_zero_command()
        self.advance(8)
        self.assertTrue(self.state["exit_hold_locked"].item())
        self.assertEqual(self.shaping_reward("stepping_exit_arrival"), 0.0)
        offset = self.state["exit_hold_offset_m"].clone()
        self.robot.root_link_pos_w[0, 0] += 0.05
        self.tilt(0)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_arrival"), 16.0)
        self.assertTrue(torch.equal(self.state["exit_hold_offset_m"], offset))
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_arrival"), 0.0)

    def test_weak_or_interrupted_top_contact_delays_settling(self):
        self.feet.force[0, 3, 0] = 7.9
        self.advance(12)
        self.assertEqual(self.state["stage"].item(), 2)
        self.feet.force[0, 3, 0] = 10.0
        self.advance(7)
        self.feet.found[0, 3] = 0
        self.advance(1)
        self.feet.found[0, 3] = 1
        self.advance(7)
        self.assertEqual(self.state["stage"].item(), 2)
        self.advance(1)
        self.assertEqual(self.state["stage"].item(), 3)
        self.assertFalse(self.state["exit_hold_locked"].item())

    def test_missing_support_cost_ramps_from_zero_over_200_ms(self):
        self.state["exit_visited"].fill_(True)
        self.feet.found[0, 3] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.015)
        self.advance(40)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.4)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.4)

    def test_two_foot_loss_is_charged_during_settling_grace(self):
        self.state["exit_visited"].fill_(True)
        self.feet.found[0, [1, 2]] = 0
        self.advance(4)
        self.assertEqual(self.commanded_speed(), 0.0)
        self.assertFalse(self.state["exit_support_grace_done"].item())
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)

    def test_roll_pitch_direction_and_foot_width_during_exit(self):
        self.feet.found[0, 3] = 0
        self.advance(8)
        roll = math.radians(15.0)
        self.robot.projected_gravity_b[0] = torch.tensor([0.0, -math.sin(roll), -math.cos(roll)])
        self.robot.root_link_ang_vel_b[0, 1] = 1.2
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_roll"), -0.24, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_forward_pitch_rate"), -0.30, places=5)
        self.robot.root_link_ang_vel_b[0, 1] = -1.2
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_forward_pitch_rate"), 0.0)
        self.tilt(0.0)
        self.feet.found.fill_(1)
        self.begin_top_settling()
        self.feet.pos[0, 1, 1] = self.state["stone_centers"][0, 1, 1] - 0.13
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_foot_row_alignment"), -0.16)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_fr_max_lateral_error_m").item(), 0.13, places=5)

    def test_exit_stance_shape_charges_tilt_front_stagger_and_symmetric_outward_spread(self):
        name = "stepping_exit_stance_shape"
        nominal_feet = self.feet.pos.clone()
        self.feet.pos[0, 1, 0] -= 0.11
        self.feet.pos[0, 0, 1] += 0.07
        self.feet.pos[0, 1, 1] -= 0.07
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.tilt(11)
        self.advance(4)
        self.assertEqual(self.shaping_reward(name), 0.0)
        self.advance(16)
        self.assertTrue(self.state["exit_hold_locked"].item())
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward(name), -0.305, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_hold_tilt_deg").item(), 11.0, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_hold_front_x_gap_m").item(), 0.11, places=5)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_hold_width_excess_m").item(), 0.14, places=5)

        self.tilt(0)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward(name), -0.205, places=5)
        self.feet.pos[0, :, 0] = nominal_feet[0, :, 0]
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward(name), -0.10, places=5)
        self.feet.pos.copy_(nominal_feet)
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.advance(4)
        self.assertEqual(self.shaping_reward(name), 0.0)

    def set_front_x(self, left_offset, right_offset):
        self.feet.pos[0, :2, 0] = torch.tensor([self.exit_x + left_offset, self.exit_x + right_offset])
        self.robot.site_pos_w.copy_(self.feet.pos)

    def test_trailing_right_front_alignment_rewards_only_new_supported_progress(self):
        self.set_front_x(0.0, -0.27)
        self.begin_top_settling()
        self.assertAlmostEqual(stepping_metric(self.env, "exit_lock_fr_lag_m").item(), 0.27, places=5)
        initial_quality = (0.40 - 0.27) / 0.37
        self.assertAlmostEqual(self.state["exit_front_alignment_best"].item(), initial_quality, places=5)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_stance_shape"), -9.25 * 0.02, places=5)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)

        self.set_front_x(0.0, -0.12)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_front_alignment"), 12.0 * 0.15 / 0.37, places=5)
        self.set_front_x(0.0, -0.27)
        self.advance(4)
        self.set_front_x(0.0, -0.12)
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)

        self.feet.found[0, 1] = 0
        self.set_front_x(0.0, 0.0)
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)
        self.feet.found[0, 1] = 1
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_front_alignment"), 12.0 * 0.09 / 0.37, places=5)
        self.assertAlmostEqual(self.state["exit_front_alignment_best"].item(), 1.0, places=5)
        self.assertEqual(stepping_metric(self.env, "exit_hold_front_aligned").item(), 1.0)
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)
        self.feet.found[0, 1] = 0
        self.set_front_x(0.0, -0.04)
        self.robot.site_lin_vel_w[0, 1, 0] = 0.5
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)

    def test_left_front_retreat_cannot_fake_alignment_or_success(self):
        self.set_front_x(0.0, -0.27)
        self.begin_top_settling()
        self.set_front_x(-0.27, -0.27)
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_front_alignment"), 0.0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_stance_shape"), -9.25 * 0.02, places=5)
        self.assertEqual(stepping_metric(self.env, "exit_hold_front_aligned").item(), 0.0)
        self.advance(200)
        self.assertFalse(self.state["success"].item())
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)

    def test_only_forward_right_front_adjustment_gets_reduced_costs(self):
        self.set_front_x(0.0, -0.27)
        self.begin_top_settling()
        self.feet.found[0, 1] = 0
        self.robot.site_lin_vel_w[0, 1, 0] = 0.5
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.08, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_motion"), 0.0, places=5)
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)
        self.robot.root_link_lin_vel_w[0, 0] = 0.15
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_motion"), -0.20, places=5)
        self.robot.root_link_lin_vel_w.zero_()
        self.robot.site_lin_vel_w[0, 1, 0] = -0.5
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_motion"), -0.20, places=5)
        self.robot.site_lin_vel_w[0, 1, 0] = 0.5
        self.feet.found[0, 2] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.80, places=5)
        self.feet.found[0, 2] = 1
        self.advance(100)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.40, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_motion"), -0.20, places=5)

    def test_front_alignment_is_a_continuous_success_gate(self):
        self.set_front_x(0.0, -0.27)
        self.begin_top_settling()
        self.advance(200)
        self.assertFalse(self.state["success"].item())
        self.assertEqual(self.state["exit_best_stable_substeps"].item(), 0)
        self.set_front_x(0.0, -0.03)
        self.advance(100)
        self.assertEqual(self.state["exit_front_alignment_best"].item(), 1.0)
        self.set_front_x(0.0, -0.031)
        self.advance(1)
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)
        self.set_front_x(0.0, -0.03)
        self.advance(199)
        self.assertFalse(self.state["success"].item())
        self.advance(1)
        self.assertTrue(self.state["success"].item())
        self.advance(4)
        self.assertEqual(stepping_metric(self.env, "exit_hold_front_aligned").item(), 1.0)

    def test_exit_diagnostics_use_actual_contact_and_load(self):
        self.feet.pos[0, :, :2] = torch.tensor([[0.2, 0.1], [0.2, -0.1], [-0.2, 0.1], [-0.2, -0.1]])
        self.feet.pos[0, :, 0] += self.exit_x
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.robot.data.subtree_com[0, 0, 0] = self.exit_x
        self.feet.force[0, 2:, 0] = 20.0
        self.begin_top_settling()
        self.assertAlmostEqual(stepping_metric(self.env, "exit_rear_load_ratio").item(), 2.0 / 3.0, places=6)
        self.assertEqual(stepping_metric(self.env, "exit_rear_load_valid").item(), 1.0)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_com_margin_m").item(), 0.1, places=6)
        self.assertEqual(stepping_metric(self.env, "exit_com_margin_valid").item(), 1.0)
        self.feet.found[0, 1:3] = 0
        self.advance(4)
        self.assertAlmostEqual(stepping_metric(self.env, "exit_two_or_fewer_support_s").item(), 0.02)

    def test_support_margin_handles_triangle_outside_and_degenerate_contacts(self):
        xy = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [2., 0.]]).repeat(4, 1, 1)
        support = torch.tensor([[1, 1, 1, 0], [1, 1, 1, 0], [1, 0, 1, 0], [1, 1, 0, 1]], dtype=torch.bool)
        com = torch.tensor([[0.25, 0.25], [1.2, -0.1], [0., 0.], [0.25, 0.]])
        margin, valid = exit_support_margin(xy, support, com)
        torch.testing.assert_close(margin, torch.tensor([0.25, -math.hypot(0.2, 0.1), 0.0, 0.0]))
        self.assertEqual(valid.tolist(), [True, True, False, False])

    def test_missing_coverage_does_not_lock_or_succeed(self):
        self.state["visited"][0, 5] = False
        self.advance(240)
        self.assertTrue(self.state["exit_visited"].all())
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertFalse(self.state["success"].item())

    def test_ground_contacts_fail_even_after_full_top_arrival(self):
        for scenario in ("before", "gap", "beyond", "side"):
            with self.subTest(scenario=scenario):
                self.setUp()
                if scenario == "before":
                    self.advance(4)
                else:
                    self.begin_top_settling()
                self.move_feet_to_floor(2, x_offset=-1.0 if scenario == "gap" else 0.30,
                                        y=0.45 if scenario == "side" else 0.0)
                self.advance(1)
                self.assertTrue(self.state["failure_ground_feet"][0, 2].item())
                self.assertFalse(self.state["success"].item())
                self.assertAlmostEqual(self.terminal_reward(), -50.0 if scenario == "before" else -80.0)

    def test_top_support_uses_local_terrain_coordinates_and_body_bounds(self):
        shift = torch.tensor([9.0, -3.0, 0.2])
        self.env.scene.env_origins += shift
        self.robot.root_link_pos_w += shift
        self.state["startup_spawn_z"] += shift[2]
        self.feet.pos += shift
        self.robot.site_pos_w.copy_(self.feet.pos)
        self.exit_x += float(shift[0])
        self.robot.root_link_pos_w[0, 1] = -2.59
        self.advance(8)
        self.wait_for_zero_command()
        self.advance(220)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.assertFalse(self.state["success"].item())
        self.robot.root_link_pos_w[0, 1] = -3.0
        self.advance(7)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.advance(1)
        self.assertTrue(self.state["exit_hold_locked"].item())
        self.assertEqual(self.state["exit_stable_substeps"].item(), 1)
        self.advance(198)
        self.assertFalse(self.state["success"].item())
        self.advance(1)
        self.assertTrue(self.state["success"].item())

    def test_shin_load_blocks_confirmation_and_top_body_height_remains_guarded(self):
        self.shin.found[0, 0] = 1
        self.shin.pos[0, 0] = self.feet.pos[0, 0]
        self.shin.force[0, 0, 2] = -9.0
        self.advance(20)
        self.assertFalse(self.state["exit_hold_locked"].item())
        self.shin.found[0, 0] = 0
        self.begin_top_settling()
        self.robot.root_link_pos_w[0, 2] = 0.37
        self.advance(20)
        self.assertTrue(self.state["failure_low_body"].item())

    def test_top_support_loss_is_immediate_and_does_not_resume_cruise(self):
        self.begin_top_settling()
        self.advance(4)
        self.feet.found[0, 3] = 0
        self.advance(1)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_support"), -0.10, places=6)
        self.assertEqual(self.commanded_speed(), 0.0)
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)
        self.state["stall_age"].fill_(10.0)
        self.state["foot_progress_age"].fill_(10.0)
        self.assertFalse(stepping_stalled(self.env, 2.5).item())
        for name in ("stepping_forward_velocity", "stepping_body_progress", "stepping_body_stall",
                     "stepping_no_foot_progress", "stepping_stance_backstroke", "stepping_low_clearance"):
            self.assertEqual(self.shaping_reward(name), 0.0)

    def test_stand_height_and_motion_costs_and_stability_height_gate(self):
        self.begin_top_settling()
        self.advance(100)
        self.robot.root_link_pos_w[0, 2] -= 0.09
        self.robot.root_link_lin_vel_w[0, 0] = 0.15
        self.advance(4)
        self.assertEqual(self.state["exit_stable_substeps"].item(), 0)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_height"), -0.16, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_motion"), -0.20, places=5)
        self.robot.root_link_lin_vel_w.zero_()
        self.advance(200)
        self.assertFalse(self.state["success"].item())
        self.robot.root_link_pos_w[0, 2] += 0.09
        self.advance(199)
        self.assertFalse(self.state["success"].item())
        self.advance(1)
        self.assertTrue(self.state["success"].item())

    def test_play_reset_logs_top_support_and_settling(self):
        recorder = SteppingResetRecorder(None, self.env)
        self.begin_top_settling()
        self.env.termination_manager.compute()
        with patch("builtins.print") as output:
            recorder.record_pre_reset(torch.tensor([0]))
        msg = output.call_args.args[0]
        self.assertIn("exit_support=1111", msg)
        self.assertIn("exit_top_landed=1111", msg)
        self.assertIn("exit_hold_locked=1", msg)
        self.assertIn("exit_peak_top_support_ms=40", msg)

    def test_bad_orientation_charges_exit_forward_fall_before_internal_failure_latches(self):
        for scenario, expected in (("exit_forward", -80.0), ("exit_sideways", -80.0), ("before_exit", -50.0)):
            with self.subTest(scenario=scenario):
                self.setUp()
                self.terms["bad_orientation"] = self.cfg.terminations["bad_orientation"]
                self.env.termination_manager = TerminationManager(self.terms, self.env)
                self.robot.root_link_pos_w[0, 0] = self.exit_x - 0.12
                self.feet.found[0, 2:] = 0
                if scenario == "before_exit":
                    self.feet.found[0, :2] = 0
                self.advance(8)
                self.tilt(60.8)
                if scenario == "exit_sideways":
                    self.robot.projected_gravity_b[0, :2] = torch.tensor([0.0, math.sin(math.radians(60.8))])
                self.advance(4)
                self.assertFalse(self.state["failure"].item())
                self.assertFalse(self.state["exit_hold_locked"].item())
                self.assertEqual(self.state["stage"].item(), 2)
                self.assertAlmostEqual(self.terminal_reward(), expected, places=5)
                self.assertTrue(self.env.termination_manager.get_term("bad_orientation").item())


    def test_six_stone_exit_forward_fall_gets_the_stronger_failure_charge(self):
        failure = self.cfg.rewards["stepping_failure"]
        fall_charge = failure.weight * failure.params["exit_approach_multiplier"]
        for scenario, expected in (("settling", fall_charge), ("approach", -80.0), ("sideways", fall_charge),
                                   ("before_exit", -50.0), ("four_stones", -50.0)):
            with self.subTest(scenario=scenario):
                self.setUp()
                if scenario in ("approach", "before_exit"):
                    self.feet.found[0, 3] = 0
                    self.robot.root_link_pos_w[0, 0] = self.exit_x - 0.20
                if scenario == "before_exit":
                    self.feet.found[0, :2] = 0
                if scenario == "four_stones":
                    self.state["active_count"].fill_(4)
                    self.prepare_three_exit_supports()
                if scenario == "settling":
                    self.begin_top_settling()
                else:
                    self.advance(8)
                self.tilt(65.0)
                if scenario == "sideways":
                    self.robot.projected_gravity_b[0, :2] = torch.tensor([0.0, math.sin(math.radians(65.0))])
                self.advance(19)
                self.assertEqual(self.terminal_reward(), 0.0)
                self.advance(1)
                self.assertTrue(self.state["failure"].all())
                self.assertAlmostEqual(self.terminal_reward(), expected, places=5)


    def test_no_dismount_rewards_or_height_drop_in_current_config(self):
        for name in ("stepping_exit_floor_landing", "stepping_dismount_progress", "stepping_dismount_pitch_rate",
                     "stepping_dismount_roll", "stepping_dismount_roll_rate"):
            self.assertNotIn(name, self.cfg.rewards)
        self.robot.root_link_pos_w[0, 0] = self.exit_x + 0.2
        self.robot.root_link_pos_w[0, 2] = 0.465
        self.assertLess(self.shaping_reward("stepping_body_pose"), 0.0)

    def test_exit_rewards_are_zero_before_settling(self):
        self.robot.root_link_pos_w[0, 0] = self.exit_x - 0.01
        self.advance(4)
        self.assertEqual(self.shaping_reward("stepping_exit_level"), 0.0)
        self.assertEqual(self.shaping_reward("stepping_exit_four_support"), 0.0)


    def test_two_and_four_stones_finish_after_separate_landings(self):
        for count in (2, 4):
            with self.subTest(count=count):
                self.setUp()
                self.state["active_count"].fill_(count)
                self.state["visited"].zero_()
                self.state["exit_visited"].zero_()
                self.robot.root_link_lin_vel_w[0, 0] = 0.4
                self.feet.found.zero_()
                for leg in range(4):
                    self.feet.found[0, leg] = 1
                    self.advance(15)
                    self.assertFalse(self.state["success"].any())
                    self.advance(1)
                    self.feet.found[0, leg] = 0
                self.assertEqual(self.terminal_reward(), 40.0)
                self.assertTrue(self.env.termination_manager.get_term("stepping_succeeded").all())


    def test_weak_or_interrupted_final_foot_does_not_complete_arrival(self):
        self.state["active_count"].fill_(4)
        self.prepare_three_exit_supports()
        self.advance(16)
        self.feet.found[0, 3] = 1
        self.feet.force[0, 3, 0] = 7.0
        self.advance(20)
        self.assertEqual(int(self.state["stage"][0]), 2)
        self.feet.force[0, 3, 0] = 10.0
        self.advance(15)
        self.feet.found[0, 3] = 0
        self.advance(1)
        self.feet.found[0, 3] = 1
        self.advance(15)
        self.assertEqual(int(self.state["stage"][0]), 2)
        self.advance(1)
        self.assertEqual(int(self.state["stage"][0]), 3)


    def test_physical_failure_overrides_success_in_the_same_step(self):
        self.state["success"].fill_(True)
        self.state["success_pulse"].fill_(1.0)
        extra = TerminationTermCfg(func=lambda env: torch.ones(env.num_envs, dtype=torch.bool))
        self.env.termination_manager = TerminationManager({"physical_failure": extra, **self.terms}, self.env)
        self.assertEqual(self.terminal_reward(), -50.0)
        self.assertFalse(self.state["success"].any())


    def test_exit_level_and_four_support_rewards_follow_current_state(self):
        self.begin_top_settling()
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_level"), 0.08, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_four_support"), 0.16, places=5)
        self.tilt(15.0)
        self.feet.found[0, 3] = 0
        self.advance(4)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_level"), 0.0, places=5)
        self.assertAlmostEqual(self.shaping_reward("stepping_exit_four_support"), 0.0, places=5)


    def test_over_tilt_four_foot_hold_has_no_stability_progress(self):
        self.begin_top_settling()
        self.tilt(16.0)
        self.assertEqual(self.advance_stability_reward(200), 0.0)
        self.assertFalse(self.state["success"].any())


    def test_success_requires_exactly_one_second(self):
        self.begin_top_settling()
        self.advance(199)
        self.assertFalse(self.state["success"].any())
        self.advance(1)
        self.assertTrue(self.state["success"].all())
        self.assertEqual(self.terminal_reward(), 40.0)
        self.assertTrue(self.env.termination_manager.get_term("stepping_succeeded").all())


    def test_fifteen_degree_boundary_is_allowed(self):
        self.begin_top_settling()
        self.tilt(15.0)
        self.advance(200)
        self.assertTrue(self.state["success"].all())


    def test_excess_tilt_resets_the_continuous_timer(self):
        self.begin_top_settling()
        self.advance(100)
        self.tilt(16.0)
        self.advance(1)
        self.assertEqual(int(self.state["exit_stable_substeps"][0]), 0)
        self.tilt(0.0)
        self.advance(199)
        self.assertFalse(self.state["success"].any())
        self.advance(1)
        self.assertTrue(self.state["success"].all())


    def test_any_foot_losing_support_resets_the_continuous_timer(self):
        self.begin_top_settling()
        self.advance(100)
        self.feet.found[0, 3] = 0
        self.advance(1)
        self.assertEqual(int(self.state["exit_stable_substeps"][0]), 0)
        self.feet.found[0, 3] = 1
        self.advance(199)
        self.assertFalse(self.state["success"].any())
        self.advance(1)
        self.assertTrue(self.state["success"].all())


    def test_success_at_the_settling_deadline_wins_over_timeout(self):
        self.begin_top_settling()
        self.state["exit_stable_substeps"].fill_(199)
        self.state["exit_settle_substeps"].fill_(999)
        self.advance(1)
        self.assertEqual(self.terminal_reward(), 40.0)
        self.assertFalse(self.env.termination_manager.get_term("stepping_settle_timeout").any())


    def test_five_second_settling_timeout_still_fails_when_conditions_never_hold(self):
        self.begin_top_settling()
        self.state["exit_settle_substeps"].fill_(999)
        self.tilt(16.0)
        self.advance(1)
        self.assertEqual(self.terminal_reward(), -80.0)


    def test_each_velocity_limit_resets_the_strict_hold(self):
        for key in ("root_link_lin_vel_w", "root_link_ang_vel_w", "site_lin_vel_w"):
            with self.subTest(key=key):
                self.setUp()
                self.begin_top_settling()
                self.advance(100)
                velocity = getattr(self.robot, key)
                velocity[..., 0] = 0.5
                self.advance(1)
                self.assertEqual(int(self.state["exit_stable_substeps"][0]), 0)
                velocity.zero_()
                self.advance(199)
                self.assertFalse(self.state["success"].any())
                self.advance(1)
                self.assertTrue(self.state["success"].all())


    def test_four_foot_hold_progress_is_bounded_and_does_not_pay_repeated_half_holds(self):
        self.begin_top_settling()
        first = self.advance_stability_reward(100)
        self.assertAlmostEqual(first, 4.0, places=5)
        self.feet.found[0, 3] = 0
        self.advance(4)
        self.feet.found[0, 3] = 1
        repeated = self.advance_stability_reward(100)
        self.assertAlmostEqual(repeated, 0.0, places=6)
        final = self.advance_stability_reward(100)
        self.assertAlmostEqual(first + repeated + final, 8.0, places=5)
        self.assertEqual(self.terminal_reward(), 40.0)



    def test_exit_position_penalty_is_symmetric_around_top_stop_point(self):
        self.begin_top_settling()
        origin = self.robot.root_link_pos_w[0, 0].item()
        for displacement, expected in ((0.02, 0.0), (0.075, -0.1), (-0.075, -0.1)):
            self.robot.root_link_pos_w[0, 0] = origin + displacement
            self.advance(4)
            self.assertAlmostEqual(self.shaping_reward("stepping_exit_center"), expected, places=5)


class NativeExitSuccessTest(unittest.TestCase):
    def setUp(self):
        from sim2sim_all_work.stepping_stones_replay import SteppingStonesReplay
        self.native = SteppingStonesReplay.__new__(SteppingStonesReplay)
        n = self.native
        n.fixed_enabled = n.settling = n.finished = n.failed = n.settle_timed_out = False
        n.count = 6
        n.visited = np.ones(6, dtype=bool)
        n.exit_visited = np.ones(4, dtype=bool)
        n.exit_steps = np.zeros(4, dtype=int)
        n.exit_rewarded = np.zeros(4, dtype=bool)
        n.settle_substeps = n.stable_substeps = 0
        n.best_stable_substeps = 0
        n.exit_missing_support_time = 0.0
        n._reset_exit_hold()
        n.model = SimpleNamespace(opt=SimpleNamespace(timestep=0.005), geom_size=np.array([[0.5, 0.5, 0.1]]))
        n.body_id = 0
        n.exit_id = 0
        n.floor_height = 0.0
        n.exit_standing_height = 0.565
        n.command_speed = 0.4
        n.platforms = np.array([[0.0, 0.0, 0.1], [2.0, 0.0, 0.1]])
        n.direction = np.array([1.0, 0.0])
        n.startup_hold = StartupFourFootHold(1, "cpu")
        n.startup_hold.holding.fill_(False)
        n.foot_geoms = (1, 2, 3, 4)
        n.data = SimpleNamespace(
            xmat=np.eye(3).reshape(1, 9), xpos=np.array([[2.0, 0.0, 0.565]]),
            geom_xmat=np.tile(np.eye(3).reshape(1, 9), (5, 1)),
            geom_xpos=np.tile(np.array([[2.0, 0.0, 0.1]]), (5, 1)),
        )
        self.support = np.ones(4, dtype=bool)
        quiet = patch.object(n, '_exit_velocities_are_low', return_value=True)
        quiet.start()
        self.addCleanup(quiet.stop)


    def test_native_routes_two_and_four_stones_to_immediate_success(self):
        for count in (2, 4):
            with self.subTest(count=count):
                n = self.native
                n.count = count
                n.visited.fill(False)
                n.exit_visited.fill(False)
                n.exit_steps.fill(0)
                n.finished = n.settling = False
                for _ in range(15):
                    n._record_exit_settle(self.support, self.support)
                self.assertFalse(n.finished)
                n._record_exit_settle(self.support, self.support)
                self.assertTrue(n.finished)
                self.assertEqual(n.command(0.4), 0.0)



    def test_headless_six_stone_success_preserves_pose_until_policy_switch(self):
        from sim2sim_all_work import pointleg_sim2sim as sim2sim

        calls = []
        stepping = SimpleNamespace(
            finished=False, failed=False, settle_timed_out=False,
            command=lambda speed: speed,
        )
        sim = SimpleNamespace(
            task=sim2sim.STEPPING_TASK, stepping=stepping, command=torch.zeros(1, 3),
            control_dt=0.02, obs_dim=105, in_transition=False,
            model=SimpleNamespace(body=lambda name: SimpleNamespace(id=0)),
            mj_data=SimpleNamespace(time=0.0, xpos=np.zeros((1, 3))),
            spawn_sites={sim2sim.STEPPING_ENTRY_SLOT: object()}, observe=lambda: None,
        )

        def step(action):
            calls.append("step")
            sim.mj_data.time += sim.control_dt
            stepping.finished = True

        def reset():
            calls.append("reset")
            sim.mj_data.time = 0.0
            stepping.finished = False

        sim.step, sim.reset = step, reset
        args = SimpleNamespace(
            task=sim2sim.STEPPING_TASK, scene=None, action_delay=0, multi_policy=False,
            check_model=True, command=(0.4, 0.0, 0.0), headless=True, duration=0.04,
        )
        with patch.object(sim2sim, "PointLegSimulation", return_value=sim), patch("builtins.print"):
            sim2sim.run(args, parser=None)
        self.assertEqual(calls, ["step", "step"])
        self.assertTrue(stepping.finished)

    def test_native_approach_uses_the_same_smoothstep_and_slew_limit_as_training(self):
        n = self.native
        train = ExitSuccessTest()
        train.setUp()
        train.feet.found[0, 2:] = 0
        n.exit_visited.fill(False)
        n.model.geom_size[0, :2] = PLATFORM_SIZE / 2
        support = np.array([True, True, False, False])
        self.assertAlmostEqual(n.command(0.4), 0.4)
        for offset, steady_speed in ((-0.335, 0.4), (-0.265, 0.4), (-0.165, 0.353125),
                                     (-0.065, 0.25), (0.035, 0.146875), (0.135, 0.10), (-0.065, 0.10)):
            n.data.xpos[0, 0] = n.platforms[1, 0] + offset
            train.robot.root_link_pos_w[0, 0] = train.exit_x + offset
            for _ in range(12):
                previous = n.command(0.4)
                for _ in range(4):
                    n._record_exit_settle(support, support)
                train.advance(4)
                current = n.command(0.4)
                self.assertGreaterEqual(previous + 1e-7, current)
                self.assertLessEqual(previous - current, 0.016 + 1e-7)
                self.assertAlmostEqual(current, train.commanded_speed(), places=5)
            self.assertAlmostEqual(n.command(0.4), steady_speed, places=4)

    def test_native_four_landings_override_the_shifted_braking_zone(self):
        n = self.native
        n.exit_visited.fill(False)
        n.model.geom_size[0, :2] = PLATFORM_SIZE / 2
        n.data.xpos[0, 0] = n.platforms[1, 0] - 0.335
        n.command(0.4)
        for _ in range(8):
            n._record_exit_settle(self.support, self.support)
        self.assertTrue(n.settling)
        self.assertEqual(n.command(0.4), 0.0)

    def test_native_top_hold_matches_training(self):
        n = self.native
        n.exit_visited.fill(False)
        self.assertAlmostEqual(n.command(0.4), 0.4)
        for _ in range(7):
            n._record_exit_settle(self.support, self.support)
        self.assertFalse(n.settling)
        n._record_exit_settle(self.support, self.support)
        self.assertTrue(n.exit_visited.all())
        self.assertTrue(n.settling)
        self.assertEqual(n.command(0.4), 0.0)
        self.assertFalse(n.exit_hold_locked)
        n.data.xpos[0, 2] -= 0.10
        for tick in range(200):
            n._record_exit_settle(self.support, self.support)
            if tick % 4 == 3:
                n.command(0.4)
        self.assertEqual(n.command(0.4), 0.0)
        self.assertTrue(n.exit_hold_locked)
        self.assertFalse(n.finished)
        n.data.xpos[0, 2] += 0.10
        for _ in range(199):
            n._record_exit_settle(self.support, self.support)
        self.assertFalse(n.finished)
        n._record_exit_settle(self.support, self.support)
        self.assertTrue(n.finished)

    def test_native_front_alignment_gate_matches_training_and_rotated_course(self):
        n = self.native
        n.direction = np.array([0.0, 1.0])
        n.data.geom_xpos[2, 1] -= 0.27
        for tick in range(220):
            n._record_exit_settle(self.support, self.support)
            if tick % 4 == 3:
                n.command(0.4)
        self.assertTrue(n.exit_hold_locked)
        self.assertFalse(n.finished)
        n.data.geom_xpos[1, 1] -= 0.27
        for _ in range(4):
            n._record_exit_settle(self.support, self.support)
        self.assertEqual(n.stable_substeps, 0)
        n.data.geom_xpos[1, 1] = 0.0
        n.data.geom_xpos[2, 1] = -0.03
        for _ in range(199):
            n._record_exit_settle(self.support, self.support)
        self.assertFalse(n.finished)
        n._record_exit_settle(self.support, self.support)
        self.assertTrue(n.finished)

    def test_native_rotated_course_validates_top_bounds(self):
        n = self.native
        n.direction = np.array([0.0, 1.0])
        self.assertTrue(n._inside_exit_top(np.array([2.0, 0.4, 0.56])))
        self.assertFalse(n._inside_exit_top(np.array([2.0, 0.51, 0.56])))
        self.assertFalse(n._inside_exit_top(np.array([2.51, 0.0, 0.56])))
