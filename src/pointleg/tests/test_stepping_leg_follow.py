"""CPU checks for independent leg-follow landing credits."""

import unittest

import torch

from mjlab.managers.reward_manager import RewardManager
from pointleg.mdp.leg_follow import FOLLOW_REASONS, LEG_FOLLOW_TRACE_FIELDS, LegFollowTracker
from pointleg.mdp.stepping_stones import EXIT_SURFACE, stepping_metric
from pointleg.tests.test_stepping_free_gait import FreeGaitContactFixture


class LegFollowTrackerTest(unittest.TestCase):
    def setUp(self):
        self.tracker = LegFollowTracker(2, "cpu")
        self.x = torch.full((2, 4), 0.15)
        self.contact = torch.ones(2, 4, dtype=torch.bool)
        self.surface = torch.zeros(2, 4, dtype=torch.long)
        self.support = torch.ones(2, 4, dtype=torch.bool)
        self.body = torch.full((2,), 0.02)
        self.active = torch.ones(2, dtype=torch.bool)
        self.shin = torch.zeros(2, dtype=torch.bool)
        self.allowed = torch.ones(2, 4, dtype=torch.bool)
        self.tracker.reset(foot_x=self.x)

    def tick(self, count=1):
        paid = torch.zeros(2, 4, dtype=torch.long)
        for _ in range(count):
            paid += self.tracker.update(
                self.x, self.contact, self.surface, self.support, self.body,
                self.active, self.shin, self.allowed, 0.005,
            ).long()
        return paid

    def lift(self, leg=3, env=0, count=4):
        self.contact[env, leg] = False
        self.support[env, leg] = False
        return self.tick(count)

    def land(self, x, surface=0, leg=3, env=0):
        self.x[env, leg] = x
        self.surface[env, leg] = surface
        self.contact[env, leg] = True
        self.tick(7)
        self.support[env, leg] = True
        return self.tick()

    def swing(self, x, surface=0, leg=3, env=0):
        self.lift(leg, env)
        return self.land(x, surface, leg, env)

    def test_entry_preparation_is_awarded_once_per_leg(self):
        self.assertEqual(int(self.swing(0.25).sum()), 1)
        self.body += 0.02
        self.assertFalse(self.swing(0.40).any())
        self.assertEqual(int(self.tracker.entry_count[0, 3]), 1)

    def test_short_entry_step_and_stationary_tap_do_not_pay(self):
        self.assertFalse(self.swing(0.24).any())
        self.assertFalse(self.swing(0.24).any())
        self.assertEqual(int(self.tracker.entry_count.sum()), 0)

    def test_sliding_before_a_small_lift_cannot_qualify_as_preparation(self):
        self.x[0, 3] = 0.40
        self.tick()
        self.assertFalse(self.swing(0.42).any())

    def test_twenty_milliseconds_of_real_air_is_required(self):
        self.lift(count=3)
        self.assertFalse(self.land(0.40).any())
        self.assertEqual(int(self.tracker.entry_count.sum()), 0)

    def test_unloading_without_losing_physical_contact_is_not_a_swing(self):
        self.support[0, 3] = False
        self.tick(10)
        self.x[0, 3] = 0.40
        self.support[0, 3] = True
        self.assertFalse(self.tick(8).any())

    def test_other_legs_visiting_a_stone_do_not_consume_rear_credit(self):
        self.assertEqual(int(self.swing(0.40, 1, leg=0).sum()), 1)
        self.assertEqual(int(self.swing(0.40, 1, leg=3).sum()), 1)
        self.assertEqual(self.tracker.step_count[0].tolist(), [1, 0, 0, 1])

    def test_backtracking_and_repeated_surface_cannot_pay_again(self):
        self.swing(0.40, 1)
        self.body += 0.02
        self.assertFalse(self.swing(0.20, 0).any())
        self.assertFalse(self.swing(0.45, 1).any())
        self.assertEqual(int(self.tracker.step_count[0, 3]), 1)

    def test_preparation_is_closed_after_leaving_entry(self):
        self.swing(0.40, 1)
        self.body += 0.02
        self.swing(0.20, 0)
        self.assertFalse(self.swing(0.40, 0).any())
        self.assertEqual(int(self.tracker.entry_count[0, 3]), 0)

    def test_exit_has_no_duplicate_follow_reward_or_backward_credit(self):
        self.assertFalse(self.swing(1.50, EXIT_SURFACE).any())
        self.assertEqual(FOLLOW_REASONS[int(self.tracker.reason[0, 3])], "exit_reward_separate")
        self.swing(0.20, 0)
        self.assertFalse(self.swing(0.50, 1).any())

    def test_delayed_body_progress_can_settle_only_once_while_foot_stays(self):
        self.body.zero_()
        self.assertFalse(self.swing(0.40, 1).any())
        self.assertEqual(FOLLOW_REASONS[int(self.tracker.reason[0, 3])], "waiting_body")
        self.body[0] = 0.01
        self.assertEqual(int(self.tick().sum()), 1)
        self.assertFalse(self.tick(20).any())

    def test_each_leg_needs_new_body_progress_since_its_last_credit(self):
        self.swing(0.40, 1)
        self.assertFalse(self.swing(0.70, 2).any())
        self.body[0] += 0.01
        self.assertEqual(int(self.tick().sum()), 1)
        self.assertEqual(int(self.tracker.step_count[0, 3]), 2)

    def test_next_swing_expires_old_pending_credit(self):
        self.body.zero_()
        self.swing(0.40, 1)
        self.lift()
        self.assertEqual(int(self.tracker.pending_kind[0, 3]), 0)
        self.body[0] = 0.02
        self.assertFalse(self.land(0.42, 1).any())

    def test_different_confirmed_surface_expires_pending_credit(self):
        self.body.zero_()
        self.swing(0.40, 1)
        self.surface[0, 3] = 0
        self.body[0] = 0.02
        self.assertFalse(self.tick().any())
        self.assertEqual(int(self.tracker.pending_kind[0, 3]), 0)

    def test_two_confirmed_feet_are_needed_for_settlement(self):
        self.support[0, :3] = False
        self.assertFalse(self.swing(0.40, 1).any())
        self.support[0, 2] = True
        self.assertEqual(int(self.tick().sum()), 1)

    def test_shin_borrowing_blocks_credit_until_clean_support_recovers(self):
        self.shin[0] = True
        self.assertFalse(self.swing(0.40, 1).any())
        self.shin[0] = False
        self.assertEqual(int(self.tick().sum()), 1)

    def test_forbidden_right_front_swing_cannot_be_repaid_after_release(self):
        self.allowed[0, 1] = False
        self.lift(leg=1)
        self.allowed[0, 1] = True
        self.assertFalse(self.land(0.40, 1, leg=1).any())
        self.assertFalse(self.tick(20).any())
        self.assertEqual(FOLLOW_REASONS[int(self.tracker.reason[0, 1])], "startup_blocked")

    def test_blocked_first_air_substep_is_latched_even_if_released_before_air_confirmation(self):
        self.allowed[0, 1] = False
        self.lift(leg=1, count=1)
        self.allowed[0, 1] = True
        self.tick(3)
        self.assertFalse(self.land(0.40, 1, leg=1).any())

    def test_inactive_stage_cancels_pending_and_does_not_pay(self):
        self.body.zero_()
        self.swing(0.40, 1)
        self.active[0] = False
        self.body[0] = 0.02
        self.assertFalse(self.tick().any())
        self.assertEqual(int(self.tracker.pending_kind[0, 3]), 0)

    def test_two_legs_can_receive_their_own_credit_together(self):
        self.contact[0, [0, 3]] = False
        self.support[0, [0, 3]] = False
        self.tick(4)
        self.x[0, [0, 3]] = 0.40
        self.surface[0, [0, 3]] = 1
        self.contact[0, [0, 3]] = True
        self.tick(7)
        self.support[0, [0, 3]] = True
        self.assertEqual(int(self.tick().sum()), 2)

    def test_partial_reset_clears_only_selected_environment(self):
        self.swing(0.40, 1, env=0)
        self.swing(0.40, 1, env=1)
        other_elapsed = self.tracker.elapsed_s[1].clone()
        self.tracker.reset(torch.tensor([0]), foot_x=torch.full((1, 4), 0.20))
        self.assertEqual(int(self.tracker.step_count[0].sum()), 0)
        self.assertEqual(int(self.tracker.step_count[1, 3]), 1)
        self.assertEqual(float(self.tracker.elapsed_s[1]), float(other_elapsed))
        self.assertFalse(self.tracker.pending_kind[0].any())
        torch.testing.assert_close(self.tracker.last_ground_x[0], torch.full((4,), 0.20))

    def test_trace_contains_leg_specific_times_surfaces_and_outcome(self):
        self.swing(0.40, 1)
        row = dict(zip(LEG_FOLLOW_TRACE_FIELDS, self.tracker.trace_values(), strict=True))
        self.assertEqual(row["follow_rr_source_surface"], 0)
        self.assertEqual(row["follow_rr_target_surface"], 1)
        self.assertEqual(row["follow_rr_kind"], "stone")
        self.assertEqual(row["follow_rr_reason"], "paid")
        self.assertGreater(row["follow_rr_landing_s"], row["follow_rr_takeoff_s"])


class LegFollowIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.state["body_frontier_x"].copy_(self.robot.root_link_pos_w[:, 0])
        self.collect(8)
        self.env.common_step_counter += 1
        self.robot.root_link_pos_w[:, 0] += 0.02
        self.collect()
        self.rewards = RewardManager({"stepping_leg_follow": self.cfg.rewards["stepping_leg_follow"]}, self.env)

    def land_rr(self, *, surface=0, invalid=None, offset=0.0):
        self.feet.found[0, 3] = 0
        self.collect(4)
        if surface == 0:
            self.feet.pos[0, 3, 0] += 0.10
        else:
            self.feet.pos[0, 3] = self.state["stone_centers"][0, surface - 1]
            self.feet.pos[0, 3, 0] += offset
        self.robot.site_pos_w[0, 3].copy_(self.feet.pos[0, 3])
        self.feet.found[0, 3] = 1
        if invalid == "weak":
            self.feet.force[0, 3, 0] = 7.0
        elif invalid == "side":
            self.feet.normal[0, 3] = torch.tensor([1.0, 0.0, 0.0])
        elif invalid == "shin":
            self.shin.found[0, 12] = 1
            self.shin.pos[0, 12] = self.feet.pos[0, 3]
            self.shin.force[0, 12, 2] = -9.0
        self.collect(7)

    def test_preparation_requires_full_load_window_and_event_is_one_point(self):
        self.land_rr()
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.collect()
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 1.0, places=5)
        self.env.common_step_counter += 1
        self.collect(8)
        self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
        self.assertEqual(float(stepping_metric(self.env, "entry_preps_rr")[0]), 1.0)

    def test_rear_landing_on_globally_covered_stone_still_gets_credit(self):
        self.state["visited"][0, 1] = True
        self.land_rr(surface=2)
        self.collect()
        self.assertAlmostEqual(float(self.rewards.compute(0.02)[0]), 1.0, places=5)
        self.assertEqual(float(stepping_metric(self.env, "follow_steps_rr")[0]), 1.0)

    def test_same_row_bonus_requires_new_adjacent_target_and_favors_center(self):
        for start, target, offset, expected in (
            (2, 4, 0.0, 2.0), (2, 4, 0.04, 1.367879), (4, 6, 0.0, 2.0),
            (2, 6, 0.0, 0.0), (2, 2, 0.0, 0.0), (1, 3, 0.0, 0.0),
        ):
            with self.subTest(start=start, target=target, offset=offset):
                self.setUp()
                self.state["active_count"].fill_(6)
                self.state["right_platform_start"].fill_(2.7)
                self.land_rr(surface=start)
                self.collect()
                self.env.common_step_counter += 1
                self.robot.root_link_pos_w[:, 0] += 0.02
                self.land_rr(surface=target, offset=offset)
                self.collect()
                name = "stepping_same_row_landing"
                rewards = RewardManager({name: self.cfg.rewards[name]}, self.env)
                self.assertAlmostEqual(rewards.compute(0.02).item(), expected, places=5)
                self.assertEqual(stepping_metric(self.env, "fr_2_to_4").item(), 0.0)
                self.env.common_step_counter += 1
                self.robot.root_link_pos_w[:, 0] += 0.02
                self.land_rr(surface=target)
                self.collect()
                self.assertEqual(rewards.compute(0.02).item(), 0.0)

    def test_weak_side_or_shin_loaded_contact_cannot_get_credit(self):
        for invalid in ("weak", "side", "shin"):
            with self.subTest(invalid=invalid):
                self.setUp()
                self.land_rr(surface=2, invalid=invalid)
                self.collect(20)
                self.assertEqual(float(self.rewards.compute(0.02)[0]), 0.0)
                self.assertEqual(float(stepping_metric(self.env, "follow_steps_rr")[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
