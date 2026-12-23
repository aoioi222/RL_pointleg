"""CPU checks for approximate hip symmetry and per-leg course-row alignment."""

import math
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from mjlab.managers.reward_manager import RewardManager
from pointleg.mdp.stepping_stones import (
    foot_row_alignment_cost, hip_abduction_symmetry_cost, stepping_metric,
)
from pointleg.tests.test_stepping_free_gait import FreeGaitContactFixture


class AbductionAlignmentCostTest(unittest.TestCase):
    def hip_cost(self, degrees):
        return hip_abduction_symmetry_cost(torch.deg2rad(torch.tensor(degrees, dtype=torch.float32)))

    def test_nonzero_mirrored_angles_are_allowed_without_matching_front_and_rear(self):
        cost = self.hip_cost([[20, -20, 8, -8], [0, 0, 30, -30]])
        self.assertFalse(cost.any())

    def test_small_pair_mismatch_is_allowed_for_weight_transfer(self):
        self.assertFalse(self.hip_cost([[12, -5, 3, -10]]).any())

    def test_larger_pair_errors_increase_cost_and_are_capped(self):
        cost = self.hip_cost([[14, -7, 0, 0], [20, -6, 0, 0], [20, 0, 0, 0], [30, 30, 0, 0]])
        torch.testing.assert_close(cost, torch.tensor([0.0, 0.25, 1.0, 1.0]))

    def test_rear_pair_mismatch_is_not_diluted_by_the_front_pair(self):
        torch.testing.assert_close(self.hip_cost([[10, -10, 20, 0]]), torch.ones(1))

    def test_mirrored_left_and_right_errors_have_the_same_cost(self):
        cost = self.hip_cost([[20, 5, 5, -5], [-5, -20, 5, -5]])
        self.assertAlmostEqual(float(cost[0]), float(cost[1]))

    def test_invalid_pair_does_not_hide_another_pair_violation(self):
        cost = self.hip_cost([[float("nan"), 0, 20, 0]])
        self.assertTrue(torch.isfinite(cost).all())
        self.assertAlmostEqual(float(cost[0]), 1.0, places=6)

    def test_row_alignment_allows_a_band_then_penalizes_large_deviations(self):
        error = torch.tensor([[0.0, 0.039, -0.02, 0.0], [0.08, 0.0, 0.0, 0.0], [0.0, -0.12, 0.0, 0.0]])
        torch.testing.assert_close(foot_row_alignment_cost(error), torch.tensor([0.0, 0.25, 1.0]))

    def test_each_leg_outward_or_inward_deviation_is_detected(self):
        for leg in range(4):
            for sign in (-1, 1):
                error = torch.zeros(1, 4)
                error[0, leg] = sign * 0.12
                self.assertAlmostEqual(float(foot_row_alignment_cost(error)[0]), 1.0, places=6)

    def test_invalid_row_sample_does_not_hide_another_foot(self):
        cost = foot_row_alignment_cost(torch.tensor([[float("nan"), -0.12, 0.0, 0.0]]))
        self.assertTrue(torch.isfinite(cost).all())
        self.assertAlmostEqual(float(cost[0]), 1.0, places=6)

    def test_invalid_cost_parameters_are_rejected(self):
        for kwargs in ({"tolerance_degrees": -1}, {"scale_degrees": 0}, {"scale_degrees": float("nan")}):
            with self.assertRaises(ValueError):
                hip_abduction_symmetry_cost(torch.zeros(1, 4), **kwargs)
        for kwargs in ({"tolerance_m": -0.01}, {"scale_m": 0}, {"scale_m": float("inf")}):
            with self.assertRaises(ValueError):
                foot_row_alignment_cost(torch.zeros(1, 4), **kwargs)


class AbductionAlignmentIntegrationTest(FreeGaitContactFixture, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.robot = self.env.scene["robot"].data
        self.row_y = self.state["stone_centers"][:, :2, 1].repeat(1, 2)
        self.robot.site_pos_w[..., 1] = self.row_y
        self.feet.pos[..., 1] = self.row_y
        self.set_hips([10, -10, 7, -7])

    def set_hips(self, degrees):
        self.robot.joint_pos[:, self.state["hip_abduction_ids"]] = torch.deg2rad(torch.tensor(degrees, dtype=torch.float32))

    def reward(self, name):
        return float(RewardManager({name: self.cfg.rewards[name]}, self.env).compute(self.env.step_dt)[0])

    def test_approximate_symmetry_and_aligned_feet_get_no_static_positive_reward(self):
        self.collect(4)
        self.assertEqual(self.reward("stepping_hip_abduction_symmetry"), 0.0)
        self.assertEqual(self.reward("stepping_foot_row_alignment"), 0.0)

    def test_large_hip_pair_error_is_integrated_at_physics_frequency(self):
        self.set_hips([20, 0, 7, -7])
        self.collect(4)
        self.assertAlmostEqual(self.reward("stepping_hip_abduction_symmetry"), -0.08, places=6)
        self.assertAlmostEqual(float(stepping_metric(self.env, key="hip_abduction_front_pair_error_deg")[0]), 20.0, places=5)
        self.assertEqual(float(stepping_metric(self.env, key="hip_abduction_rear_pair_error_deg")[0]), 0.0)

    def test_small_hip_pair_error_is_gradual(self):
        self.set_hips([20, -6, 7, -7])
        self.collect(4)
        self.assertAlmostEqual(self.reward("stepping_hip_abduction_symmetry"), -0.02, places=6)

    def test_airborne_outward_foot_is_charged_without_waiting_for_touchdown(self):
        self.feet.found[0, 2] = 0
        self.robot.site_pos_w[0, 2, 1] += 0.12
        self.collect(4)
        self.assertAlmostEqual(self.reward("stepping_foot_row_alignment"), -0.08, places=6)
        self.assertAlmostEqual(float(stepping_metric(self.env, key="foot_row_error_rl_m")[0]), 0.12, places=6)

    def test_loaded_or_flickering_foot_cannot_hide_the_lateral_error(self):
        self.robot.site_pos_w[0, 3, 1] -= 0.12
        for substep in range(4):
            self.feet.found[0, 3] = substep % 2
            self.collect()
        self.assertAlmostEqual(self.reward("stepping_foot_row_alignment"), -0.08, places=6)

    def test_symmetrically_wide_legs_are_still_penalized_by_foot_alignment(self):
        self.set_hips([30, -30, 30, -30])
        self.robot.site_pos_w[..., 1] += torch.tensor([0.12, -0.12, 0.12, -0.12])
        self.collect(4)
        self.assertEqual(self.reward("stepping_hip_abduction_symmetry"), 0.0)
        self.assertAlmostEqual(self.reward("stepping_foot_row_alignment"), -0.08, places=6)

    def test_global_environment_offset_does_not_change_the_course_rows(self):
        self.env.scene.env_origins[:, 1] += 5.0
        self.robot.site_pos_w[..., 1] += 5.0
        self.feet.pos[..., 1] += 5.0
        self.collect(4)
        self.assertEqual(self.reward("stepping_foot_row_alignment"), 0.0)

    def test_rotating_sole_site_does_not_create_a_false_outward_displacement(self):
        self.robot.site_quat_w[0, 0] = torch.tensor([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0])
        self.robot.site_pos_w[0, 0, 1] = self.row_y[0, 0] + 0.03 + 0.025
        self.robot.site_pos_w[0, 0, 2] = 0.225
        self.feet.found[0, 0] = 0
        self.collect(4)
        self.assertEqual(self.reward("stepping_foot_row_alignment"), 0.0)

    def test_new_control_step_clears_costs_but_retains_peak_diagnostics(self):
        self.set_hips([20, 0, 7, -7])
        self.robot.site_pos_w[0, 3, 1] -= 0.12
        self.collect(4)
        self.env.common_step_counter += 1
        self.set_hips([10, -10, 7, -7])
        self.robot.site_pos_w[..., 1] = self.row_y
        self.collect(4)
        self.assertEqual(self.reward("stepping_hip_abduction_symmetry"), 0.0)
        self.assertEqual(self.reward("stepping_foot_row_alignment"), 0.0)
        self.assertAlmostEqual(float(self.state["peak_hip_abduction_pair_error_deg"][0]), 20.0, places=5)
        self.assertAlmostEqual(float(self.state["peak_foot_row_error_m"][0]), 0.12, places=6)

    def test_exit_settling_allows_wider_platform_footholds_but_keeps_soft_hip_symmetry(self):
        self.state["stage"].fill_(3)
        self.set_hips([20, 0, 7, -7])
        self.robot.site_pos_w[0, 3, 1] -= 0.12
        self.collect(4)
        self.assertEqual(self.reward("stepping_foot_row_alignment"), 0.0)
        self.assertAlmostEqual(self.reward("stepping_hip_abduction_symmetry"), -0.08, places=6)

    def test_roll_is_logged_separately_from_relative_hip_pair_angles(self):
        angle = math.radians(20)
        self.robot.projected_gravity_b[0] = torch.tensor([0.0, -math.sin(angle), -math.cos(angle)])
        self.collect(4)
        self.assertEqual(self.reward("stepping_hip_abduction_symmetry"), 0.0)
        self.assertAlmostEqual(float(stepping_metric(self.env, key="body_roll_error_deg")[0]), 20.0, places=5)


class NativePostureTraceTest(unittest.TestCase):
    def test_native_logs_signed_angles_pair_errors_and_foot_row_deviations(self):
        from sim2sim_all_work.stepping_stones_replay import STEPPING_POSTURE_TRACE_FIELDS, SteppingStonesReplay
        native = SteppingStonesReplay.__new__(SteppingStonesReplay)
        native.joint_qpos_ids = np.arange(12)
        native.foot_geoms = tuple(range(4))
        native.entry_id = 0
        native.model = SimpleNamespace(geom_size=np.array([[0.5, 0.5, 0.1]]))
        native.platforms = np.array([[0.0, 0.0, 0.2], [2.0, 0.0, 0.2]])
        native.stones = np.array([[1.0, 0.2, 0.2], [1.3, -0.2, 0.2]])
        native.direction = np.array([1.0, 0.0])
        native.body_id = 0
        qpos = np.zeros(12)
        qpos[::3] = np.deg2rad([10, -10, 7, -7])
        angle = math.radians(15)
        rotation = np.array([[1, 0, 0], [0, math.cos(angle), -math.sin(angle)], [0, math.sin(angle), math.cos(angle)]])
        native.data = SimpleNamespace(qpos=qpos, geom_xpos=np.array([[0,0.2,0.2], [0,-0.2,0.2], [0,0.2,0.2], [0,-0.2,0.2]]), xmat=rotation.reshape(1,9))
        values = native._posture_trace_values()
        self.assertEqual(len(values), len(STEPPING_POSTURE_TRACE_FIELDS))
        np.testing.assert_allclose(values[:4], [10, -10, 7, -7])
        np.testing.assert_allclose(values[4:10], np.zeros(6), atol=1e-12)
        self.assertAlmostEqual(values[-1], 15.0)


if __name__ == "__main__":
    unittest.main()
