"""Focused CPU tests for stepping-stone swing speed costs and diagnostics."""
import unittest

import torch

from pointleg.mdp.swing_speed import (
    FOOT_SWING_REFERENCE_MPS, JOINT_SWING_REFERENCE_RADPS, SwingSpeedTracker, overspeed_cost,
)
from pointleg.robot_cfg import ESTIMATED_NO_LOAD_SPEED_RAD_S


class SwingSpeedTests(unittest.TestCase):
    def setUp(self):
        self.tracker = SwingSpeedTracker(2, "cpu")
        self.ref = torch.tensor(JOINT_SWING_REFERENCE_RADPS)
        self.joint = torch.zeros(2, 4, 3)
        self.foot = torch.zeros_like(self.joint)
        self.torque = torch.zeros_like(self.joint)
        self.support = torch.ones(2, 4, dtype=torch.bool)
        self.found = self.support.clone()
        self.surface = torch.zeros(2, 4, dtype=torch.long)
        self.confirmed = self.support.clone()
        self.active = torch.ones(2, dtype=torch.bool)
        self.moving = self.active.clone()

    def tick(self, n=1):
        for _ in range(n):
            self.tracker.update(self.joint, self.foot, self.torque, self.support, self.found,
                                self.surface, self.confirmed, self.moving, self.active, 0.005)

    def test_thresholds_and_sign(self):
        torch.testing.assert_close(
            overspeed_cost(torch.tensor([1., -1.1, 1.2, -1.3, 1.4, -1.5, 2.]), 1.),
            torch.tensor([0., 0., .0625, .25, .5625, 1., 1.]), atol=1e-6, rtol=1e-6,
        )

    def test_integrate_first_substep_and_worst_joint_per_leg(self):
        self.support[0, 2:] = False
        self.joint[:] = self.ref * 1.5
        self.foot[:, :, 0] = FOOT_SWING_REFERENCE_MPS * 1.5
        self.tick()
        self.assertAlmostEqual(self.tracker.joint_cost_time[0].item() * -12., -.12, places=6)
        self.assertAlmostEqual(self.tracker.foot_cost_time[0].item() * -8., -.08, places=6)
        self.assertEqual(self.tracker.joint_cost_time[1].item(), 0.)
        self.tick(3)
        self.assertAlmostEqual(self.tracker.joint_cost_time[0].item() * -12., -.48, places=6)
        self.tracker.begin_control_step(torch.tensor([True, False]))
        self.assertEqual(self.tracker.joint_cost_time[0].item(), 0.)
        self.assertGreater(self.tracker.metric("swing_peak_knee_speed_rl_radps")[0].item(), 0.)

    def test_all_legs_and_stages_use_same_threshold(self):
        self.support[:] = False
        self.joint[:] = -self.ref * 1.3
        self.moving[1] = False
        self.tick(4)
        torch.testing.assert_close(self.tracker.joint_cost_time, torch.tensor([.02, 0.]), atol=1e-6, rtol=1e-6)
        self.assertEqual(self.tracker.peak_joint[1].sum().item(), 0.)

    def test_duration_confirmed_forward_landing_and_partial_reset(self):
        self.tick()
        self.support[:, 3] = self.found[:, 3] = self.confirmed[:, 3] = False
        self.tick(12)
        self.support[:, 3] = self.found[:, 3] = True
        self.surface[:, 3] = 2
        self.tick(7)
        self.assertEqual(self.tracker.completed_count.sum().item(), 0.)
        self.confirmed[:, 3] = True
        self.tick()
        torch.testing.assert_close(self.tracker.metric("swing_duration_rr_s"), torch.tensor([.06, .06]))
        self.tick(3)
        self.assertEqual(self.tracker.metric("swing_count_rr").tolist(), [1., 1.])
        self.tracker.reset(torch.tensor([0]))
        self.assertEqual(self.tracker.metric("swing_count_rr").tolist(), [0., 1.])

    def test_diagnostic_overload_and_nonfinite(self):
        self.joint[0, 2, 0] = ESTIMATED_NO_LOAD_SPEED_RAD_S + 1.
        self.torque[0, 2, 0] = 10.
        self.joint[1, 0, 0] = float("nan")
        self.foot[1, 0, 0] = float("inf")
        self.support[:] = False
        self.tick(2)
        self.assertAlmostEqual(self.tracker.above_noload_s[0].item(), .010, places=6)
        self.assertAlmostEqual(self.tracker.above_noload_drive_s[0].item(), .005, places=6)
        self.torque[0, 2, 0] = -10.
        self.tick()
        self.assertAlmostEqual(self.tracker.above_noload_brake_s[0].item(), .005, places=6)
        self.assertTrue(torch.isfinite(self.tracker.joint_cost_time).all())
        self.assertTrue(torch.isfinite(self.tracker.foot_cost_time).all())


class CalibrationTests(unittest.TestCase):
    def test_reference_uses_larger_side_p95_and_requires_samples(self):
        from tools.calibrate_stepping_swing_speed import front_reference

        samples = {"fl": [{"peaks": [2., 4., 6., 1.]}] * 10,
                   "fr": [{"peaks": [1., 5., 5., 2.]}] * 10}
        self.assertEqual(front_reference(samples), [2., 5., 6., 2.])
        samples["fr"].pop()
        with self.assertRaises(ValueError):
            front_reference(samples)

    def test_calibration_ignores_unconfirmed_flight_and_startup(self):
        from tools.calibrate_stepping_swing_speed import completed_swings

        def row(surface, support, contact, speed, holding=False):
            return {"failed": False, "finished": False, "settling": False,
                    "startup_hold_active": holding, "swing_fl_support_surface": surface,
                    "swing_fl_effective_support": support, "swing_fl_contact_found": contact,
                    "swing_fl_hip_abduction_radps": speed, "swing_fl_hip_pitch_radps": -speed,
                    "swing_fl_knee_radps": speed, "swing_fl_foot_speed_mps": speed}

        rows = ([row(0, True, True, 100., holding=True)] * 8
                + [row(0, True, True, 0.)] * 8
                + [row(-1, False, False, 3.)] * 6
                + [row(1, True, True, 100.)] * 8
                + [row(-1, False, False, 100.)] * 10)
        swings = list(completed_swings(rows, "fl", .005))
        self.assertEqual(len(swings), 1)
        self.assertEqual(swings[0]["peaks"], [3., 3., 3., 3.])


if __name__ == "__main__":
    unittest.main()
