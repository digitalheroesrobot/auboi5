"""Adaptive AT4 clocks must share the ATX boundaries without losing witnesses."""
import unittest
from unittest.mock import patch
import numpy as np
import AT4_Planner as planner


class AdaptiveEndpoints(unittest.TestCase):
    def test_serialized_endpoint(self):
        duration=1/3
        source=np.array([0.,.121,round(duration,12)])
        joints=np.zeros((3,planner.joint_count()))
        joints[:,0]=[0.,.01,.02]
        poses=np.zeros((3,7))
        poses[:,0]=joints[:,0]
        poses[:,6]=1.
        for profile in (planner.EXTERIOR_ADAPTIVE_PROFILE,planner.SIDE_ADAPTIVE_PROFILE):
            for error in (-3e-13,3e-13):
                guide=np.array([0.,.122,duration+error])
                timing=dict(side_joint_times_s=guide,side_joint_positions_rad=joints,
                    side_joint_velocities_rad_s=np.zeros_like(joints),
                    side_joint_accelerations_rad_s2=np.zeros_like(joints))
                with patch.object(planner,"batch_fk_cpu",return_value=([],[])):
                    ref=planner.moving_pose_reference(joints,poses,None,duration,.06,lambda:None,
                        side_clock=source,side_max_speed=.35,side_guide=timing,adaptive_profile=profile)
                self.assertEqual(ref["spline"].x[-1],duration)
                self.assertEqual(ref["times"][-1],duration)
                self.assertGreater(np.diff(ref["times"]).min(),1e-6)
                self.assertIn(.122,ref["times"])
                np.testing.assert_array_equal(ref["_at4_ordered_source_times"],[0.,.121,duration])
                self.assertEqual(guide[-1],duration+error)
                self.assertEqual(source[-1],round(duration,12))

    def test_interior_source_has_priority_over_guide_and_uniform_samples(self):
        duration = .5
        source = np.array([0., .1 + 3e-13, .25, duration])
        guide = np.array([0., .1 - 3e-13, .25, duration])
        joints = np.zeros((4, planner.joint_count()))
        joints[:, 0] = np.arange(4)*.01
        poses = np.zeros((4, 7))
        poses[:, 0] = joints[:, 0]
        poses[:, 6] = 1.
        timing = dict(side_joint_times_s=guide, side_joint_positions_rad=joints,
                      side_joint_velocities_rad_s=np.zeros_like(joints),
                      side_joint_accelerations_rad_s2=np.zeros_like(joints))
        with patch.object(planner, "batch_fk_cpu", return_value=([], [])):
            result = planner.moving_pose_reference(
                joints, poses, None, duration, .06, lambda: None,
                side_clock=source, side_max_speed=.35, side_guide=timing,
                adaptive_profile=planner.EXTERIOR_ADAPTIVE_PROFILE)
        self.assertGreater(np.diff(result["times"]).min(), .0049)
        self.assertTrue(np.isin(source, result["times"]).all())
        np.testing.assert_array_equal(result["_at4_guide_times"], guide)
        np.testing.assert_array_equal(result["spline"].x, guide)

    def test_required_knots_survive_and_invalid_clocks_fail(self):
        required = [0., .2, .2000001, .4]
        np.testing.assert_array_equal(planner.supplement_clock(required, [.20000005]), required)
        for invalid in ([0., 0.], [0., np.nan], [1., 0.]):
            with self.assertRaises(planner.PlanRejected):
                planner.supplement_clock(invalid, [.1])
