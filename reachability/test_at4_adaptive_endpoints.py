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
