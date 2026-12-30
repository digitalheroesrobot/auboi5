import unittest
import numpy as np
from types import SimpleNamespace
from unittest.mock import patch
from core.f6_envelope import balanced_shift
from core.atxx_auto import preflight


class Envelope(unittest.TestCase):
    def test_off_axis_and_rotated_base(self):
        base=np.eye(4)
        base[:2,:2]=[[0,-1],[1,0]]
        base[:3,3]=[1.,.2,.3]
        model=SimpleNamespace(chain=[(np.array([0.,.1,0.]),)])
        # Shoulder at X=900. Equal distances at 200*dx*2=150**2.
        world=np.array([[800.,350.,300.],[1000.,200.,300.]])
        for shift in (-500.,0.,789.):
            base[0,3]=1+shift/1000
            points=world+[shift,0,0]
            self.assertAlmostEqual(balanced_shift(points,base,model,-200,200),56.25,places=4)
            self.assertAlmostEqual(balanced_shift(points,base,model,-10,8),8.,places=4)
        with self.assertRaises(ValueError):
            balanced_shift(world,base,model,20.,10.)

    def test_lower_acceleration_burden_and_untrusted_hint(self):
        src=dict(time_s=np.array([0.,.005]),origin_x_mm=np.array([0.,.1]),
                 display_mm=np.zeros((2,3)),world_quat_xyzw=np.tile([0.,0.,0.,1.],(2,1)))
        q=np.zeros((2,6))
        def check(t,joints,*args):
            return None,dict(position_ok=True,dynamics_ok=True,margin_deg=[50.],
                             velocity_ratio=[.6],acceleration_ratio=[.99 if joints is q else .49])
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=2.,workspace_conveyor_speed_mm_s=20.)
        with patch("Trajectory_Search.ranked",return_value=[(q,[1]),(q+1,[1])]), \
             patch("Trajectory_Search.spline_bounds",side_effect=check):
            out,it=preflight(src,(100.,100.1),np.eye(4),np.eye(4),motion,None,None,lambda:None,
                             redistribute=False)
        np.testing.assert_array_equal(out["_atx_joints"],q+1)
        self.assertFalse(out["executable"])
        self.assertNotIn("_atx_joints",src)
        self.assertEqual(it,0)
