"""Local timing must retain the entire spray guide and re-solve on the new clock."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core.cavity_timing import slower_clock, recover
from core.flange_auto import sample
from core.side_motion import conveyor


class OpeningTiming(unittest.TestCase):
    def test_local_peak_and_tight_window(self):
        t = np.linspace(0.,5.,501)
        load = np.ones_like(t)*.5
        load[360:370] = 6.
        clock, s = slower_clock(t,150*t,load,150.,10.)
        self.assertLess(clock[-1],7.)
        self.assertLessEqual(np.diff(clock).max(),.010000001)
        np.testing.assert_allclose(s[[0,-1]],[0.,750.])
        speed = np.diff(s)/np.diff(clock)
        self.assertTrue(np.all(speed>0))
        self.assertLessEqual(speed.max(),150.00001)
        self.assertGreater(speed[0],149.)
        self.assertLess(speed.min(),25.)
        self.assertIsNone(slower_clock(t,150*t,load,150.,5.01))

    def test_recheck_every_clock_in_product_and_world_frames(self):
        def position(s):
            return np.column_stack((50*np.cos(s/50),50*np.sin(s/50),np.zeros_like(s)))

        curve = (200.,position,lambda s:Rotation.from_euler("x",s[:,None]/200))
        product = np.eye(4)
        product[0,3] = .59
        base = np.eye(4)
        base[:3,:3] = Rotation.from_euler("z",np.pi).as_matrix()
        base[0,3] = .395
        motion = dict(workspace_x_min_m=.3,workspace_x_max_m=.6,workspace_conveyor_speed_mm_s=30.)
        calls = []

        def ranked(model,points,frames,t,limits,stop):
            calls.append((points,frames,t))
            yield np.full((len(t),6),len(calls),float),None

        def check(t,q,*args):
            return None,dict(position_ok=True,dynamics_ok=len(calls)>1,velocity_ratio=[.7],
                             acceleration_ratio=[.95],margin_deg=[10.])

        with patch("core.cavity_timing.ranked",ranked), patch("core.cavity_timing.spline_bounds",check), \
                patch("core.cavity_timing.demand",side_effect=lambda t,*_:np.where(t<1.,.5,2.)):
            path = next(recover(curve,product,base,(motion,100.,350.),None,None,lambda:None,
                                lambda msg:None,None,sample(curve,product,2.),[540.],[90.]))
        self.assertEqual(len(calls),2)
        self.assertGreater(len(calls[1][2]),len(calls[0][2]))
        self.assertTrue(np.all(path["_atx_joints"]==2))
        self.assertFalse(path["executable"])
        self.assertTrue(path["spray_on"].all())
        self.assertEqual(conveyor(path,product,motion),30.)
        self.assertAlmostEqual(path["origin_x_mm"][-1],600.)
        np.testing.assert_allclose(calls[-1][0],(path["world_mm"]/1000-base[:3,3])@base[:3,:3])
        local = path["display_mm"]-1000*product[:3,3]
        np.testing.assert_allclose(np.linalg.norm(local,axis=1),50.)
        np.testing.assert_allclose(local[[0,-1]],position(np.array([0.,200.])))
        np.testing.assert_allclose(base[:3,:3]@calls[-1][1],
                                   Rotation.from_quat(path["world_quat_xyzw"]).as_matrix(),atol=1e-12)
