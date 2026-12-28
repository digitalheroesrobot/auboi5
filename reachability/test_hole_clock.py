import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core.standard_special_patterns import _hole_orbit
from core.trajectory_4 import at4_source_records
from Fixed_X_Dynamics import hole_sample_validator
from Hole_Clock import automatic, boundaries, candidates, slot
from Painting_Timing import retime_exterior_window, validate_paint_geometry, validation_samples
from test_d1_vertical import fixture


class HoleClockTest(unittest.TestCase):
    def setUp(self):
        self.model = fixture()
        self.model.chain[-1] = (np.array([.2, 0., .15]),
                                Rotation.from_euler("y", 90, degrees=True).as_matrix(), None, None)
        p, r, *_ = self.model.fk(np.array([.3, 1.1, -1.2, -.5, .9, 1.2]))
        self.route = _hole_orbit(1, p*1000, r[:, 2], r[:, :2], 20., 5., threading.Event(), 100.)
        self.phases = self.route["phases"]
        self.poses = np.c_[self.route["nozzle_mm"]/1000, self.route["quat_xyzw"]]
        rotations = Rotation.from_quat(self.poses[:, 3:]).as_matrix()
        self.poses[:, 3:] = Rotation.from_matrix(rotations @ (rotations[0].T @ r)).as_quat()

    def test_auto_only(self):
        rows = [dict(_atx_special_kind="hole", _hole_route=True, spray_on=True,
                     _atx_special_phase=s, _atx_calculated_speed=True,
                     surface_point_source="HOLE_INSERTION_PLANE") for s in self.phases]
        self.assertTrue(automatic(at4_source_records(rows)))
        self.assertFalse(automatic(rows[:-1]))
        rows[2]["spray_on"] = False
        self.assertFalse(automatic(rows))
        rows[2]["spray_on"] = True
        del rows[0]["_atx_calculated_speed"]
        self.assertFalse(automatic(rows))

    @patch("Electrostatic_Pose.exact_stationary_tcp", return_value=True)
    def test_slot(self, mode):
        meta = {i:(s, 10., .35) for i,s in enumerate(self.phases)}
        node = SimpleNamespace(fixed_x_auto_hole=meta, fixed_x_hole_rows=set(meta),
                               alternative_constraints={}, fixed_x_internal_rows=set())
        self.assertEqual(slot(node,list(meta),.1)[:2], (10., .35))
        self.assertIsNone(slot(node,list(meta),.36))
        mode.return_value = False
        self.assertIsNone(slot(node,list(meta),.1))
        mode.return_value = True
        meta[0] = ("insert", 9., .35)
        self.assertIsNone(slot(node,list(meta),.1))

    @patch("Painting_Timing.joint_count", return_value=6)
    def test_angled_tool(self, _count):
        v, a = np.full(6, 2.5), np.full(6, 3.)
        def solve(seconds):
            return next(candidates(self.model,self.poses,v,a,seconds,.35,
                                   boundaries(self.phases),0.,lambda:None), None)
        self.assertIsNone(solve(.01))
        q, poses, t = solve(10.)
        np.testing.assert_allclose(poses, self.poses, atol=1e-9)
        self.assertTrue(np.all(np.diff(t)>0))
        speed = np.linalg.norm(np.diff(poses[:,:3],axis=0),axis=1).sum()/10
        def check(plan):
            validate_paint_geometry(plan,self.model,poses,list(validation_samples(plan)),
                sample_validator=hole_sample_validator(self.poses,np.zeros(len(q))))
        plan = retime_exterior_window(q,self.model,v,a,paint_speed=speed,window=10.,
            maximum_speed=.35,jerk=np.full(6,np.inf),geometry_check=check,preferred_clock=t)
        self.assertAlmostEqual(plan["duration"],10.)
        self.assertEqual(len(plan["side_source_times_s"]),len(q))
