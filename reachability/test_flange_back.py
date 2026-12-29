import unittest
from threading import Event
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from core.flange_back import identify, _runs, _join
from core.flange_auto import analyse, guide_curve, sample


class BackFaceTests(unittest.TestCase):
    def setUp(self):
        theta = np.arange(48)*np.pi/24
        ring = np.c_[np.cos(theta), np.sin(theta), np.zeros_like(theta)]
        v = np.vstack([r*ring+[0, 0, z] for r,z in
                       [(60, 0), (110, 0), (110, -20), (60, -20), (60, 90)]])
        self.v = Rotation.from_rotvec([.6, -.2, .5]).apply(v)+[35, 100, 230]
        faces = []
        for a,b in [(0, 48), (48, 96), (96, 144), (192, 0)]:
            for i in range(48):
                j = (i+1)%48
                faces.extend([[a+i,b+i,b+j], [a+i,b+j,a+j]])
        self.f = np.array(faces)
        self.labels = np.repeat(np.arange(4), 96)
        self.allowed = self.labels >= 0

    def detect(self, selected):
        return identify(self.v, self.f, self.labels, self.allowed, selected)

    def test_rotated_hub_and_front(self):
        back, = self.detect([0])
        self.assertAlmostEqual(back["radius"], 110)
        self.assertAlmostEqual(back["inner"], 60)
        self.assertEqual(self.detect([2]), [])
        with self.assertRaises(ValueError):
            self.detect([0, 2])
        self.allowed[0] = False
        with self.assertRaises(ValueError):
            self.detect([0])

    def test_wrap_and_blocked_transfer(self):
        valid = np.array([True]*4+[False]*3+[True]*4)
        run, = _runs(valid)
        np.testing.assert_equal(run, [8,9,10,0,1,2])
        row = np.array([0., 0., 0., 1., 0., 0.])
        arc = np.tile(row, (10, 1))
        with patch("core.flange_back._valid", return_value=False):
            self.assertIsNone(_join([arc, arc], None, lambda: None))

    def test_dispatch_and_continuous_guide(self):
        with patch("core.flange_auto._inspect", side_effect=lambda r,*a,**kw:r) as inspect:
            data = analyse(self.v, self.f, self.labels, self.allowed, [0], {0:"flange"},
                           dict(standoff_mm=50, spray_cone_angle_deg=70), 3., Event(),
                           lambda line: None, product=np.eye(4), robot_base=np.eye(4),
                           vertical_config=({}, 100, 100), robot_name="test")
        self.assertTrue(data["flange_back"])
        self.assertGreaterEqual(data["sampled_coverage_percent"], 90)
        routes = inspect.call_args.args[1]
        self.assertTrue(routes[0]["spray_on"].all())
        curve = guide_curve(routes)
        t, x, rot = sample(curve, np.eye(4), curve[0]/100)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(x, axis=0),axis=1)/np.diff(t)),100.00001)
        np.testing.assert_allclose(np.linalg.det(rot), 1.)
        self.assertFalse(data["executable"])

    def test_adaptive_tilt_depends_on_robot_side(self):
        from core.flange_back import _arcs
        back = dict(normal=np.array([0., 0., 1.]), center=np.zeros(3),
                    inner=60., radius=110.)
        with patch("core.flange_back._valid", return_value=True):
            arc, = _arcs(back, np.eye(3)[:, :2], 25, 0, 100, .76, None,
                         lambda: None, np.array([1., 0., 0.]))
        tilt = np.degrees(np.arccos(-arc[:, 5]))
        np.testing.assert_allclose(tilt[[0, 60, -1]], [47, 25, 47])
        self.assertLess(np.max(abs(np.diff(tilt))), 3.)

    def test_repair_clock_rechecks_reversed_motion(self):
        from core.flange_back_motion import back_schedules
        from core.side_motion import conveyor
        motion = dict(workspace_x_min_m=0., workspace_x_max_m=3.,
                      workspace_conveyor_speed_mm_s=30.)
        curve = (100., lambda s: np.c_[s, s*0, s*0],
                 lambda s: Rotation.identity(len(s)))
        calls = []
        def solve(model, pos, target, t, limits, stop):
            if pos[0,0] < pos[-1,0]:
                return
            calls.append(t.copy())
            yield np.zeros((len(t), 6)), None
        def bounds(*args):
            return None, dict(position_ok=True, dynamics_ok=len(calls)>1)
        with patch("core.flange_back_motion.ranked", solve), \
             patch("core.flange_back_motion.spline_bounds", bounds), \
             patch("core.flange_back_motion.aimed_frames", lambda m,p,r,a:r), \
             patch("core.flange_back_motion.demand", lambda t,q,l: np.full(len(t), 1.2)):
            path = next(back_schedules(curve, np.eye(4), np.eye(4),
                        (motion, 100., 350.), None, None, lambda: None, lambda line: None, {}))
        self.assertGreater(len(calls[1]), len(calls[0]))
        self.assertEqual(conveyor(path, np.eye(4), motion), 30.)
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        np.testing.assert_allclose(path["display_mm"][[0,-1],0], [100.,0.], atol=1e-9)
