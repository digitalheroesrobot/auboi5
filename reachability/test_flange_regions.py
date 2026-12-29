import unittest
from unittest.mock import Mock, patch
import numpy as np
from core.flange_regions import probe, analyze_back_regions


class Regions(unittest.TestCase):
    def setUp(self):
        self.z = np.array([0., 0., 1.])
        self.surface = Mock()
        self.surface.first_hit.side_effect = lambda a, b: (b+self.z, 0)
        self.surface.closest_point.return_value = (None, None, 40)
        self.surface.collides.return_value = False
        self.ik = Mock(lower=-np.ones(6), upper=np.ones(6))
        self.ik.solve.return_value = (np.zeros(6),)
        self.product = np.eye(4)
        self.base = np.eye(4)

    def check_point(self, scene=None):
        return probe(np.zeros(3), self.z, [-self.z], 100, self.surface,
                     self.product, self.base, self.ik, [np.zeros(6)], scene)

    def test_transform_and_back_facing(self):
        self.product[:3, :3] = [[0,0,1],[0,1,0],[-1,0,0]]
        self.product[0, 3] = 1.
        self.base[0, 3] = .4
        result = self.check_point()
        self.assertEqual(result["status"], "ik_only")
        self.assertLess(result["facing"], 0)
        p, r, _ = self.ik.solve.call_args.args
        np.testing.assert_allclose(p, [.7, 0, 0])
        np.testing.assert_allclose(r[:, 2], [-1, 0, 0])

    def test_occlusion_and_gun(self):
        self.surface.first_hit.side_effect = lambda a,b: (a, 1)
        self.assertEqual(self.check_point()["failures"]["miss_or_occluded"], 1)
        self.surface.first_hit.side_effect = lambda a,b: (b+self.z, 0)
        self.surface.collides.return_value = True
        self.assertEqual(self.check_point()["failures"]["gun_clearance"], 1)
        self.ik.solve.assert_not_called()

    def test_failures(self):
        for answer, reason in [(None, "ik"), ((np.ones(6)*2,), "limits"),
                               ((np.zeros(6),), "scene")]:
            self.ik.solve.return_value = answer
            result = self.check_point(lambda p,q: False)
            self.assertEqual(result["status"], "unresolved")
            self.assertEqual(result["failures"][reason], 1)

    def test_conveyor_samples(self):
        back = dict(normal=self.z, center=np.zeros(3), patch=7)
        coverage = Mock()
        coverage.VTKSurface.return_value = self.surface
        coverage._triangle_samples.return_value = (np.array([[20.,0,0]]), [0], [10], None, None)
        self.ik.seeds.return_value = [np.zeros(6)]
        moved = self.product.copy()
        moved[0,3] = .5
        with patch.dict("sys.modules", {"core.flange_back": Mock(identify=lambda *args:[back]),
                                        "core.fast_paint_coverage": coverage}):
            report = analyze_back_regions([], [], [7], [True], [7], dict(standoff_mm=100),
                                          "robot1", self.base, [(0,self.product),(.5,moved)],
                                          self.ik, np.zeros(6), None, lambda: None,
                                          scene_check=lambda p,q: p[0,3] > .1, angles=((0,0),))
        self.assertFalse(report["executable"])
        self.assertEqual([c["status"] for c in report["samples"][0]["checks"]],
                         ["unresolved", "point_pass"])
