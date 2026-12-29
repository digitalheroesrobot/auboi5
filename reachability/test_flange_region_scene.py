import json
import unittest
from unittest.mock import Mock, patch
from threading import Event
import numpy as np
from core.flange_regions import live_regions, inspect_regions, category


class RegionScene(unittest.TestCase):
    def setUp(self):
        self.scene = Mock(model={"joints": list("abcdef")}, arm=np.zeros(6))
        self.scene.waypoint_wall_clear.return_value = True
        self.scene.valid.return_value = True
        self.model = Mock(lower=-np.ones(6), upper=np.ones(6))
        self.model.seeds.return_value = [np.zeros(6)]
        self.model.solve.return_value = (np.zeros(6),)
        self.payload = dict(distance=100, rows=[dict(point=[10,0,0], normal=[0,0,1],
                                                     axes=[[0,0,-1]], failures={})])

    def run_scene(self):
        result = live_regions(self.scene, self.model, np.eye(4), np.eye(4),
                              self.payload, lambda: None)
        self.assertFalse(result["executable"])
        return json.loads(json.dumps(result))["checks"][0]

    def test_causes(self):
        for cause in ("self", "product", "peer", "unknown"):
            self.scene.valid.return_value = False
            self.scene.collision_cause.return_value = cause
            row = self.run_scene()
            self.assertEqual(category(row), "Collision")
            self.assertEqual(row["failures"], {cause: 1})
        self.scene.waypoint_wall_clear.return_value = False
        self.assertEqual(self.run_scene()["failures"], {"wall": 1})
        self.assertEqual(self.scene.valid.call_count, 4)

    def test_color_priority(self):
        for reason, expected in [("ik","IK / limits"), ("gun_clearance","Gun"),
                                 ("miss_or_occluded","Occluded")]:
            self.assertEqual(category(dict(status="unresolved", failures={reason:1})), expected)

    def test_request_round_trip(self):
        def scan(req, *args):
            req = json.loads(json.dumps(req))
            return live_regions(self.scene, self.model, np.array(req["robot"]),
                                np.array(req["product"]), req["flange_regions"], lambda: None)
        coverage = Mock()
        surface = coverage.VTKSurface.return_value
        surface.first_hit.return_value = (np.array([10.,0.,0.]), 0)
        surface.closest_point.return_value = (None, None, 100)
        surface.collides.return_value = False
        ctx = dict(vertices=[], faces=[], product=np.eye(4))
        robot = np.eye(4)
        robot[0,3] = .1
        data = dict(profile={}, standoff_mm=100, tilt_deg=25, yaw_deg=0,
                    robot_base=robot, robot_name="robot2", region_labels=np.array([5]),
                    region_backs=[dict(normal=[0.,0.,1.], center=np.zeros(3), patch=5)],
                    coverage_surface_mm=np.array([[10.,0.,0.]]))
        with patch.dict("sys.modules", {"core.aubo_atx": Mock(run_scan=scan),
                                        "core.fast_paint_coverage": coverage}):
            _, _, checks = inspect_regions(ctx, data, 600., Event(), print)
        self.assertEqual(category(checks[0]), "Passed")
        self.assertEqual(ctx["product"][0,3], 0.)
        self.assertAlmostEqual(self.scene.place.call_args.args[0][0,3], .5)
        np.testing.assert_allclose(self.model.solve.call_args.args[0], [.51,0,.1])
        self.scene.verify.assert_called_once()

    def test_cancel_before_placement(self):
        with self.assertRaises(RuntimeError):
            live_regions(self.scene, self.model, np.eye(4), np.eye(4), self.payload,
                         Mock(side_effect=RuntimeError("cancelled")))
        self.scene.place.assert_not_called()
