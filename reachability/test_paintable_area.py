import unittest
from threading import Event
from unittest.mock import Mock, patch
import numpy as np

from core.paintable_area import inspect_selection, summarize, directions
from core.flange_regions import live_regions


class StationArea(unittest.TestCase):
    def test_weighted_partial(self):
        good = dict(status="point_pass", q_rad=[0]*6, axis=[0,0,-1],
                    margin_rad=.1, nozzle_mm=[0,0,100])
        bad = dict(status="unresolved", failures={"product": 1})
        result = summarize([1,1,3], [2,2,4], [1,1,8], [good,bad,bad])
        self.assertEqual(result["passed_area_mm2"], 1)
        self.assertEqual(result["selected_area_mm2"], 10)
        np.testing.assert_allclose(result["triangle_fraction"], [.5,0])
        self.assertFalse(result["executable"])

    def test_fail_closed(self):
        for checks in ([], [dict(status="ik_only")], [dict(status="unresolved", failures={})]):
            with self.assertRaises(ValueError):
                summarize([0], [2], [1], checks)

    def test_axes(self):
        n = np.array([0.,1.,0.])
        axes = np.array(list(directions(n)))
        np.testing.assert_allclose(np.linalg.norm(axes,axis=1), 1)
        self.assertTrue(np.all(axes@n < 0))

    def test_full_cad_occlusion_and_station(self):
        try:
            import vtkmodules.vtkCommonCore
        except ImportError:
            self.skipTest("VTK required")
        # An unselected plate covers the first target but not the second.
        ctx = dict(vertices=np.array([[0,0,0],[10,0,0],[0,10,0],
                                      [500,0,0],[510,0,0],[500,10,0],
                                      [-200,-200,20],[400,-200,20],[-200,400,20]],float),
                   faces=[[0,1,2],[3,4,5],[6,7,8]], product=np.eye(4))
        data = dict(labels=[1,2,1], allowed=[True,True,False], selected={1,2},
                    profile=dict(standoff_mm=100, gun_collision_clearance_mm=2),
                    robot_base=np.eye(4), robot_name="robot2", spacing_mm=30)
        scene = Mock(model={"joints":list("abcdef")}, arm=np.zeros(6))
        scene.valid.return_value = scene.waypoint_wall_clear.return_value = True
        model = Mock(lower=-np.ones(6),upper=np.ones(6))
        model.seeds.return_value = [np.zeros(6)]
        model.solve.return_value = (np.zeros(6),)

        def scan(request, *args):
            self.assertEqual(request["robot_name"], "robot2")
            result = live_regions(scene, model, np.eye(4), np.array(request["product"]),
                                  request["flange_regions"], lambda:None)
            return dict(result, robot_model_sha256="model", workplace_sha256="cell")

        with patch.dict("sys.modules", {"core.aubo_atx":Mock(run_scan=scan)}):
            product, _, _, report = inspect_selection(ctx, data, 300, Event(), print)
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(RuntimeError):
                inspect_selection(ctx, data, 100, cancelled, print)
        self.assertEqual(product[0,3], .3)
        self.assertEqual(ctx["product"][0,3], 0)
        self.assertEqual(report["selected_area_mm2"], 100)
        self.assertEqual(report["passed_area_mm2"], 50)
        np.testing.assert_array_equal(report["categories"], ["Occluded","Passed"])
        scene.verify.assert_called_once()
