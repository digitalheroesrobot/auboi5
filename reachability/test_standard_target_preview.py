"""Independent target design: no IK, collision filter, or motion authority."""
import ast
from pathlib import Path
import threading
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from core.standard_target_preview import build_standard_target_preview


class TargetPreviewTests(unittest.TestCase):
    def setUp(self):
        # Two selected angled faces plus an unrelated robot-owned surface.
        self.v=np.array([[0.,0.,0.],[20.,0.,0.],[0.,20.,0.],
                         [0.,0.,20.],[20.,0.,20.],[0.,20.,20.]])
        self.f=np.array([[0,1,2],[0,2,3],[3,4,5]])
        self.labels=np.array([1,2,3])
        self.allowed=np.array([True,True,False])
        self.profile=dict(standoff_mm=55.,spray_cone_angle_deg=50.,overlap_percent=40.)

    def build(self,**kwargs):
        return build_standard_target_preview(self.v,self.f,self.labels,self.allowed,
            [1,2],self.profile,8.,threading.Event(),surface_groups={1:7,2:8},**kwargs)

    def test_every_selected_face_with_exact_nominal_pose(self):
        result=self.build()
        self.assertFalse(result["executable"])
        self.assertEqual(set(result["face_ids"]),{0,1})
        self.assertEqual(set(result["group_ids"]),{7,8})
        self.assertEqual(result["selected_face_count"],2)
        self.assertEqual(result["represented_face_count"],2)
        self.assertAlmostEqual(result["represented_area_mm2"],result["selected_area_mm2"])
        delta=result["nozzle_mm"]-result["surface_mm"]
        np.testing.assert_allclose(np.linalg.norm(delta,axis=1),55.)
        np.testing.assert_allclose(delta/55.,result["normal"],atol=1e-12)
        axes=Rotation.from_quat(result["quat_xyzw"]).as_matrix()[:,:,2]
        np.testing.assert_allclose(axes,-result["normal"],atol=1e-12)
        self.assertLessEqual(result["resolution_mm"],result["footprint_mm"]/2)
        self.assertLessEqual(result["resolution_mm"],result["pitch_mm"])
        self.assertAlmostEqual(result["weights_mm2"].sum(),400.)

    def test_coverage_design_does_not_call_existing_geometry_or_robot_screen(self):
        with (patch("core.standard_waypoints.generate_and_screen",side_effect=AssertionError("screen")),
             patch("core.standard_waypoints.generate_standard_geometry",side_effect=AssertionError("filter"))):
            result=self.build()
        self.assertGreater(len(result["nozzle_mm"]),2)

    def test_budget_never_silently_drops_targets(self):
        with self.assertRaisesRegex(ValueError,"sampling budget exceeded"):
            self.build(sample_budget=2)

    def test_unassigned_selection_rejected(self):
        with self.assertRaisesRegex(ValueError,"assigned"):
            build_standard_target_preview(self.v,self.f,self.labels,self.allowed,
                [1,3],self.profile,8.,threading.Event(),surface_groups={1:7,3:8})

    def test_button_starts_preview_not_screen(self):
        path=Path(__file__).resolve().parents[1]/"aubo-painting-robot/app/main_window.py"
        methods={n.name:n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef)}
        fn=methods["_generate_standard_waypoints"]
        self.assertTrue(any(isinstance(n,ast.Name) and n.id=="build_standard_target_preview" for n in ast.walk(fn)))
        self.assertFalse(any(isinstance(n,ast.Name) and n.id=="generate_and_screen" for n in ast.walk(fn)))
        fn=methods["_standard_target_preview_completed"]
        self.assertTrue(any(isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=="exec" for n in ast.walk(fn)))


if __name__=="__main__":unittest.main()
