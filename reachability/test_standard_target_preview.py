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
        self.assertGreater(result["coverage_sample_count"],2)
        self.assertGreaterEqual(len(result["nozzle_mm"]),2)

    def test_footprint_reduces_waypoints_and_covers_every_planar_cell(self):
        v=np.array([[0.,0.,0.],[200.,0.,0.],[200.,200.,0.],[0.,200.,0.]])
        f=np.array([[0,1,2],[0,2,3]])
        def build(distance,overlap):
            profile=dict(standoff_mm=distance,spray_cone_angle_deg=50.,overlap_percent=overlap)
            return build_standard_target_preview(v,f,[1,1],[True,True],[1],profile,5.,
                threading.Event(),surface_groups={1:1})
        r=build(50.,40.)
        self.assertEqual(r["represented_face_count"],2)
        self.assertEqual(len(r["coverage_owner_index"]),r["coverage_sample_count"])
        self.assertLess(len(r["nozzle_mm"]),r["coverage_sample_count"]//10)
        owner=r["coverage_owner_index"]
        self.assertTrue(np.all((owner>=0)&(owner<len(r["surface_mm"]))))
        radial=np.linalg.norm(r["coverage_surface_mm"]-r["surface_mm"][owner],axis=1)
        self.assertTrue(np.all(radial+r["coverage_cell_radius_mm"]<=r["coverage_core_radius_mm"]+1e-8))
        self.assertAlmostEqual(r["weights_mm2"].sum(),40000.)
        self.assertAlmostEqual(r["coverage_weights_mm2"].sum(),40000.)
        self.assertEqual(set(r["coverage_face_ids"]),{0,1})
        self.assertGreater(len(build(50.,65.)["nozzle_mm"]),len(r["nozzle_mm"]))
        self.assertLess(len(build(75.,40.)["nozzle_mm"]),len(r["nozzle_mm"]))

    def test_opposite_surface_and_other_patch_cannot_share_footprints(self):
        from core.standard_target_preview import footprint_cover
        p=np.array([[0.,0.,0.],[0.,0.,0.],[0.,0.,0.]])
        normals=np.array([[0.,0.,1.],[0.,0.,-1.],[0.,0.,1.]])
        chosen,owner,_=footprint_cover(p,normals,np.array([1,1,2]),np.ones(3),
            np.ones(3),50.,20.,20.,threading.Event(),lambda _:None)
        self.assertEqual(len(chosen),3)
        self.assertEqual(len(set(owner)),3)

    def test_annular_preview_uses_atx_circle_controls_and_swept_coverage(self):
        from scipy.spatial import cKDTree
        n=72;t=np.arange(n)*2*np.pi/n
        v=np.r_[np.c_[35*np.cos(t),35*np.sin(t),np.zeros(n)],
                np.c_[60*np.cos(t),60*np.sin(t),np.zeros(n)]]
        f=np.array([face for i in range(n) for face in ((i,i+n,(i+1)%n+n),(i,(i+1)%n+n,(i+1)%n))])
        def build(method,allowed=None):
            mask=np.ones(len(f),bool) if allowed is None else allowed
            return build_standard_target_preview(v,f,np.ones(len(f),int),mask,[1],
                dict(standoff_mm=50.,spray_cone_angle_deg=50.,overlap_percent=40.),
                5.,threading.Event(),surface_groups={1:1},methods={1:method})
        ring=build("circular")
        scattered=build("contour")
        self.assertEqual(len(ring["circle_paths"]),1)
        self.assertTrue(ring["circle_paths"][0]["closed"])
        self.assertEqual(ring["footprint_control_count"],0)
        self.assertLess(ring["circle_control_count"],len(scattered["nozzle_mm"]))
        self.assertEqual(ring["represented_face_count"],len(f))
        self.assertAlmostEqual(ring["weights_mm2"].sum(),ring["selected_area_mm2"])
        path=ring["circle_paths"][0]
        np.testing.assert_allclose(path["nozzle_mm"][0],path["nozzle_mm"][-1],atol=1e-6)
        self.assertTrue(np.all(ring["coverage_stroke_index"]==0))
        distance,_=cKDTree(path["surface_mm"]).query(ring["coverage_surface_mm"])
        self.assertTrue(np.all(distance+ring["coverage_cell_radius_mm"]<=ring["footprint_mm"]/2+1e-8))
        delta=ring["nozzle_mm"]-ring["surface_mm"]
        np.testing.assert_allclose(np.linalg.norm(delta,axis=1),50.)
        np.testing.assert_allclose(delta/50.,ring["normal"],atol=1e-12)
        mask=np.ones(len(f),bool);mask[:24]=False
        partial=build("circular",mask)
        self.assertEqual(partial["represented_face_count"],int(mask.sum()))
        self.assertTrue(all(not route["closed"] for route in partial["circle_paths"]))
        self.assertTrue(np.all(mask[partial["face_ids"]]))
        self.assertTrue(np.all(mask[partial["coverage_face_ids"]]))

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

    def test_real_aubo_gate_leaves_geometry_preview_enabled_during_moveit_startup(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        path=Path(__file__).resolve().parents[1]/"aubo-painting-robot/app/aubo_main.py"
        cls=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=="AuboWindow")
        gate=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="_gate")
        env={"REASON":"legacy runtime blocked"}
        exec(compile(ast.Module(body=[gate],type_ignores=[]),str(path),"exec"),env)
        names=("standard_waypoints_button","standard_waypoint_report_button","analyse_trajectory_button",
               "atx_button","analyse_trajectory_2_button","runtime_retry_button")
        ui=SimpleNamespace(**{name:Mock() for name in names},_simulation_starting=True)
        env["_gate"](ui)
        ui.standard_waypoints_button.setEnabled.assert_not_called()
        ui.standard_waypoint_report_button.setEnabled.assert_not_called()
        ui.analyse_trajectory_button.setEnabled.assert_called_once_with(False)
        ui.analyse_trajectory_2_button.setEnabled.assert_called_once_with(False)
        # The subclass must inherit the pure preview, not alias it to _blocked.
        for n in cls.body:
            if isinstance(n,ast.FunctionDef):
                self.assertNotEqual(n.name,"_generate_standard_waypoints")
            if isinstance(n,ast.Assign):
                self.assertFalse(any(isinstance(t,ast.Name) and t.id=="_generate_standard_waypoints" for t in n.targets))
        self.assertTrue(any(isinstance(n,ast.Assign) and
                        any(isinstance(t,ast.Name) and t.id=="_start_standard_checked_candidates" for t in n.targets)
                        and isinstance(n.value,ast.Name) and n.value.id=="_blocked" for n in cls.body))


if __name__=="__main__":unittest.main()
