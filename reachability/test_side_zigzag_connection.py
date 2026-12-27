"""Standard-only side connector regression tests, no live ROS or GPU required."""
import ast
from pathlib import Path
import threading
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.fast_paint_coverage import VTKSurface
from core.standard_target_preview import build_standard_target_preview, _spray_ray_reaches_target
from core.visible_side_conveyor import config
from test_visible_side import panel, VIEW
from test_standard_special_patterns import PROFILE
from test_visible_side_conveyor import MOTION, BOUNDS


def build(v,f,l,view=VIEW,connect=True,selected=None,allowed=None):
    selected=sorted(set(l)) if selected is None else selected
    return build_standard_target_preview(v,f,l,l>0 if allowed is None else allowed,
        selected,PROFILE,5.,threading.Event(),surface_groups={p:p for p in selected},
        methods={p:"visible_side" for p in selected},side_view=view,
        side_conveyor=config(np.eye(4),MOTION,BOUNDS),connect_side_paths=connect)


class SideZigzagConnection(unittest.TestCase):
    def test_preserve_targets_and_synchronized_continuous_flat_preview(self):
        v,f=panel();l=np.ones(len(f),int)
        base=build(v,f,l,connect=False)
        r=build(v,f,l);g=r["side_connected_path"]
        np.testing.assert_array_equal(base["nozzle_mm"],r["nozzle_mm"])
        np.testing.assert_array_equal(base["coverage_owner_index"],r["coverage_owner_index"])
        self.assertNotIn("side_connected_path",base)
        self.assertEqual(g["status"],"CONNECTED_PREVIEW")
        self.assertFalse(g["executable"])
        self.assertTrue(g["sample_valid"].all())
        np.testing.assert_array_equal(np.sort(g["source_indices"]),np.arange(len(r["nozzle_mm"])))
        self.assertEqual(g["original_targets_covered"],len(r["nozzle_mm"]))
        self.assertEqual(g["region_count"],1)
        self.assertLess(g["stroke_count"],len(r["nozzle_mm"]))
        self.assertLess(len(g["control_rows"]),len(r["nozzle_mm"]))
        self.assertEqual(g["algorithm"],"ADAPTIVE_REGIONAL_SWEEP")
        np.testing.assert_allclose(Rotation.from_quat(g["quat_xyzw"]).as_matrix()[:,:,2],g["direction"],atol=1e-9)
        # True alternating up/down strokes, never sorted point-to-point.
        ends=np.r_[g["stroke_starts"][1:],len(g["nozzle_mm"])]
        directions=[]
        for a,b in zip(g["stroke_starts"],ends):
            rows=np.flatnonzero(g["phase"][a:b]=="stroke")+a
            directions.append(np.sign(g["nozzle_mm"][rows[-1],2]-g["nozzle_mm"][rows[0],2]))
        self.assertTrue(np.all(np.asarray(directions[1:])*directions[:-1]==-1))
        self.assertTrue(np.all(np.diff(g["clock_s"])>0))
        self.assertEqual(len(g["segment_valid"]),len(g["nozzle_mm"])-1)
        self.assertTrue(g["nominal_overlap_ok"])
        self.assertAlmostEqual(g["sampled_swept_coverage_percent"],100.)
        # Same geometry, conveyor motion is represented once, not double counted.
        x=g["nozzle_mm"][:,0]
        np.testing.assert_allclose(g["world_x_drift_mm"],x+g["conveyor_offset_mm"]-x[0])
        self.assertLess(g["max_world_x_drift_mm"],np.ptp(base["nozzle_mm"][:,0]))
        self.assertEqual(len(g["stroke_starts"]),g["stroke_count"])
        self.assertTrue(g["continuous"])

    def test_clear_ray_and_occluded_ray(self):
        v,f=panel();l=np.ones(len(f),int)
        p=np.array([0.,0.,40.]);nozzle=p+[0.,-50.,0.]
        s=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        self.assertTrue(_spray_ray_reaches_target(s,nozzle,p,0,l))
        v=np.r_[v,v+[0.,-20.,0.]];f=np.r_[f,f+4];l=np.array([1,1,2,2])
        s=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        self.assertFalse(_spray_ray_reaches_target(s,nozzle,p,0,l))

    def test_disconnected_regions_do_not_certify_air_gap(self):
        v,f=panel();v=np.r_[v,v+[300.,0.,0.]];f=np.r_[f,f+4]
        r=build(v,f,np.ones(len(f),int))
        g=r["side_connected_path"]
        self.assertFalse(g["executable"])
        x=g["nozzle_mm"][:,0]
        # The center of the empty 180 mm gap is not paintable. It may only
        # be crossed by a checked spray-off transfer or an explicit break.
        in_gap=(x>100)&(x<200)
        self.assertFalse(g["spray_on"][in_gap].any())
        self.assertTrue(in_gap.any() or len(g["break_before"])>0)
        self.assertEqual(len(g["source_indices"]),len(r["nozzle_mm"]))

    def test_camera_hidden_panel_never_becomes_anchor(self):
        v,f=panel();v=np.r_[v,v+[0.,30.,0.]];f=np.r_[f,f+4]
        r=build(v,f,np.array([1,1,2,2]))
        self.assertEqual(set(r["face_ids"]),{0,1})
        self.assertEqual(set(r["side_connected_path"]["impact_faces"][r["side_connected_path"]["spray_on"]]),{0,1})

    def test_curved_cylinder_is_covered_by_broad_sweeps(self):
        n=24;t=np.arange(n)*2*np.pi/n
        v=np.vstack([np.c_[np.full(n,x),80*np.cos(t),80*np.sin(t)] for x in (-70,70)])
        f=np.array([q for i in range(n) for q in [(i,(i+1)%n,i+n),((i+1)%n,(i+1)%n+n,i+n)]])
        r=build(v,f,np.ones(len(f),int));g=r["side_connected_path"]
        self.assertEqual(g["region_count"],1)
        self.assertLess(g["stroke_count"],len(g["source_indices"]))
        self.assertTrue(g["sampled_cad_valid"])
        self.assertTrue(g["continuous"])
        self.assertAlmostEqual(g["sampled_swept_coverage_percent"],100.)
        self.assertEqual(g["original_targets_covered"],len(g["source_indices"]))
        self.assertFalse(g["executable"])

    def test_sharp_corner_does_not_create_point_to_point_spaghetti(self):
        from test_visible_side import corner
        v,f,l,view=corner();r=build(v,f,l,view);g=r["side_connected_path"]
        self.assertEqual(g["region_count"],2)
        self.assertTrue(g["sampled_cad_valid"])
        self.assertTrue(g["continuous"])
        self.assertAlmostEqual(g["sampled_swept_coverage_percent"],100.)
        self.assertLess(g["stroke_count"],len(g["source_indices"]))
        self.assertFalse(g["executable"])

    def test_failed_turn_preserves_targets_but_prefers_continuous_partial(self):
        from unittest.mock import patch
        v,f=panel();l=np.ones(len(f),int)
        base=build(v,f,l,connect=False)
        with patch("core.side_regional_sweep._turn",return_value=(None,False)):
            r=build(v,f,l);g=r["side_connected_path"]
        self.assertEqual(g["status"],"CONNECTED_PARTIAL_COVERAGE")
        self.assertTrue(g["continuous"])
        self.assertTrue(g["sampled_cad_valid"])
        self.assertGreater(len(g["omitted_strokes"]),0)
        self.assertLess(g["sampled_swept_coverage_percent"],100.)
        self.assertEqual(len(g["source_indices"]),len(base["surface_mm"]))
        self.assertGreater(len(g["unresolved_source_indices"]),0)
        self.assertFalse(g["executable"])

    def test_ui_opt_in_and_atx_unchanged_default(self):
        root=Path(__file__).resolve().parents[1]/"aubo-painting-robot"
        module=ast.parse((root/"app/main_window.py").read_text())
        fn=next(x for x in ast.walk(module) if isinstance(x,ast.FunctionDef) and x.name=="_generate_standard_waypoints")
        self.assertTrue(any(isinstance(x,ast.keyword) and x.arg=="connect_side_paths" and x.value.value is True for x in ast.walk(fn)))
        atx=(root/"core/atx_special_guides.py").read_text()
        self.assertNotIn("connect_side_paths",atx)


if __name__=="__main__":
    unittest.main()
