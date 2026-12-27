"""Conveyor-synchronous geometry, pose admission and immutable clock."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np
from core.visible_side_conveyor import config,select
from core.trajectory_x_pose import generate_sparse_controls
from core.standard_target_preview import build_standard_target_preview
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.atx_catalogue import context_signature, load_catalogue, JOINT_NAMES
from core.trajectory_4 import at4_source_records
from AT2_Moving_Side import eligible,source_clock
from ATX_Pose_Feasibility import scan
from Compute_Backend import ComputeBackend
from test_visible_side import panel,VIEW
from test_standard_special_patterns import PROFILE
from test_atx_pose import SimModel,Scene,pose

MOTION=dict(workspace_x_min_m=0.,workspace_x_max_m=.5,workspace_x_resolution_mm=100.,
            workspace_conveyor_speed_mm_s=30.)
BOUNDS=(20.,150.,350.)

class ConveyorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v,cls.f=panel();cls.l=np.ones(len(cls.f),int);cls.allowed=cls.l>0
        cls.cfg=config(np.eye(4),MOTION,BOUNDS)
        g=[]
        cls.poses,_=generate_sparse_controls(cls.v,cls.f,cls.l,cls.allowed,[1],PROFILE,5.,
            surface_groups={1:1},methods={1:"visible_side"},tilt_deg=45.,stop=lambda:None,
            progress_callback=lambda _:None,geometry_callback=g.append,side_view=VIEW,side_conveyor=cls.cfg)
        cls.geometry=g[0];cls.guide=g[0]["special_guides"][0]
        cls.sig=context_signature(cls.v,cls.f,cls.l,cls.allowed,PROFILE,5.,45.)
    def catalogue(self):
        grid=np.arange(6)*.1;n=len(self.poses)
        # AtX anchor 0.1 only has successes. Other stationary stations do not
        # share a common set, and cannot block a valid time-dependent route.
        solutions=[dict(pose_index=i,joints_rad=[0.]*7,tcp_robot_m=[0.]*3,quaternion_robot_xyzw=[0.,0.,0.,1.],
            actual_world_x_m=.1+p["conveyor_offset_m"]) for i,p in enumerate(self.poses)]
        return dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            world_x_m=grid.tolist(),poses=self.poses,stations=[dict(index=1,x_m=.1,solutions=solutions,
            checked_ids=list(range(n)),unresolved_ids=[],reach_bound_count=n)],reach_bound_counts=[n]*6,
            selected_group_ids=[1],selected_surface_ids=[1],surface_groups={"1":1},surface_methods={"1":"visible_side"},
            _standard_geometry=self.geometry,reuse_context=self.sig,complete=False,elapsed_s=1.,geometry_rejections={},
            product_world_transform=np.eye(4).tolist(),robot_world_transform=np.eye(4).tolist(),side_view=VIEW,
            side_conveyor=self.cfg)

    def test_flat_full_coverage_zero_world_x_drift_and_alternating(self):
        g=self.guide
        self.assertTrue(g["conveyor_ready"])
        self.assertTrue(g["vertical_full_range"])
        self.assertEqual(g["vertical_target_range_mm"],[0.,100.])
        self.assertEqual(g["vertical_generated_range_mm"],[0.,100.])
        self.assertAlmostEqual(g["vertical_generated_max_stroke_mm"],100.)
        self.assertTrue(g["all_samples_covered"])
        self.assertAlmostEqual(g["coverage_percent"],100.)
        x=g["nozzle_mm"][:,0]+30*g["conveyor_clock_s"]
        self.assertLess(np.ptp(x),1e-6)
        self.assertAlmostEqual(g["conveyor_clock_s"][-1],4.)
        self.assertGreaterEqual(g["vertical_strokes"],7)
        p=np.asarray(g["phases"]);signs=[]
        for phase in dict.fromkeys(p):
            if phase.startswith("stroke_"):
                z=g["nozzle_mm"][p==phase,2];signs.append(np.sign(z[-1]-z[0]))
        self.assertTrue(np.all(np.asarray(signs[1:])*signs[:-1]==-1))
        self.assertTrue(np.all(np.diff(g["conveyor_clock_s"])>0))
        self.assertAlmostEqual(g["conveyor_reference_mm"][0],min(self.v[:,0])+10,delta=12.)
        self.assertFalse(g["conveyor_entry_is_left"])
        self.assertTrue(all("conveyor_offset_m" in p for p in self.poses))

    def test_standard_button_and_atx_use_identical_guide(self):
        result=build_standard_target_preview(self.v,self.f,self.l,self.allowed,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"side_surface"},side_view=VIEW,side_conveyor=self.cfg)
        guide=result["special_paths"][0]
        self.assertEqual(guide["side_generator"],"ATX")
        for key in ("nozzle_mm","impact_mm","quat_xyzw","control_indices","conveyor_clock_s",
                    "vertical_target_range_mm","vertical_generated_range_mm"):
            np.testing.assert_array_equal(guide[key],self.guide[key])
        self.assertEqual(guide["phases"],self.guide["phases"])

    def test_unequal_stroke_heights_do_not_crop_tall_edge(self):
        v,f=panel()
        # Tall edge at the left, shorter at the right. Original extent 150 mm.
        v[3,2]=150.;v[2,2]=60.
        g=build_standard_target_preview(v,f,self.l,self.allowed,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,
            side_conveyor=config(np.eye(4),dict(MOTION,workspace_conveyor_speed_mm_s=10.),BOUNDS))["special_paths"][0]
        self.assertEqual(g["vertical_target_range_mm"],[0.,150.])
        self.assertGreaterEqual(g["vertical_generated_range_mm"][1],150.-g["vertical_tolerance_mm"])
        self.assertGreaterEqual(g["vertical_generated_max_stroke_mm"],g["vertical_reference_max_stroke_mm"]-g["vertical_tolerance_mm"])
        if g["conveyor_ready"]:self.assertTrue(g["vertical_full_range"])
        else:self.assertTrue(g["preview_only"])

    def test_selection_export_clock_and_partial_evidence(self):
        cat=self.catalogue()
        route=select_sampled_groups(cat)["groups"][0]
        self.assertAlmostEqual(route["start_x_m"],.1);self.assertAlmostEqual(route["end_x_m"],.22)
        self.assertEqual(route["conveyor_side_report"]["pose_percent"],100.)
        self.assertIsNone(route["conveyor_side_report"]["actual_paintable_percent"])
        self.assertAlmostEqual(route["conveyor_side_report"]["pose_checked_coverage_percent"],100.)
        records=sparse_group_records(route,1.,np.eye(4),150.,self.sig)
        dense=finish_sparse_groups(records,self.v,self.f,self.l,self.allowed,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        rows=at4_source_records(dense)
        self.assertTrue(eligible(rows))
        xyz=np.asarray([r["nozzle_point_product"] for r in rows])/1000.
        q=np.asarray([r["quaternion_product_xyzw"] for r in rows])
        clock=source_clock(np.c_[xyz,q],4.,route["_special_guide"]["conveyor_speed_mm_s"]/1000.,rows=rows)
        np.testing.assert_allclose(clock,self.guide["conveyor_clock_s"],atol=1e-10)
        self.assertTrue(all(r["_atx_side_conveyor_clock"] for r in rows))
        with self.assertRaisesRegex(ValueError,"Conveyor speed changed"):
            finish_sparse_groups(records,self.v,self.f,self.l,self.allowed,PROFILE,5.,45.,1.,np.eye(4),.02,20.,350.)
        cat["stations"][0]["solutions"].pop()
        cat["stations"][0]["unresolved_ids"]=[len(self.poses)-1]
        selection=select_sampled_groups(cat)
        self.assertFalse(selection["groups"])
        report=selection["failed_groups"][0]["preview_route"]["conveyor_side_report"]
        self.assertLess(report["pose_percent"],100.)
        self.assertIsNone(report["actual_paintable_percent"])
        self.assertTrue(any(s["pose_percent"]<100. for s in report["strokes"]))

    def test_partial_coverage_is_not_a_moving_route_gate(self):
        cat=copy.deepcopy(self.catalogue())
        guide=cat["_standard_geometry"]["special_guides"][0]
        guide.update(coverage_percent=11.26,all_samples_covered=False,uncovered_samples=48647)
        route=select_sampled_groups(cat)["groups"][0]
        self.assertEqual(route["poses"],self.poses)
        self.assertEqual(route["conveyor_side_report"]["geometry_percent"],11.26)
        self.assertEqual(route["conveyor_side_report"]["pose_percent"],100.)
        from core.visible_side_conveyor import summary
        self.assertIn("11.26% (partial; informational only)",summary(route["conveyor_side_report"]))
        records=sparse_group_records(route,1.,np.eye(4),150.,self.sig)
        dense=finish_sparse_groups(records,self.v,self.f,self.l,self.allowed,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        np.testing.assert_array_equal([r["nozzle_point_product"] for r in dense],guide["nozzle_mm"])
        cat["stations"][0]["solutions"].pop()
        self.assertFalse(select_sampled_groups(cat)["groups"])

    def test_saved_catalogue_checks_speed_and_exact_x(self):
        cat=self.catalogue()
        payload={k:v for k,v in cat.items() if k!="_standard_geometry"}
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"sample.json"
            def load(motion):
                path.write_text(json.dumps(payload))
                return load_catalogue(path,self.v,self.f,self.l,self.allowed,PROFILE,5.,np.eye(4),np.eye(4),motion,
                    threading.Event(),tilt_deg=45.,side_speed_bounds=BOUNDS,progress_callback=lambda _:None)
            self.assertTrue(load(MOTION)["_standard_geometry"]["special_guides"][0]["conveyor_ready"])
            with self.assertRaisesRegex(ValueError,"Conveyor speed"):
                load(dict(MOTION,workspace_conveyor_speed_mm_s=31.))
            payload["stations"][0]["solutions"][0]["actual_world_x_m"]+=.001
            with self.assertRaisesRegex(ValueError,"moving station mismatch"):load(MOTION)

    def test_incompatible_speed_keeps_nominal_preview_no_job(self):
        cfg=config(np.eye(4),dict(MOTION,workspace_conveyor_speed_mm_s=600.),BOUNDS)
        r=build_standard_target_preview(self.v,self.f,self.l,self.allowed,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"side_surface"},side_view=VIEW,side_conveyor=cfg)
        g=r["special_paths"][0]
        self.assertFalse(g["conveyor_ready"])
        self.assertIn("Reduce conveyor speed",g["conveyor_status"])
        self.assertAlmostEqual(g["coverage_percent"],100.)

    def test_disconnected_regions_keep_exact_fragment_arrivals_no_job(self):
        v,f=panel();v=np.r_[v-[90,0,0],v+[90,0,0]];f=np.r_[f,f+4];l=np.ones(len(f),int)
        geometry=[]
        poses,_=generate_sparse_controls(v,f,l,l>0,[1],PROFILE,5.,surface_groups={1:1},
            methods={1:"visible_side"},tilt_deg=45.,stop=lambda:None,progress_callback=lambda _:None,
            geometry_callback=geometry.append,side_view=VIEW,side_conveyor=self.cfg)
        g=geometry[0]["special_guides"][0]
        self.assertTrue(g["conveyor_partial"])
        self.assertFalse(g["continuous"])
        self.assertGreater(len(g["break_before"]),1)
        self.assertTrue(all("conveyor_offset_m" in p for p in poses))
        n=len(poses)
        cat=dict(poses=poses,world_x_m=[0.,1.],stations=[dict(index=0,checked_ids=list(range(n)),
            solutions=[dict(pose_index=i,actual_world_x_m=p["conveyor_offset_m"]) for i,p in enumerate(poses)])])
        route,failure=select(cat,g,poses,None)
        self.assertIsNone(route)
        report=failure["preview_route"]["conveyor_side_report"]
        self.assertAlmostEqual(report["pose_percent"],100.)
        self.assertIsNone(report["actual_paintable_percent"])

    def test_curved_cylinder_conveyor_coverage(self):
        n=48;t=np.arange(n)*2*np.pi/n
        v=np.vstack([np.c_[np.full(n,x),80*np.cos(t),80*np.sin(t)] for x in (-70,70)])
        f=np.array([q for i in range(n) for q in [(i,(i+1)%n,i+n),((i+1)%n,(i+1)%n+n,i+n)]])
        r=build_standard_target_preview(v,f,np.ones(len(f),int),np.ones(len(f),bool),[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,
            side_conveyor=config(np.eye(4),dict(MOTION,workspace_conveyor_speed_mm_s=10.),BOUNDS))
        g=r["special_paths"][0]
        self.assertTrue(g["conveyor_ready"],g["conveyor_status"])
        self.assertAlmostEqual(g["coverage_percent"],100.)
        self.assertLessEqual(np.max(abs(g["conveyor_drift_mm"])),20.)
        self.assertTrue(np.all(g["impact_mm"][:,1]<=1e-6))
        self.assertGreater(np.ptp(g["impact_mm"][:,1]),70.)

    def test_scan_collision_at_actual_product_position(self):
        # Both TCPs at identical compensated world X; only the second arrival
        # hits the mock scene obstacle at x=.5. No reuse of the first result.
        p0=dict(pose(0),conveyor_offset_m=0.)
        p1=dict(pose(0),nozzle_mm=[-100.,0.,0.],conveyor_offset_m=.1)
        scene=Scene()
        r=scan(SimModel(),[p0,p1],np.eye(4),np.eye(4),.4,.6,.1,scene,
            workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,progress=lambda _:None)
        first=r["stations"][0]
        self.assertEqual([s["pose_index"] for s in first["solutions"]],[0])
        self.assertAlmostEqual(first["solutions"][0]["actual_world_x_m"],.4)
        self.assertEqual(first["unresolved_ids"],[1])
        self.assertIn(.5,scene.verified)
        self.assertNotIn(1,r["stations"][-1]["checked_ids"])

if __name__=="__main__":unittest.main()
