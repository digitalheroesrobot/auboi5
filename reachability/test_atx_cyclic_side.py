"""The final Standard Waypoint pattern is the automatic ATX side generator."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np
from core.atx_route_draft import select_sampled_groups, sparse_group_records, report_metrics
from core.atx_catalogue import context_signature, load_catalogue, JOINT_NAMES
from core.atx_special_guides import materialize
from core.standard_target_preview import build_standard_target_preview
from core.trajectory_x_pose import generate_sparse_controls
from core.visible_side_conveyor import config
from test_visible_side import panel, VIEW
from test_standard_special_patterns import PROFILE

MOTION=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_x_resolution_mm=100.,
            workspace_conveyor_speed_mm_s=30.)
BOUNDS=(20.,150.,350.)


class CyclicATX(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.v,cls.f=panel()
        cls.l=np.ones(len(cls.f),int)
        cls.cfg=config(np.eye(4),MOTION,BOUNDS)
        cls.common=dict(surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,side_conveyor=cls.cfg)
        cls.passes={}
        for mode in ("vertical","horizontal"):
            g=[]
            poses,_=generate_sparse_controls(cls.v,cls.f,cls.l,cls.l>0,[1],PROFILE,5.,
                  **cls.common,tilt_deg=45.,stop=lambda:None,progress_callback=lambda _:None,
                  geometry_callback=g.append,side_pattern=mode)
            exact=build_standard_target_preview(cls.v,cls.f,cls.l,cls.l>0,[1],PROFILE,5.,threading.Event(),
                  **cls.common,connect_side_paths=True,standard_side_pattern=mode)["standard_side_pattern"]
            cls.passes[mode]=(poses,g[0],exact)

    def test_shared_patterns_and_moving_pose_transform(self):
        for mode,(poses,geometry,exact) in self.passes.items():
            g=geometry["special_guides"][0]
            self.assertTrue(g["cyclic_preview"])
            self.assertFalse(g["conveyor_ready"])
            self.assertEqual(exact["sampled_swept_coverage_percent"],100.)
            for key in ("pass_clock_s","pass_station_mm","pass_product_local_mm","pass_direction",
                        "pass_spray_on","pass_cycle_index","coverage_witness_passed"):
                np.testing.assert_array_equal(g["pattern"][key],exact[key])
            for p in poses:
                i=p["special_point_index"]
                self.assertAlmostEqual(p["conveyor_offset_m"],exact["pass_clock_s"][i]*.03)
                np.testing.assert_allclose(np.asarray(p["nozzle_mm"])+
                        np.asarray(self.cfg["axis"])*1000*p["conveyor_offset_m"],
                        exact["pass_station_mm"][i]-exact["entry_offset_mm"]*np.asarray(self.cfg["axis"]))
                self.assertEqual(p["spray_on"],bool(exact["pass_spray_on"][i]))
                if p["spray_on"]:self.assertGreaterEqual(p["face"],0)
                else:self.assertEqual(p["face"],-1)
            self.assertTrue(any(not p["spray_on"] for p in poses))
            self.assertEqual(poses[0]["special_point_index"],0)
            self.assertEqual(poses[-1]["special_point_index"],len(exact["pass_clock_s"])-1)
            from core.atx_preview_geometry import side_preview
            display=side_preview(g,np.eye(4),compensated=True)
            np.testing.assert_allclose(display["world_xyz_mm"],
                exact["pass_station_mm"]-exact["entry_offset_mm"]*np.asarray(self.cfg["axis"]),atol=1e-8)
            self.assertIn("Cycle / spray",display["details"])

    def catalogue(self, mode="vertical"):
        poses,geometry,_=self.passes[mode]
        grid=np.linspace(0,1,11).tolist();n=len(poses)
        sols=[dict(pose_index=i,joints_rad=[0.]*7,tcp_robot_m=[0.]*3,
                   quaternion_robot_xyzw=[0.,0.,0.,1.],actual_world_x_m=.1+p["conveyor_offset_m"])
              for i,p in enumerate(poses)]
        return dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            poses=poses,world_x_m=grid,stations=[dict(index=1,x_m=.1,solutions=sols,
            checked_ids=list(range(n)),unresolved_ids=[],reach_bound_count=n)],
            reach_bound_counts=[n]*len(grid),selected_group_ids=[1],selected_surface_ids=[1],
            surface_groups={"1":1},surface_methods={"1":"visible_side"},_standard_geometry=geometry,
            side_view=VIEW,side_conveyor=self.cfg,side_pattern=mode,
            product_world_transform=np.eye(4).tolist(),robot_world_transform=np.eye(4).tolist(),
            complete=False,elapsed_s=1.,geometry_rejections={},
            reuse_context=context_signature(self.v,self.f,self.l,self.l>0,PROFILE,5.,45.))

    def test_all_sparse_checks_do_not_authorize_execution(self):
        cat=self.catalogue()
        result=select_sampled_groups(cat)
        self.assertEqual(result["groups"],[])
        r=result["failed_groups"][0]["preview_route"]
        self.assertEqual(r["start_x_m"],.1)
        self.assertEqual(len(r["covered_pose_ids"]),len(cat["poses"]))
        self.assertTrue(r["preview_only"])
        self.assertIn("full +",report_metrics(r,30.)["status"])
        self.assertIn("100.00%",report_metrics(r,30.)["status"])
        with self.assertRaisesRegex(ValueError,"preview-only"):
            sparse_group_records(r,1.,np.eye(4),150.,cat["reuse_context"])
        with self.assertRaisesRegex(ValueError,"preview-only"):
            materialize(dict(r,preview_only=False),[],None,None,None,None,None,None,None,None,None,None)
        cat["stations"][0]["solutions"][0]["actual_world_x_m"]+=.001
        r=select_sampled_groups(cat)["failed_groups"][0]["preview_route"]
        self.assertEqual(len(r["covered_pose_ids"]),len(cat["poses"])-1)

    def test_catalogue_regenerates_exact_pattern(self):
        cat=self.catalogue("horizontal")
        payload={k:v for k,v in cat.items() if k!="_standard_geometry"}
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"report.json"
            def load():
                path.write_text(json.dumps(payload))
                return load_catalogue(path,self.v,self.f,self.l,self.l>0,PROFILE,5.,np.eye(4),np.eye(4),
                    MOTION,threading.Event(),tilt_deg=45.,progress_callback=lambda _:None,side_speed_bounds=BOUNDS)
            restored=load()
            self.assertEqual(restored["side_pattern"],"horizontal")
            self.assertTrue(restored["_standard_geometry"]["special_guides"][0]["cyclic_preview"])
            self.assertEqual(select_sampled_groups(restored)["groups"],[])
            payload.pop("side_pattern")
            with self.assertRaisesRegex(ValueError,"Historical side generator changed"):load()

if __name__=="__main__":unittest.main()
