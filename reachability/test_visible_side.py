"""Exact camera-scoped geometry and ATX handover, without a live robot."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from core.atx_catalogue import context_signature,load_catalogue,JOINT_NAMES
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.standard_target_preview import build_standard_target_preview
from core.trajectory_x_pose import generate_sparse_controls
from test_standard_special_patterns import PROFILE

VIEW=dict(position_mm=[0.,-500.,50.],direction=[0.,1.,0.],parallel=True,vertical=[0.,0.,1.])
def panel():
    return np.array([[-60.,0.,0.],[60.,0.,0.],[60.,0.,100.],[-60.,0.,100.]]),np.array([[0,1,2],[0,2,3]])
def corner():
    v=np.array([[0.,0.,0.],[100.,0.,0.],[100.,0.,100.],[0.,0.,100.],[0.,100.,0.],[0.,100.,100.]])
    f=np.array([[0,1,2],[0,2,3],[0,3,5],[0,5,4]])
    return v,f,np.array([1,1,2,2]),dict(VIEW,position_mm=[-500.,-500.,50.],direction=[1.,1.,0.])
def preview(v,f,l,selected,view,allowed=None):
    return build_standard_target_preview(v,f,l,l>=0 if allowed is None else allowed,selected,PROFILE,5.,
        threading.Event(),surface_groups={p:p for p in selected},methods={p:"visible_side" for p in selected},side_view=view)

class VisibleSideTests(unittest.TestCase):
    def test_hidden_selected_panel_not_painted_or_counted(self):
        v,f=panel();v=np.r_[v,v+[0.,30.,0.]];f=np.r_[f,f+4];l=np.array([1,1,2,2])
        r=preview(v,f,l,[1,2],VIEW)
        self.assertEqual(r["selected_surface_ids"],[1])
        self.assertEqual(set(r["coverage_face_ids"]),{0,1})
        self.assertEqual(set(r["face_ids"]),{0,1})
        self.assertAlmostEqual(r["selected_area_mm2"],12000.)
        self.assertAlmostEqual(r["sampled_coverage_percent"],100.)
        self.assertTrue(r["special_paths"][0]["continuous"])
        # Unselected front panel must still occlude the selected rear one.
        with self.assertRaisesRegex(ValueError,"no selected CAD surface is visible"):
            preview(v,f,l,[2],VIEW)

    def test_perspective_and_frustum_clip_partial_triangle(self):
        v,f=panel();l=np.ones(2,int)
        view=dict(VIEW,parallel=False,planes=[[-1.,0.,0.,0.]])
        r=preview(v,f,l,[1],view)
        self.assertTrue(np.all(r["coverage_surface_mm"][:,0]<=1e-6))
        self.assertTrue(np.all(r["special_paths"][0]["impact_mm"][:,0]<=1e-6))
        self.assertAlmostEqual(r["selected_area_mm2"],6000.,delta=200.)
        self.assertGreater(r["sampled_coverage_percent"],99.)

    def test_cylinder_curve_follows_visible_half_and_serpentine(self):
        n=48;t=np.arange(n)*2*np.pi/n
        v=np.vstack([np.c_[np.full(n,x),80*np.cos(t),80*np.sin(t)] for x in (-70,70)])
        f=np.array([q for i in range(n) for q in [(i,(i+1)%n,i+n),((i+1)%n,(i+1)%n+n,i+n)]])
        l=np.ones(len(f),int);r=preview(v,f,l,[1],VIEW)
        g=r["special_paths"][0]
        self.assertTrue(g["continuous"])
        self.assertAlmostEqual(r["sampled_coverage_percent"],100.)
        self.assertTrue(np.all(g["impact_mm"][:,1]<=1e-6))
        self.assertTrue(np.all(r["coverage_surface_mm"][:,1]<=1e-6))
        self.assertTrue(np.ptp(g["impact_mm"][:,1])>70.)
        phases=np.asarray(g["phases"]);directions=[]
        for i in range(1,g["vertical_strokes"]+1):
            pts=g["impact_mm"][phases==f"stroke_{i}"]
            self.assertGreater(len(pts),2)
            directions.append(np.sign(pts[-1,2]-pts[0,2]))
        self.assertTrue(np.all(np.asarray(directions[1:])*directions[:-1]==-1))
        np.testing.assert_allclose(np.linalg.norm(g["nozzle_mm"]-g["impact_mm"],axis=1),50.05,atol=1e-7)

    def test_corner_45_degree_dual_surface_and_no_auto_expansion(self):
        v,f,l,view=corner();r=preview(v,f,l,[1,2],view)
        g=r["special_paths"][0]
        self.assertEqual(g["surface_ids"],[1,2])
        self.assertTrue(g["continuous"])
        self.assertAlmostEqual(r["sampled_coverage_percent"],100.)
        self.assertTrue(g["shared_transitions"])
        self.assertAlmostEqual(g["shared_transitions"][0]["tilt_deg"],45.)
        axes=g["direction"][np.asarray(g["phases"])=="shared"]
        self.assertTrue(np.any(np.linalg.norm(axes-[2**-.5,2**-.5,0.],axis=1)<1e-8))
        self.assertLessEqual(np.max(np.rad2deg(np.arccos(np.clip(np.sum(g["direction"][:-1]*g["direction"][1:],axis=1),-1,1)))),2.001)
        single=preview(v,f,l,[1],view)
        self.assertEqual(single["selected_surface_ids"],[1])
        self.assertEqual(set(single["face_ids"]),{0,1})

    def test_exact_guide_standoff_policy(self):
        from Waypoint_Alternatives import constraints_from_rows
        from Standoff_Search import distance_bounds
        row=dict(surface_point_source="VISIBLE_SIDE_SURFACE",working_distance_mm="80",
            recorded_standoff_m="0.08005",max_standoff_advance_m="0.01",
            surface_tool_x_m="0",surface_tool_y_m="0",surface_tool_z_m="0.08005",route_method="SURFACE")
        bounds=distance_bounds([row]);self.assertEqual(bounds,{1:0.})
        c=constraints_from_rows([row],bounds)[1]
        self.assertEqual(c.minimum_m,c.maximum_m)

    def test_missing_view_never_falls_back_to_all_connected_faces(self):
        v,f=panel()
        with self.assertRaisesRegex(ValueError,"current camera view"):
            preview(v,f,np.ones(2,int),[1],None)

    def test_partial_coverage_still_generates_all_visible_controls(self):
        v,f=panel();l=np.ones(2,int)
        kwargs=dict(surface_groups={1:1},methods={1:"visible_side"},tilt_deg=45.,
                    stop=lambda:None,progress_callback=lambda _:None,side_view=VIEW)
        full,_=generate_sparse_controls(v,f,l,l>0,[1],PROFILE,5.,**kwargs)
        geometry=[]
        # Only alter the diagnostic, not the checked geometry or selection.
        def partial(*a,**kw):
            result=build_standard_target_preview(*a,**kw)
            result["special_paths"][0].update(coverage_percent=11.26,all_samples_covered=False,uncovered_samples=48647)
            return result
        with patch("core.standard_target_preview.build_standard_target_preview",side_effect=partial):
            poses,_=generate_sparse_controls(v,f,l,l>0,[1],PROFILE,5.,geometry_callback=geometry.append,**kwargs)
        self.assertEqual(poses,full)
        g=geometry[0]["special_guides"][0]
        self.assertEqual(g["coverage_percent"],11.26)
        self.assertTrue(g["continuous"])

    def test_atx_exact_visible_scope_roundtrip_and_materialization(self):
        v,f,l,view=corner()
        allowed=l>=0;geometry=[]
        kwargs=dict(surface_groups={1:1,2:2},methods={1:"visible_side",2:"visible_side"},tilt_deg=45.,
                    stop=lambda:None,progress_callback=lambda _:None,geometry_callback=geometry.append,side_view=view)
        poses,_=generate_sparse_controls(v,f,l,allowed,[1,2],PROFILE,5.,**kwargs)
        g=geometry[0];guide=g["special_guides"][0]
        self.assertTrue(guide["continuous"])
        gid=guide["group_id"];n=len(poses);ids=list(range(n))
        solutions=[dict(pose_index=j,joints_rad=[0.]*7,tcp_robot_m=[0.]*3,quaternion_robot_xyzw=[0.,0.,0.,1.]) for j in ids]
        sig=context_signature(v,f,l,allowed,PROFILE,5.,45.)
        cat=dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            world_x_m=[0.,1.],poses=poses,stations=[dict(index=i,x_m=float(i),solutions=copy.deepcopy(solutions),
            checked_ids=ids,unresolved_ids=[],reach_bound_count=n) for i in range(2)],reach_bound_counts=[n,n],
            selected_group_ids=[gid],selected_surface_ids=[1,2],
            surface_groups={str(p):gid for p in (1,2)},surface_methods={str(p):"visible_side" for p in (1,2)},
            _standard_geometry=g,reuse_context=sig,complete=True,elapsed_s=1.,geometry_rejections={},
            product_world_transform=np.eye(4).tolist(),robot_world_transform=np.eye(4).tolist(),side_view=view)
        guide.update(coverage_percent=11.26,all_samples_covered=False,uncovered_samples=48647)
        routes=select_sampled_groups(cat)["groups"]
        self.assertEqual(len(routes),1)
        rows=sparse_group_records(routes[0],1.,np.eye(4),100.,sig)
        dense=finish_sparse_groups(rows,v,f,l,allowed,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        np.testing.assert_array_equal([r["nozzle_point_product"] for r in dense],guide["nozzle_mm"])
        self.assertTrue(all(r["spray_on"] for r in dense))
        self.assertTrue(all(r["surface_point_source"]=="VISIBLE_SIDE_SURFACE" for r in dense))
        self.assertEqual(set(r["face_index"] for r in dense),set(guide["impact_faces"]))
        from core.atx_route_draft import report_metrics
        self.assertIn("11.26% (partial; informational only)",report_metrics(routes[0],30.)["status"])
        disconnected=copy.deepcopy(cat)
        disconnected["_standard_geometry"]["special_guides"][0]["continuous"]=False
        selection=select_sampled_groups(disconnected)
        self.assertFalse(selection["groups"])
        self.assertEqual(selection["failed_groups"][0]["preview_route"]["poses"],poses)
        self.assertIn("Disconnected",selection["failed_groups"][0]["reason"])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"visible.json";payload={k:v for k,v in cat.items() if k!="_standard_geometry"}
            path.write_text(json.dumps(payload))
            motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_x_resolution_mm=1000.)
            loaded=load_catalogue(path,v,f,l,allowed,PROFILE,5.,np.eye(4),np.eye(4),motion,threading.Event(),tilt_deg=45.,progress_callback=lambda _:None)
            np.testing.assert_array_equal(loaded["_standard_geometry"]["special_guides"][0]["nozzle_mm"],guide["nozzle_mm"])
            payload["side_view"]=dict(view,direction=[-1.,-1.,0.])
            path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError):
                load_catalogue(path,v,f,l,allowed,PROFILE,5.,np.eye(4),np.eye(4),motion,threading.Event(),tilt_deg=45.,progress_callback=lambda _:None)

if __name__=="__main__":unittest.main()
