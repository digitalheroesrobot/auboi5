"""Exact shared Flange and Hole geometry in the ATX scan and apply workflow."""
import copy
import json
import tempfile
import threading
import unittest
from pathlib import Path
import numpy as np
from test_standard_special_patterns import flange_mesh,bore_mesh,PROFILE
from core.standard_target_preview import build_standard_target_preview
from core.trajectory_x_pose import generate_sparse_controls
from core.atx_special_guides import recommendations,views_json
from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
from core.atx_catalogue import context_signature,load_catalogue,JOINT_NAMES


class ATXSpecialGuides(unittest.TestCase):
    def exercise(self,kind,sign=1):
        v,f,l=flange_mesh() if kind in ("flange","flange_side") else bore_mesh()
        patch_id=2 if kind=="flange_side" else 1
        allowed=np.ones(len(f),bool)
        views={1:dict(position_mm=[0.,0.,500.*sign],direction=[0.,0.,-sign],parallel=False)}
        event=threading.Event()
        exact=build_standard_target_preview(v,f,l,allowed,[patch_id],PROFILE,5.,event,
            surface_groups={patch_id:4},methods={patch_id:kind},hole_entry_views=views)["special_paths"][0]
        geometry=[]
        args=dict(surface_groups={patch_id:4},methods={patch_id:kind},tilt_deg=45.,
                  stop=lambda:None,progress_callback=lambda _:None,geometry_callback=geometry.append,hole_entry_views=views)
        poses,_=generate_sparse_controls(v,f,l,allowed,[patch_id],PROFILE,5.,**args)
        g=geometry[0]
        guide=g["special_guides"][0]
        self.assertTrue(np.asarray(guide["spray_on"],dtype=bool).all())
        for k in ("nozzle_mm","direction","quat_xyzw","spray_on","control_indices","phases"):
            np.testing.assert_array_equal(guide[k],exact[k])
        n=len(poses)
        self.assertEqual(n,len(exact["control_indices"]))
        for p,i in zip(poses,exact["control_indices"]):
            np.testing.assert_array_equal(p["nozzle_mm"],exact["nozzle_mm"][i])
            np.testing.assert_array_equal(p["quat_xyzw"],exact["quat_xyzw"][i])
            self.assertEqual(p["spray_on"],bool(exact["spray_on"][i]))
        grid=[0.,1.];ids=list(range(n))
        sols=[dict(pose_index=j,joints_rad=[0.]*7,tcp_robot_m=[0.]*3,quaternion_robot_xyzw=[0.,0.,0.,1.]) for j in ids]
        signature=context_signature(v,f,l,allowed,PROFILE,5.,45.)
        method_group=int(poses[0]["group_id"])
        self.assertEqual({int(p["group_id"]) for p in poses},{method_group})
        cat=dict(status="ATX_POSE_FEASIBILITY_ONLY",executable=False,joint_names=JOINT_NAMES,
            world_x_m=grid,poses=poses,stations=[dict(index=i,x_m=x,solutions=copy.deepcopy(sols),
                checked_ids=ids,unresolved_ids=[],reach_bound_count=n) for i,x in enumerate(grid)],
            reach_bound_counts=[n,n],selected_group_ids=[method_group],selected_surface_ids=list(g["effective_surface_groups"]),
            surface_groups={str(p):gid for p,gid in g["effective_surface_groups"].items()},
            surface_methods={str(p):m for p,m in g["effective_surface_methods"].items()},
            _standard_geometry=g,reuse_context=signature,complete=True,elapsed_s=1.,geometry_rejections={},
            product_world_transform=np.eye(4).tolist(),robot_world_transform=np.eye(4).tolist(),
            hole_entry_views=views_json(views))
        routes=select_sampled_groups(cat)["groups"]
        self.assertEqual(len(routes),1)
        rows=sparse_group_records(routes[0],1.,np.eye(4),100.,signature)
        self.assertEqual({int(r["group_id"]) for r in rows},{method_group})
        dense=finish_sparse_groups(rows,v,f,l,allowed,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        self.assertEqual({int(r["group_id"]) for r in dense},{method_group})
        self.assertTrue(all(r["spray_on"] is True for r in dense))
        np.testing.assert_array_equal([r["nozzle_point_product"] for r in dense],exact["nozzle_mm"])
        np.testing.assert_array_equal([r["quaternion_product_xyzw"] for r in dense],exact["quat_xyzw"])
        np.testing.assert_array_equal([r["spray_on"] for r in dense],exact["spray_on"])
        self.assertEqual([r["_atx_special_phase"] for r in dense],exact["phases"])
        # Persist no private guide — reconstruct it deterministically from CAD and view.
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/"result.json"
            payload={k:val for k,val in cat.items() if k!="_standard_geometry"}
            path.write_text(json.dumps(payload))
            kwargs=dict(tilt_deg=45.,progress_callback=lambda _:None)
            motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_x_resolution_mm=1000.)
            loaded=load_catalogue(path,v,f,l,allowed,PROFILE,5.,np.eye(4),np.eye(4),motion,event,**kwargs)
            np.testing.assert_array_equal(loaded["_standard_geometry"]["special_guides"][0]["nozzle_mm"],exact["nozzle_mm"])
            payload["poses"][0]["spray_on"]=not payload["poses"][0]["spray_on"]
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError,"spray phase changed"):
                load_catalogue(path,v,f,l,allowed,PROFILE,5.,np.eye(4),np.eye(4),motion,event,**kwargs)
        # A failed control must retain the entire exact guide for review.
        for station in cat["stations"]:
            station["solutions"].pop(0);station["unresolved_ids"]=[0]
        selection=select_sampled_groups(cat)
        self.assertEqual(selection["groups"],[])
        failed=selection["failed_groups"][0]["preview_route"]
        np.testing.assert_array_equal(failed["_special_guide"]["nozzle_mm"],exact["nozzle_mm"])

    def test_flange(self):self.exercise("flange")
    def test_flange_side(self):self.exercise("flange_side")
    def test_hole_from_both_entrances(self):
        for sign in (1,-1):self.exercise("hole",sign)
    def test_front_and_rim_share_one_continuous_flange_method_group(self):
        v,f,l=flange_mesh()
        geometry=[]
        poses,_=generate_sparse_controls(v,f,l,l>=0,[1,2],PROFILE,5.,
            surface_groups={1:4,2:4},methods={1:"flange",2:"flange_side"},tilt_deg=45.,
            stop=lambda:None,progress_callback=lambda _:None,geometry_callback=geometry.append)
        guides=geometry[0]["special_guides"]
        self.assertEqual(len(guides),1)
        self.assertEqual(guides[0]["kind"],"flange")
        self.assertEqual(set(guides[0]["surface_ids"]),{1,2})
        self.assertTrue(np.asarray(guides[0]["spray_on"],dtype=bool).all())
        self.assertEqual({int(p["group_id"]) for p in poses},{int(guides[0]["group_id"])})
        self.assertEqual({p["special_kind"] for p in poses},{"flange"})
        self.assertTrue(all(p["spray_on"] for p in poses))
        self.assertEqual(guides[0]["connected_stroke_count"],2)
        self.assertEqual(len(guides[0]["control_indices"]),len(poses))

        # ATX catalogue regeneration must not allocate a new group ID each time.
        regenerated=[]
        poses_again,_=generate_sparse_controls(v,f,l,l>=0,[1,2],PROFILE,5.,
            surface_groups=geometry[0]["effective_surface_groups"],
            methods=geometry[0]["effective_surface_methods"],tilt_deg=45.,
            stop=lambda:None,progress_callback=lambda _:None,geometry_callback=regenerated.append)
        self.assertEqual({int(p["group_id"]) for p in poses_again},{int(guides[0]["group_id"])})
        self.assertEqual({int(g["group_id"]) for g in regenerated[0]["special_guides"]},
                         {int(guides[0]["group_id"])})

    def test_automatic_geometry_recommendations(self):
        v,f,l=flange_mesh()
        self.assertEqual(recommendations(v,f,l,{1:"circular",2:"circular"}),{1:"flange",2:"flange_side"})
        v,f,l=bore_mesh()
        self.assertEqual(recommendations(v,f,l,{1:"internal_circular"}),{1:"hole"})

if __name__=="__main__":unittest.main()
