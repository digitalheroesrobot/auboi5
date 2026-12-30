"""Offline flange guide, moving clock and replay summary checks."""
from threading import Event
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from test_standard_special_patterns import flange_mesh, PROFILE
from test_d1_vertical import fixture
from core.flange_auto import guide_curve,schedules,circular_routes,VTKSurface
from core.side_motion import conveyor
from core.side_validation import clearance
from core.side_replay import paint_summary


class CircularExport(unittest.TestCase):
    def test_atxx_descending_starts_at_right_edge(self):
        v,f,labels=flange_mesh()
        routes=circular_routes(v,f,labels,labels==1,{1},{1:"flange"},
                               dict(PROFILE,standoff_mm=100.),5.,Event(),lambda _:None)
        pose=np.eye(4)
        pose[:3,3]=[.1,.45,.25]
        base=np.eye(4)
        base[0,3]=.9
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=.95,
                    workspace_conveyor_speed_mm_s=30.,atxx_descending=True)
        path=next(schedules(guide_curve(routes),pose,base,(motion,80.,250.),fixture(),
                            (np.full(6,2.5),np.full(6,3.)),lambda:None,lambda _:None))
        self.assertAlmostEqual(path["origin_x_mm"][-1],950.)
        self.assertEqual(conveyor(path,pose,motion),30.)

    def test_moving_rings(self):
        for distance in (50.,100.,200.):
            with self.subTest(distance=distance):
                self.check_rings(distance)

    def check_rings(self,distance):
        v,f,labels=flange_mesh()
        profile=dict(PROFILE,standoff_mm=distance)
        routes=circular_routes(v,f,labels,labels==1,{1},{1:"flange"},profile,5.,Event(),lambda _:None)
        surface=VTKSurface(v,f,profile,1.,solid_gun=True)
        curve=guide_curve(routes)
        points=routes[0]["nozzle_mm"]
        np.testing.assert_allclose(curve[1](curve[1].x),points,atol=1e-10)
        pose=np.eye(4)
        pose[:3,3]=[.1,.45,.25]
        base=np.eye(4)
        base[0,3]=.9
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=2.,workspace_conveyor_speed_mm_s=30.)
        path=next(schedules(curve,pose,base,(motion,80.,250.),fixture(),
                            (np.full(6,2.5),np.full(6,3.)),lambda:None,lambda _:None))
        self.assertEqual(conveyor(path,pose,motion),30.)
        path["flange_standoff_mm"]=distance
        clearance(path,pose,surface,lambda:None)
        self.assertTrue(path["met"])
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        axes=Rotation.from_quat(path["world_quat_xyzw"]).as_matrix()[:,:,2]
        np.testing.assert_allclose(axes,np.tile([0,0,-1],(len(axes),1)),atol=1e-9)
        np.testing.assert_allclose(path["display_mm"][[0,-1]],points[[0,-1]]+pose[:3,3]*1000)
        with self.assertRaises(ValueError):
            guide_curve([dict(routes[0],kind="flange_side")])
        from unittest.mock import patch
        from core.side_replay import job
        from core.aubo_workplace import signature,STATIONS
        from core.trajectory_4 import at4_source_records
        from core.side_validation import kinematics
        from test_d1_vertical import Scene,AxialIK
        from auboi5_painting_moveit.tcp import model_identity
        from AT4_Planner import prepare,schedule_paint_only
        with patch("test_d1_vertical.AxialIK",wraps=AxialIK) as ctor:
            model=fixture()
        xml,root,tip,_=ctor.call_args.args
        spec=dict(Scene.model,urdf=xml,base=root,tip=tip,srdf="")
        bases={s:base for s in STATIONS}
        limits=(np.full(6,2.5),np.full(6,3.))
        solution=kinematics(dict(path,joint_limits=limits),base,model,lambda:None,lambda _:None)
        report=dict(solution,passed=True,scene="CLEAR_AT_SAMPLES",conveyor_mm_s=30.,
            stages={f"6-{i}":True for i in range(1,9)},at2_passed=True,at3_samples=2*len(axes)-1,
            robot_model_sha256=model_identity(spec),workplace_sha256=signature("robot1",base,bases))
        group,transform,settings=job(path,report,spec,"robot1",base,bases,pose,motion,250.)
        handoff=group["validated_job"]
        handoff["source_records"]=at4_source_records(handoff["source_records"])
        with patch("AT4_Planner.aubo_context",return_value={"station":"robot1"}):
            prepared=prepare([group],model,[*limits,np.full(6,np.inf)],settings,lambda:None)
        phases,_=schedule_paint_only(prepared,model,[*limits,np.full(6,np.inf)],settings,lambda x,q:True)
        self.assertEqual(len(phases),1)

    def test_csv_intervals(self):
        msg=paint_summary([2.,2.01,2.03],[[0,0,0],[.001,0,0],[.001,.003,0]])
        for value in ("2.000 s","2.030 s","0.030 s","100.00 mm/s","150.00 mm/s"):
            self.assertIn(value,msg)
        with self.assertRaises(ValueError):
            paint_summary([0,0],np.zeros((2,3)))

    def test_flange_npz_with_at4_export_bytes(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from core.atxx_saved import read_path
        from core.flange_auto import save_inspection

        motion = dict(workspace_x_min_m=0., workspace_x_max_m=1.,
                      workspace_conveyor_speed_mm_s=30.)
        ctx = dict(vertices=np.eye(3), faces=np.array([[0,1,2]]), product=np.eye(4),
                   vertical_config=(motion,150.,250.))
        path = dict(time_s=[0.,.01], origin_x_mm=[0.,.3], met=True, spray_on=[True,True],
                    display_mm=[[0,0,0],[1.5,0,0]], world_mm=[[0,0,0],[1.8,0,0]],
                    world_quat_xyzw=[[0,0,0,1]]*2)
        payload = (b"x,y,z\n", b'[{"group_id":1}]', b"analysis\n")
        data = dict(coverage_surface_mm=np.eye(3), coverage_face_ids=[0]*3,
                    coverage_weights_mm2=np.ones(3), coverage_owner_index=[0]*3,
                    selected_surface_ids=[1], trajectory=path,
                    six=dict(passed=True,stages={f"6-{i}":True for i in range(1,10)}),
                    at4=dict(csv=payload[2], _export_payload=payload, paint_summary="OK"))
        with TemporaryDirectory() as tmp:
            target = Path(tmp)/"flange.npz"
            save_inspection(str(target), ctx, data)
            with np.load(target, allow_pickle=False) as saved:
                at4 = json.loads(saved["at4_json"].item())
                self.assertEqual(at4["csv"].encode(),payload[2])
                self.assertEqual(tuple(x.encode() for x in at4["_export_payload"]),payload)
            self.assertIs(data["at4"]["_export_payload"],payload)
            loaded = read_path(target,"flange",ctx,None,{1})
            np.testing.assert_allclose(loaded["world_mm"],path["world_mm"])
            second = save_inspection(target,ctx,data)
            self.assertEqual(second.name,"flange_1.npz")
            with patch("numpy.savez_compressed",side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    save_inspection(Path(tmp)/"failed.npz",ctx,data)
            self.assertEqual(set(Path(tmp).iterdir()),{target,second})

    def test_failed_search_retains_inspection(self):
        from core.flange_auto import analyse,save_inspection
        from unittest.mock import patch
        import tempfile,json
        from pathlib import Path
        v,f,labels=flange_mesh()
        product=np.eye(4)
        with patch("core.aubo_preview.load_model",side_effect=OSError("model unavailable")):
            data=analyse(v,f,labels,labels==1,{1},{1:"flange"},PROFILE,5.,Event(),lambda _:None,
                         product=product,robot_base=np.eye(4),vertical_config=({},80.,250.),robot_name="robot1")
        self.assertEqual(data["reason"],"model unavailable")
        self.assertNotIn("at4",data)
        self.assertGreater(data["rings"],0)
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"flange.npz"
            file=save_inspection(file,dict(vertices=v,faces=f,product=product),data)
            self.assertEqual(file.name,"flange_failed.npz")
            with np.load(file,allow_pickle=False) as saved:
                self.assertEqual(json.loads(str(saved["flange_json"]))["standoff_mm"],50.)
                self.assertEqual(len(saved["owner"]),len(saved["points_mm"]))

    def test_distance_is_specific_to_flange(self):
        mesh=VTKSurface(np.array([[-100.,-100,0],[100.,-100,0],[0.,100,0]]),
                        np.array([[0,1,2]]),{},1.)
        for distance,nominal,ok in [(50,None,False),(50,50,True),(200,None,False),
                                    (200,200,True),(199,200,False),(201,200,False),(100,None,True)]:
            path=dict(display_mm=np.array([[0.,0.,-distance]]),world_quat_xyzw=[[0,0,0,1]],met=True)
            if nominal is not None:path["flange_standoff_mm"]=nominal
            clearance(path,np.eye(4),mesh,lambda:None)
            self.assertEqual(path["met"],ok)

    def test_verified_bolt_opening_only(self):
        from core.flange_openings import bolt_openings
        n=48
        v,f,labels=flange_mesh(n,inner=10.)
        v[:n,0]+=35.
        v=np.vstack([v,v[:n]-[0,0,20]])
        wall=np.array([[i,(i+1)%n,3*n+i] for i in range(n)])
        def detect(faces,ids):
            return bolt_openings(v,faces,ids,ids==1,[1])
        self.assertFalse(detect(f,labels))
        f=np.vstack([f,wall])
        labels=np.r_[labels,np.full(n,3)]
        holes=detect(f,labels)
        self.assertEqual(len(holes),1)
        def check(surface,x=35.,z=50.,flange=True):
            surface.flange_openings=holes
            path=dict(display_mm=np.array([[x,0,z]]),world_quat_xyzw=[[1.,0,0,0]],met=True)
            if flange:path["flange_standoff_mm"]=50.
            clearance(path,np.eye(4),surface,lambda:None)
            return path
        surface=VTKSurface(v,f,PROFILE,1.)
        result=check(surface)
        self.assertTrue(result["met"])
        self.assertTrue(result["opening_crossing"][0])
        self.assertEqual(result["spray_mm"][0],50.)
        self.assertFalse(check(surface,x=90.)["met"])
        self.assertFalse(check(surface,z=55.)["met"])
        self.assertFalse(check(surface,z=100.,flange=False)["met"])
        obstruction=np.vstack([v,[[30,-5,10],[40,-5,10],[35,5,10]]])
        blocked=VTKSurface(obstruction,np.vstack([f,np.arange(len(v),len(v)+3)]),PROFILE,1.)
        self.assertFalse(check(blocked)["met"])
        v[:n,0]-=35.
        self.assertFalse(detect(f,labels))
