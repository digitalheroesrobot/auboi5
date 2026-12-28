"""Offline AUBO fixture, including actual file re-import and negative checks."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from test_d1_vertical import fixture,Scene
from Axial_IK import AxialIK
from core.side_replay import job
from core.aubo_replay import load_track
from core.aubo_workplace import signature,STATIONS
from auboi5_painting_moveit.tcp import model_identity
from ATX_Pose_Feasibility import _analytic_fast_pass
from Aubo_Full_Pose import proposals


class ReplayTest(unittest.TestCase):
    def setUp(self):
        with patch("test_d1_vertical.AxialIK",wraps=AxialIK) as constructor:
            self.model=fixture()
            xml,base,tip,_=constructor.call_args.args
        self.spec=dict(Scene.model,urdf=xml,base=base,tip=tip,srdf="")
        self.bases={s:np.eye(4) for s in STATIONS}
        self.base=self.bases["robot1"]
        self.t=np.arange(5)*.01
        self.q=np.tile([.3,.4,.7,-.5,.6,1.2],(5,1))
        self.q[:,0]+=self.t*.03
        self.p,self.r=map(np.array,zip(*(self.model.fk(q)[:2] for q in self.q)))
        self.path=dict(met=True,spray_on=np.ones(5,bool),time_s=self.t,origin_x_mm=100+30*self.t,
            world_mm=1000*self.p,world_quat_xyzw=Rotation.from_matrix(self.r).as_quat())
        self.path.update(display_mm=self.path["world_mm"]-self.path["origin_x_mm"][:,None]*[1,0,0],spray_mm=np.full(5,110.))
        self.report=dict(passed=True,scene="CLEAR_AT_SAMPLES",conveyor_mm_s=30.,joints_rad=self.q,
            stages={f"6-{i}":True for i in range(1,9)},at2_passed=True,at3_samples=9,
            robot_model_sha256=model_identity(self.spec),
            workplace_sha256=signature("robot1",self.base,self.bases))

    def export(self):
        return job(self.path,self.report,self.spec,"robot1",self.base,self.bases,np.eye(4),
                   dict(workspace_x_min_m=.1,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.),350.)

    def test_roundtrip(self):
        import json
        from AT4_Planner import prepare,schedule_paint_only,export_csv,PlanRejected
        from core.trajectory_4 import at4_source_records,save_at4_exports,AT4_WAYPOINT_COLUMNS
        group,transform,settings=self.export()
        limits=[np.ones(6),2*np.ones(6),np.full(6,np.inf)]
        handoff=group["validated_job"]
        handoff["source_records"]=at4_source_records(handoff["source_records"])
        with patch("AT4_Planner.aubo_context",return_value={"station":"robot1"}):
            plan=handoff["plan"]
            stages=plan.pop("f_preflight")
            with self.assertRaisesRegex(PlanRejected,"complete AT2 spline and AT3"):
                prepare([group],self.model,limits,settings,lambda:None)
            plan["f_preflight"]=stages
            prepared=prepare([group],self.model,limits,settings,lambda:None)
        def schedule(valid):
            return schedule_paint_only(prepared,self.model,limits,settings,lambda x,q:valid)
        with self.assertRaises(PlanRejected):schedule(False)
        phases,selected=schedule(True)
        with tempfile.TemporaryDirectory() as directory, \
             patch("AT4_Planner.joint_count",return_value=6), \
             patch("core.aubo_workplace.saved_bases",return_value=self.bases), \
             patch("core.aubo_motion.export_identity",return_value=(list(self.spec["joints"]),model_identity(self.spec))):
            raw=Path(directory)/"result.csv"
            export_csv(raw,phases,self.model,selected)
            plan=group["validated_job"]["plan"]
            phase=dict(phase="PAINT",group=1,stroke=1,start_s=0.,end_s=self.t[-1],
                       start_x_m=.1,end_x_m=.1012,target_mm_s=phases[0][2]["speed"]*1000,
                       validation_scope="PAINT_ONLY_SIMULATION",execution_preflight_required=True,
                       **{k:plan[k] for k in ("robot_model_sha256","joint_names","model_signature","workplace_sha256")})
            output=dict(phases=[phase],csv=raw.read_bytes(),robot_name="robot1")
            from core.trajectory_4 import build_at4_export_payload
            from core.side_replay import prepare as finish
            from threading import Event
            output["_export_payload"]=build_at4_export_payload(output)
            class Surface:
                f6_mesh_warning="Unpaired CAD edges" if self.path.get("hole_guide") else None
                def first_hit(self,p,end):return p+(end-p)*110/150.001,0
                def closest_point(self,p):return None,None,110.
                def collides(self,p,axis):return False
            with patch("core.side_replay.run_at4",return_value=output) as worker:
                done=finish(self.path,self.report,self.spec,"robot1",self.base,self.bases,np.eye(4),
                            dict(workspace_x_min_m=.1,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.),
                            350.,[],[],Surface(),Event(),lambda:None,lambda _:None)
                worker.assert_called_once()
                self.assertIs(done,output)
                self.assertIn("Duration 0.040 s",done["paint_summary"])
            file=Path(directory)/"side.csv"
            _,companion,_=save_at4_exports(file,output)
            self.assertEqual(file.read_text().splitlines()[0],",".join(AT4_WAYPOINT_COLUMNS))
            self.assertEqual(companion,Path(str(file)+".joints.json"))
            self.assertFalse(json.loads(companion.read_text())[0]["executable"])
            self.assertEqual(json.loads(companion.read_text())[0].get("f6_mesh_warning"),Surface.f6_mesh_warning)
            def load(speed=30.):
                return load_track(file,"robot1",self.spec,speed,self.base,self.bases,product=np.eye(4))
            track=load()
            self.assertTrue(track.sample(.10045)[2])
            np.testing.assert_allclose(track.sample(.10045)[0],self.q[1:3].mean(axis=0))
            with self.assertRaises(ValueError):load(31.)
            with self.assertRaises(ValueError):save_at4_exports(file,output)
            companion.unlink()
            with self.assertRaises(ValueError):load()
        self.path["spray_on"][2]=False
        with self.assertRaises(ValueError):self.export()

    def test_at4_requires_both_f_preflights(self):
        for key,value in (("at2_passed",False),("at3_samples",8)):
            with self.subTest(key=key), patch.dict(self.report,{key:value}):
                with self.assertRaisesRegex(ValueError,"requires AT2 and AT3"):
                    self.export()

    def test_atx_retries_after_collision(self):
        class Collision:
            calls=0
            def valid(self,q):
                self.calls+=1
                return self.calls>1
        scene=Collision()
        result=_analytic_fast_pass(self.model,[(self.p[0],self.r[0],[self.q[0]])],scene,lambda:None)
        self.assertIsNotNone(result[0])
        self.assertEqual(scene.calls,2)

    def test_all_terminal_branches_match_fk(self):
        routes=list(proposals(self.model,self.p,self.r,self.t,np.ones((2,6)),lambda:None))
        self.assertGreater(len(routes),1)
        for route in routes:
            for q,p,r in zip(route,self.p,self.r):
                xyz,rot,*_=self.model.fk(q)
                np.testing.assert_allclose(xyz,p,atol=1e-6)
                np.testing.assert_allclose(rot,r,atol=1e-6)

    def test_at2_moving_retries_seed(self):
        from AT2_Moving_Side import solve_moving
        poses=np.c_[self.p,Rotation.from_matrix(self.r).as_quat()]
        poses[:,0]-=.03*self.t
        def valid(i,t,q):
            return not np.allclose(q,self.q[i])
        result=solve_moving(self.model,poses,self.t,[1.,0.,0.],.03,self.q[0],
                            np.ones(6),2*np.ones(6),0.,lambda:None,valid,preferred=self.q)
        self.assertTrue(all(valid(i,t,q) for i,(t,q) in enumerate(zip(self.t,result))))
        for i,q in enumerate(result):
            np.testing.assert_allclose(self.model.fk(q)[0],self.p[i],atol=1e-6)

    def test_static_retries_live_collision(self):
        from Fixed_X_Analysis import exact_branches
        from types import SimpleNamespace
        targets=[SimpleNamespace(t=t,x=x,y=y,z=z,qx=a,qy=b,qz=c,qw=d)
                 for t,(x,y,z),(a,b,c,d) in zip(self.t,self.p,self.path["world_quat_xyzw"])]
        attempted=[]
        def sample(start,targets,path,source_knots):
            attempted.append(path)
            if len(attempted)>1:return (None,None,None,"AXIAL_GRAPH_SAMPLED_COMPLETE")
        node=SimpleNamespace(axial_model=self.model,check_stop=lambda:None,
            _fixed_x_live_limits=(self.model,np.ones(6),np.ones(6),None),sampled_axial_stroke=sample)
        self.assertIsNotNone(next(exact_branches(node,None,targets)))
        self.assertEqual(len(attempted),2)

    def test_rotated_base_and_link_clearance(self):
        from core.side_rays import LockedRays
        class Surface:
            def first_hit(self,p,end):
                if end[0]<p[0]+149:return None
                return p+[100.,0.,0.],0
            def closest_point(self,p):
                return None,None,10 if 4<=p[1]<=6 else 90
        rays=LockedRays(Surface(),np.eye(3),np.zeros(3),lambda:None,
                        Rotation.from_euler("y",90,degrees=True).as_matrix())
        def point(y):return ((0.,y,0.),(0.,0.,0.,1.))
        self.assertTrue(rays.link(point(0),point(3)))
        self.assertFalse(rays.link(point(0),point(10)))
