import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.f6_retime import optimize,proposals,interval_floor,retime,update_cycle
from core.side_motion import conveyor
from test_d1_vertical import fixture,Scene
from D1_Vertical import limits
from Trajectory_Search import ranked,spline_bounds


class F6RetimeTests(unittest.TestCase):
    def setUp(self):
        self.model=fixture()
        self.bounds=limits(Scene.model)
        self.frame=np.eye(4)
        self.motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=10.)
        self.args=(self.frame,self.frame,self.model,self.bounds,self.motion,300.,lambda:None)

    def sample(self,kind):
        p,r,*_=self.model.fk(np.array([.2,-.6,.8,.3,1.1,.7]))
        t=np.linspace(1.,5.,501)
        u=np.linspace(0,2*np.pi,len(t))
        local=np.tile(p*1000,(len(t),1))
        local[:,0]+=10*np.sin(u)
        local[:,2]+=10*np.cos(u)
        path=dict(display_mm=local,world_mm=local+np.outer(10*t,[1.,0.,0.]),
                  time_s=t,origin_x_mm=t*10,spray_on=np.ones(len(t),bool),met=True,
                  world_quat_xyzw=Rotation.from_matrix(np.tile(r,(len(t),1,1))).as_quat())
        if kind=="flange":path["flange_standoff_mm"]=110.
        if kind in ("opening","bore"):path["hole_guide"]=True
        if kind=="bore":path["orbit_owner"]=np.arange(len(t))
        if kind=="side":path["transfer"]=np.zeros(len(t),bool)
        q=self.solve(path)
        return path,dict(joints_rad=q,passed=True)

    def solve(self,path):
        q,_=next(ranked(self.model,path["world_mm"]/1000,
            Rotation.from_quat(path["world_quat_xyzw"]).as_matrix(),path["time_s"],self.bounds,lambda:None))
        _,check=spline_bounds(path["time_s"],q,self.model,self.bounds,np.deg2rad(1))
        self.assertTrue(check["position_ok"] and check["dynamics_ok"])
        return q

    def test_all_routes_recompute_moving_ik(self):
        for kind in ("opening","bore","flange","side"):
            with self.subTest(kind=kind):
                path,report=self.sample(kind)
                candidates=list(proposals(path,report,*self.args))
                self.assertTrue(candidates)
                trial=candidates[0]
                self.assertLess(np.ptp(trial["time_s"]),4.)
                self.assertEqual(conveyor(trial,self.frame,self.motion),10.)
                self.assertFalse(np.array_equal(self.solve(trial),report["joints_rad"]))
                for k in set(path)-{"world_mm","time_s","origin_x_mm"}:
                    np.testing.assert_array_equal(trial[k],path[k])

    def test_failed_validation_never_replaces_replay(self):
        path,report=self.sample("opening")
        result=dict(trajectory=path,six=report,at4="original",attempts=[])
        optimize(result,*self.args,lambda _:None,lambda _:dict(passed=False))
        self.assertIs(result["trajectory"],path)
        self.assertEqual(result["at4"],"original")

    def test_side_winner_updates_schedule_and_keeps_seed(self):
        path,report=self.sample("side")
        schedule=[dict(start_s=1.,end_s=2.,section=dict(seconds=1.)),dict(start_s=3.,end_s=5.)]
        result=dict(trajectory=path,six=report,at4="original",cycle=dict(schedule=schedule))
        def check(trial):
            return dict(passed=True,stages={"6-9":True},joints_rad=self.solve(trial),_at4="new")
        optimize(result,*self.args,lambda _:None,check)
        self.assertEqual(result["at4"],"new")
        self.assertEqual(result["cycle"]["seed_schedule"],schedule)
        self.assertAlmostEqual(result["cycle"]["seconds"],np.ptp(result["trajectory"]["time_s"]))
        self.assertEqual(result["cycle"]["schedule"][-1]["end_s"],result["trajectory"]["time_s"][-1])

    def test_speed_limit_in_two_frames(self):
        p=dict(display_mm=np.array([[0.,0,0],[100.,0,0],[0,0,0]]))
        np.testing.assert_allclose(interval_floor(p,20.,100.),[1.25,1.])
