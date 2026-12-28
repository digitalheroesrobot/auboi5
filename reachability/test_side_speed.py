import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from core.side_speed import (stroke_clock,wrist_frames,proposal,improve,refinements,
                             knots)
from core.side_trajectory import trajectory
from Trajectory_Search import ranked
from test_d1_vertical import fixture,Scene
from D1_Vertical import limits


class SideSpeedTests(unittest.TestCase):
    def setUp(self):
        self.model=fixture()
        p,r,*_=self.model.fk(np.array([.2,-.6,.8,.3,1.1,.7]))
        x,y,z=p*1000
        self.vertical=dict(rows=[dict(left=0.,xmax=0.)],base_rotation=np.eye(3),max_speed=350.)
        section=dict(axis=r[:,2],quat=Rotation.from_matrix(r).as_quat(),y=y,
                     low=z-8,high=z+8,seconds=1.)
        self.plan=dict(reference_s=[0.,10.],relative_speed=0.,world_x0=0.,percent=95.,seconds=3.,
            schedule=[dict(section=section,offset_x=x-20,up=True,start_s=1.,end_s=2.,transfer_s=0.),
                      dict(section=section,offset_x=x-10,up=False,start_s=3.,end_s=4.,transfer_s=1.)])
        self.frame=np.eye(4)
        self.path=trajectory(self.vertical,self.plan,5.,self.frame,lambda:None)

    def test_clock_includes_exact_coverage_samples(self):
        for count in (8,49,83):
            u,z=stroke_clock(count,1.683,.4,.25)
            self.assertTrue(np.all(np.diff(u)>0))
            self.assertLessEqual(max(np.diff(u))*1.683,.010000001)
            self.assertTrue(np.all(np.diff(z)>0))
            for v in (1-np.cos(np.pi*np.arange(count+1)/count))/2:
                self.assertLess(np.min(abs(z-v)),1e-10)

    def test_turns_match_signed_velocity_and_spray(self):
        plan,p=proposal(self.vertical,self.plan,self.path,self.frame,5.,np.array([.85,.8,.9]),.3,0.,lambda:None)
        self.assertTrue(p["spray_on"].all())
        vz=np.diff(p["display_mm"][:,2])/np.diff(p["time_s"])
        for t,sign in zip(knots(plan)[1:-1],[1,-1]):
            i=np.searchsorted(p["time_s"],t-1e-8)
            self.assertGreater(vz[i]*sign,1.)
            self.assertAlmostEqual(vz[i],vz[i-1],delta=.15)

    def test_spin_reduction_keeps_nozzle_direction(self):
        t=np.linspace(0,1,100)
        r=Rotation.from_euler("z",t[:,None])
        out=Rotation.from_quat(wrist_frames(r.as_quat(),t,.65))
        np.testing.assert_allclose(out.as_matrix()[:,:,2],r.as_matrix()[:,:,2])
        self.assertLess(out[-1].magnitude(),.5)

    def test_actual_six_axis_refinement(self):
        class Surface:
            def closest_point(self,p):return None,None,100.
            def first_hit(self,p,end):return p+(end-p)*100/150.001,0
        path=self.path
        bounds=limits(Scene.model)
        q,_=next(ranked(self.model,path["world_mm"]/1000,
            Rotation.from_quat(path["world_quat_xyzw"]).as_matrix(),path["time_s"],bounds,lambda:None))
        trials=list(refinements(self.vertical,self.plan,path,dict(joints_rad=q),self.frame,5.,
                    np.eye(4),self.model,bounds,350.,lambda:None,lambda _:None,Surface()))
        self.assertTrue(trials)
        self.assertLess(trials[0][0]["seconds"],3.)
        self.assertTrue(any(p["turn_strength"]>0 for p,_ in trials))
        self.assertTrue(all(t["met"] for _,t in trials))

    def test_failed_replay_retains_original(self):
        initial=dict(joints_rad=np.zeros((2,6)),schedule_history=[dict(schedule=1)])
        result=dict(six=initial,cycle=self.plan,at4="original")
        options=[(dict(seconds=2.,schedule=[],spin_reduction=.3),dict(met=True))]
        improve(result,options,lambda _:dict(passed=False),lambda:None,lambda _:None)
        self.assertEqual(result["at4"],"original")
        self.assertIs(result["cycle"],self.plan)
        improve(result,options,lambda _:dict(passed=True,_at4="verified",joints_rad=initial["joints_rad"]),
                lambda:None,lambda _:None)
        self.assertEqual(result["at4"],"verified")
