"""Numerical-only regressions for whole-stroke clock proposals."""
import os
import time
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from AT4_Side_Timing import clock_bounds,feasible_clock,global_path_clock,global_axial_clock_candidates
from AT4_Replay import replay_dimensions
from Joint_Dimensions import joint_count
from Aubo_Axial_Analytic import NAMES,track_branch


class GlobalClockTests(unittest.TestCase):
    def test_projection_preserves_all_source_times_and_corridor(self):
        t=np.linspace(0,2,20)
        poses=np.c_[np.linspace(0,.2,20),np.zeros((20,2)),np.tile([0,0,0,1],(20,1))]
        bounds=clock_bounds(poses,t,np.array([.03,0,0]),np.zeros(3),(.13,.14),.35)
        trial=feasible_clock(np.r_[0.,np.cumsum(np.linspace(.01,.2,19))],bounds)
        self.assertEqual(trial.shape,t.shape)
        self.assertEqual(trial[0],0.)
        self.assertEqual(trial[-1],2.)
        lo,hi,floor=bounds
        self.assertTrue(np.all(trial>=lo-1e-9) and np.all(trial<=hi+1e-9))
        self.assertTrue(np.all(np.diff(trial)>=floor-1e-9))

    def test_global_clock_allocates_extra_time_to_joint_turn(self):
        n=31;u=np.linspace(0,1,n)
        poses=np.c_[u*.2,np.zeros((n,2)),np.tile([0,0,0,1],(n,1))]
        q=np.zeros((n,6));q[:,0]=np.sin(u*np.pi*2)
        limits=(np.full(6,2.),np.full(6,3.),np.full(6,np.inf))
        clock=global_path_clock(poses,q,limits,.35,np.full(n-1,.2/(n-1)/.35),
                                deadline=time.monotonic()+10)
        self.assertIsNotNone(clock)
        self.assertTrue(np.all(np.diff(clock)>0))
        self.assertGreater(clock[-1],1.)
        self.assertGreater(np.ptp(np.diff(clock)),.01)

    def test_replay_context_scoped_and_restored(self):
        with patch.dict(os.environ,{},clear=True):
            self.assertEqual(joint_count(),7)
            with replay_dimensions(dict(robot_name="robot3"),dict(joint_names=list(NAMES),
                    tcp_link="sprayer_tcp",frame="base_link")):
                self.assertEqual(joint_count(),6)
            self.assertEqual(joint_count(),7)
            self.assertNotIn("ROS_DOMAIN_ID",os.environ)

    def test_geometry_search_accepts_389_source_rows(self):
        from AT4_Side_Geometry import geometry_guided_candidates
        from test_aubo_axial_analytic import AnalyticTests
        model=AnalyticTests().model()
        n=389;t=np.linspace(0,20,n);q=np.tile([-.9,.4,-1.2,-.8,-1.7,0.],(n,1))
        q[:,3]+=.1*t/t[-1]
        poses=[];hits=[]
        for j in q:
            p,r,*_=model.fk(j)
            poses.append(np.r_[p,Rotation.from_matrix(r).as_quat()])
            hits.append(p+.05*r[:,2])
        limits=(np.full(6,2.),np.full(6,3.),np.full(6,np.inf))
        proposals=geometry_guided_candidates(model,np.asarray(poses),t,q,limits,
            np.zeros(3),np.zeros(3),.35,None,(np.asarray(hits),np.full(n,.05)),
            lambda:None,lambda _:None,time.monotonic()+10,axial_roll_free=True)
        spline,clock=next(proposals)
        proposals.close()
        self.assertEqual(len(clock),389)
        np.testing.assert_allclose(clock,t)
        np.testing.assert_allclose(spline(clock),q,atol=1e-8)

    def test_invalid_context_rejected(self):
        with self.assertRaises(ValueError):
            with replay_dimensions(dict(robot_name="robot3"),dict(joint_names=list(reversed(NAMES)),
                    tcp_link="sprayer_tcp",frame="base_link")):pass

    def test_analytic_clock_preserves_moving_poses(self):
        from test_aubo_axial_analytic import AnalyticTests
        model=AnalyticTests().model()
        n=25;t=np.linspace(0,8,n)**1.5/8**.5
        u=np.linspace(0,1,n)
        q=np.tile([-.9,.4,-1.2,-.8,-1.7,0.],(n,1))
        q[:,2]+=.10*np.sin(2*np.pi*u)
        q[:,3]+=.12*u
        vel=np.array([0.,-.003,0.]);offset=np.zeros(3)
        poses=[]
        for ti,qi in zip(t,q):
            p,r,*_=model.fk(qi)
            poses.append(np.r_[p-ti*vel,Rotation.from_matrix(r).as_quat()])
        poses=np.asarray(poses)
        rotation=Rotation.from_quat(poses[:,3:]).as_matrix()
        same=track_branch(model,poses[:,:3]+t[:,None]*vel,rotation,q,lambda:None)
        np.testing.assert_allclose(same,q,atol=1e-8)
        bad=poses[:,:3].copy();bad[0]+=10.
        self.assertIsNone(track_branch(model,bad,rotation,q,lambda:None))
        limits=(np.full(6,2.),np.full(6,3.),np.full(6,np.inf))
        candidates=list(global_axial_clock_candidates(model,poses,t,q,limits,vel,offset,.35,None,
                    lambda:None,lambda _:None,time.monotonic()+10,rounds=2))
        self.assertTrue(candidates)
        for clock,joints,score in candidates:
            self.assertEqual(clock[0],0.)
            self.assertAlmostEqual(clock[-1],8.)
            self.assertEqual(joints.shape,q.shape)
            self.assertTrue(np.isfinite(score))
            for at,joint,pose,r in zip(clock,joints,poses,rotation):
                p,a,*_=model.fk(joint)
                np.testing.assert_allclose(p,pose[:3]+at*vel,atol=1e-5)
                np.testing.assert_allclose(a[:,2],r[:,2],atol=1e-4)


if __name__=="__main__":
    unittest.main()
