"""Closed-form six-axis candidate enumeration and graph regression tests."""
import os
from pathlib import Path
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from Aubo_Axial_Analytic import dimensions, axial_branches, candidates
from Axial_IK import AxialIK


class AnalyticTests(unittest.TestCase):
    def model(self):
        fixture=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not fixture:self.skipTest("Pinned vendor fixture unavailable")
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
        p=Path(fixture)
        record=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),
                             (p/"model.srdf").read_text()),DEFAULT_TCP))
        return AxialIK(record["urdf"],record["base"],record["tip"],record["joints"])

    def test_multiple_exact_axial_branches(self):
        m=self.model();g=dimensions(m)
        self.assertIsNotNone(g)
        q=np.array([.7,-.4,.8,.5,-1.2,.3]);p,r,*_=m.fk(q)
        branches=axial_branches(m,p,r,g,0.)
        self.assertGreaterEqual(len(branches),2)
        for j in branches:
            pp,rr,*_=m.fk(j)
            np.testing.assert_allclose(pp,p,atol=1e-9)
            np.testing.assert_allclose(rr[:,2],r[:,2],atol=1e-9)

    def test_389_row_graph_preserves_poses_and_joint_continuity(self):
        m=self.model()
        start=np.array([2.9,-.8,.9,.4,-1.3,.2])
        end=start+np.array([.5,.2,-.1,.25,.1,0.])
        qs=start+np.linspace(0,1,389)[:,None]*(end-start)
        poses=[]
        for j in qs:
            p,r,*_=m.fk(j);poses.append(np.r_[p,Rotation.from_matrix(r).as_quat()])
        d={}
        path=next(candidates(m,poses,np.linspace(0,10,389),start,np.ones(6),.26,180.,
                             lambda:None,diagnostics=d))
        q=np.asarray([s[0] for s in path])
        self.assertEqual(q.shape,(389,6))
        self.assertEqual(d["analytic_knots"],389)
        self.assertLessEqual(np.max(np.abs(np.diff(q,axis=0))),.26)
        self.assertTrue(np.all(q>=m.lower) and np.all(q<=m.upper))
        for j,pose in zip(q,poses):
            p,r,*_=m.fk(j)
            np.testing.assert_allclose(p,pose[:3],atol=1e-9)
            np.testing.assert_allclose(r[:,2],Rotation.from_quat(pose[3:]).as_matrix()[:,2],atol=1e-9)

    def test_unsupported_tool_and_reduced_roll_fall_back(self):
        m=self.model()
        self.assertEqual(list(candidates(m,[],[],np.zeros(6),np.ones(6),.26,90.,lambda:None)),[])
        p,r,i,a=m.chain[-1]
        m.chain[-1]=(p+np.array([.01,0,0]),r,i,a)
        self.assertIsNone(dimensions(m))

    def test_impossible_row_does_not_yield_partial_path(self):
        m=self.model();q=np.array([.2,-.4,.3,.5,-.3,.2]);p,r,*_=m.fk(q)
        poses=np.tile(np.r_[p,Rotation.from_matrix(r).as_quat()],(10,1))
        poses[5,0]+=5.
        d={}
        self.assertEqual(list(candidates(m,poses,np.arange(10.),q,np.ones(6),.26,180.,
                                         lambda:None,diagnostics=d)),[])
        self.assertEqual(d["analytic_blocked_row"],6)


if __name__=="__main__":unittest.main()
