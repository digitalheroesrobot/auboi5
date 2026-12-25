"""Regression tests for branch recovery without relaxing any pose or jump limit."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from Side_Surface_Recovery import exact_side_candidates, compatible_side_join


def targets(n):
    return [SimpleNamespace(x=i*.001,y=0.,z=0.,qx=0.,qy=0.,qz=0.,qw=1.) for i in range(n)]

def sample(x,free=0.):
    return (np.array([x,free,0.,0.,0.,0.]),0.,0.,0.)

class LocalBranchModel:
    lower=np.full(6,-6.283185307179586);upper=-lower
    chain=True
    def fk(self,q):
        jp=np.zeros((3,6));jp[0,0]=1
        return np.array([q[0],0.,0.]),np.eye(3),jp,np.zeros((3,6))
    def solve(self,p,r,guess,*,bounds=None):
        # The unconstrained solver jumps branches at the middle.
        q=sample(p[0],0.8 if .274<=p[0]<=.276 and bounds is None else 0.)
        if bounds is not None and (np.any(q[0]<bounds[0]) or np.any(q[0]>bounds[1])):
            return None
        return q


class ContinuityRecoveryTests(unittest.TestCase):
    def test_local_box_recovers_389_rows_without_larger_jump(self):
        n=389;model=LocalBranchModel();diagnostics={}
        with patch("Side_Surface_Recovery.joint_count",return_value=6):
            paths=exact_side_candidates(model,targets(n),None,np.zeros(6),
                 np.ones(6),np.ones(6),.1,180.,.26,budget=10.,
                 source_times=np.linspace(0.,10.,n),continuity_recovery=True,
                 diagnostics=diagnostics)
            path=next(paths)
        q=np.array([s[0] for s in path])
        self.assertEqual(q.shape,(389,6))
        np.testing.assert_allclose(q[:,0],np.arange(n)*.001)
        self.assertLessEqual(np.max(np.abs(np.diff(q,axis=0))),.26)
        self.assertGreater(diagnostics["local_recoveries"],0)

    def test_vendor_local_box_preserves_exact_pose_and_global_limits(self):
        import os
        from pathlib import Path
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
        from Axial_IK import AxialIK
        fixture=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not fixture:self.skipTest("Pinned vendor fixture unavailable")
        p=Path(fixture)
        record=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),
                         (p/"model.srdf").read_text()),DEFAULT_TCP))
        model=AxialIK(record["urdf"],record["base"],record["tip"],record["joints"])
        initial=np.array([.2,-.4,.3,.5,-.3,.2])
        target=initial+np.array([.02,.01,-.015,.005,.01,-.02])
        pos,rot,*_=model.fk(target)
        bounds=(initial-.26,initial+.26)
        sol=model.solve(pos,rot,initial,bounds=bounds)
        self.assertIsNotNone(sol)
        q=sol[0]
        self.assertTrue(np.all(q>=bounds[0]) and np.all(q<=bounds[1]))
        self.assertTrue(np.all(q>=model.lower) and np.all(q<=model.upper))
        p,r,*_=model.fk(q)
        self.assertLessEqual(np.linalg.norm(p-pos),1e-5)
        self.assertLessEqual(np.linalg.norm(r[:,2]-rot[:,2]),1e-4)

    def test_overlap_join_keeps_every_row_and_rejects_bad_seam(self):
        n=389;dt=np.ones(n-1)*.03;v=np.ones(6)
        a=[sample(i*.001,.02) for i in range(298)]
        b=[sample(i*.001,.03) for i in range(150,n)]
        joined=compatible_side_join(a,b,n,dt,v,.26)
        self.assertEqual(len(joined),n)
        np.testing.assert_allclose([s[0][0] for s in joined],np.arange(n)*.001)
        self.assertLessEqual(np.max(np.abs(np.diff([s[0] for s in joined],axis=0))),.26)
        bad=[sample(i*.001,1.) for i in range(150,n)]
        self.assertIsNone(compatible_side_join(a,bad,n,dt,v,.26))
        self.assertIsNone(compatible_side_join(a[:100],b,n,dt,v,.26))

    def test_bidirectional_recovery_produces_full_branch(self):
        class OppositeBranches:
            lower=np.full(6,-1.);upper=np.ones(6)
            def solve(self,p,r,guess):
                # Initial branch is selected by the endpoint and preserved
                # by continuation. Each branch dead-ends in the opposite half.
                x=p[0]
                side=guess[1] if guess[1]!=0 else (.05 if x<.2 else -.05)
                if side>0 and x>.297 or side<0 and x<.15:return None
                return sample(x,side)
            def fk(self,q):
                return np.array([q[0],0.,0.]),np.eye(3)
        d={}
        with patch("Side_Surface_Recovery.joint_count",return_value=6):
            path=next(exact_side_candidates(OppositeBranches(),targets(389),None,np.zeros(6),
                     np.ones(6),np.ones(6),.1,180.,.26,budget=10.,
                     source_times=np.linspace(0.,10.,389),continuity_recovery=True,diagnostics=d))
        self.assertEqual(len(path),389)
        self.assertEqual(d["joined_branches"],1)
        self.assertEqual(d["best_forward"],298)
        self.assertTrue(np.max(np.abs(np.diff([s[0] for s in path],axis=0)))<=.26)


if __name__=="__main__":unittest.main()
