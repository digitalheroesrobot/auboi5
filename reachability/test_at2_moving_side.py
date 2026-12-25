"""Moving-side preflight regression tests; no ROS or hardware required."""
import unittest
from unittest.mock import patch
import numpy as np

from AT2_Moving_Side import solve_moving
from Painting_Timing import PlanRejected


class MovingSideTests(unittest.TestCase):
    def inputs(self,n=286):
        poses=np.zeros((n,7));poses[:,0]=np.linspace(0,.3,n);poses[:,6]=1
        clock=np.linspace(0,10,n)
        return poses,clock,np.array([1.,0,0]),.04,np.zeros(6),np.ones(6),np.ones(6)
    def branch(self,n,value):
        return [(np.full(6,value),0.,0.,0.) for _ in range(n)]

    def test_first_complete_live_branch_checked_before_search_resumes(self):
        n=286
        def generator(*args,**kwargs):
            self.assertEqual(kwargs["seed_count"],20)
            self.assertEqual(kwargs["max_paths"],8)
            self.assertTrue(kwargs["pause_budget_on_yield"])
            yield self.branch(n,.1)
            self.fail("Unused branch must not be generated after successful live validation")
        checked=[]
        with patch("AT2_Moving_Side.exact_side_candidates",side_effect=generator):
            q=solve_moving(None,*self.inputs(),180.,lambda:None,
                           lambda i,t,q: checked.append(i) or True,start_x=.9)
        self.assertEqual(checked,list(range(n)))
        self.assertEqual(q.shape,(n,6))

    def test_collision_rejected_branch_can_recover(self):
        n=286
        with patch("AT2_Moving_Side.exact_side_candidates",
                   return_value=iter([self.branch(n,.1),self.branch(n,.2)])):
            q=solve_moving(None,*self.inputs(),180.,lambda:None,
                           lambda i,t,q: q[0]>.15 or i<10,start_x=.9)
        np.testing.assert_allclose(q,.2)

    def test_real_collision_reports_row_time_and_no_export(self):
        n=286
        with patch("AT2_Moving_Side.exact_side_candidates",return_value=iter([self.branch(n,.1)])):
            with self.assertRaises(PlanRejected) as exc:
                solve_moving(None,*self.inputs(),180.,lambda:None,
                             lambda i,t,q:i<10,start_x=.9)
        message=str(exc.exception)
        for s in ("1 complete IK branches","10/286","row 11/286","World X=",
                  "MoveIt collision/state validity rejected","no job exported"):
            self.assertIn(s,message)

    def test_no_branch_reports_numerical_diagnostic_not_collision(self):
        class Unreachable:
            lower=np.full(6,-1.);upper=np.ones(6)
            def solve(self,*args):return None
        with patch("Side_Surface_Recovery.joint_count",return_value=6):
            with self.assertRaises(PlanRejected) as exc:
                solve_moving(Unreachable(),*self.inputs(),180.,lambda:None,
                             lambda *a:self.fail("No complete branch to collision check"),start_x=.9)
        self.assertIn("0 complete IK branches",str(exc.exception))
        self.assertIn("IK did not converge=",str(exc.exception))

    def test_vendor_286_source_rows_preserve_exact_moving_tcp(self):
        import os
        from pathlib import Path
        from scipy.spatial.transform import Rotation
        from auboi5_painting_moveit.model import prepare_model
        from auboi5_painting_moveit.tcp import attach_tcp, DEFAULT_TCP
        from Axial_IK import AxialIK
        fixture=os.environ.get("AUBO_TEST_MODEL_DIR")
        if not fixture:self.skipTest("Pinned vendor fixture unavailable")
        p=Path(fixture)
        record=prepare_model(*attach_tcp(prepare_model((p/"model.urdf").read_text(),
                         (p/"model.srdf").read_text()),DEFAULT_TCP))
        model=AxialIK(record["urdf"],record["base"],record["tip"],record["joints"])
        n=286;clock=np.linspace(0.,10.,n);axis=np.array([1.,0.,0.]);conveyor=.04
        initial=np.array([.2,-.4,.3,.5,-.3,.2])
        qs=initial+np.linspace(0.,1.,n)[:,None]*np.array([.1,.05,-.03,.02,.04,-.06])
        poses=[]
        for t,q in zip(clock,qs):
            p,r,*_=model.fk(q)
            poses.append(np.r_[p-t*conveyor*axis,Rotation.from_matrix(r).as_quat()])
        poses=np.asarray(poses)
        def valid(i,t,q):
            p,r,*_=model.fk(q)
            self.assertLessEqual(np.linalg.norm(p-poses[i,:3]-axis*conveyor*t),1e-5)
            self.assertLessEqual(np.linalg.norm(r[:,2]-Rotation.from_quat(poses[i,3:]).as_matrix()[:,2]),1e-4)
            return True
        with patch("Side_Surface_Recovery.joint_count",return_value=6):
            result=solve_moving(model,poses,clock,axis,conveyor,initial,
                               np.ones(6),np.ones(6),180.,lambda:None,valid,budget=30.)
        self.assertEqual(result.shape,(n,6))

    def test_corridor_rejection_is_not_swallowed(self):
        with patch("AT2_Moving_Side.exact_side_candidates",return_value=iter([self.branch(286,.1)])):
            def rejected(i,t,q):raise PlanRejected("Compensated TCP outside strict side baseline")
            with self.assertRaisesRegex(PlanRejected,"outside strict side baseline"):
                solve_moving(None,*self.inputs(),180.,lambda:None,rejected,start_x=.9)


if __name__=="__main__":
    unittest.main()
