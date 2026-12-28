"""Batch arithmetic parity, cancellation, CPU fallback and archived-sized loads."""
import unittest
import numpy as np
from Compute_Backend import ComputeBackend, batch_fk_cpu, batch_fk_proposals
from test_atx_side_dynamics import synthetic_chain
from test_at4_planner import LinearRobot
from AT4_Planner import RelativeModel
from Painting_Timing import SurfaceSpeedModel


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.model=synthetic_chain()
        self.q=np.random.default_rng(389).uniform(-3,3,(1201,6))

    def check(self,model,joints,actual):
        expected=tuple(np.asarray(v) for v in zip(*(model.fk(x) for x in joints)))
        for a,b in zip(actual,expected):
            np.testing.assert_allclose(a,b,atol=2e-14,rtol=2e-14)

    def test_native_across_chunk_boundaries(self):
        self.check(self.model,self.q,batch_fk_cpu(self.model,self.q))

    def test_product_relative_and_impact_adapters(self):
        relative=RelativeModel(self.model,np.array([.2,.1,0]),np.array([.03,0,0]))
        samples=np.column_stack((self.q[:389],np.linspace(0,10,389)))
        self.check(relative,samples,batch_fk_cpu(relative,samples))
        surface=SurfaceSpeedModel(relative,.07)
        self.check(surface,samples,batch_fk_cpu(surface,samples))

    def test_non_native_cpu_and_proposal_fallback(self):
        robot=LinearRobot()
        q=np.zeros((389,7))
        self.check(robot,q,batch_fk_cpu(robot,q))
        cpu=ComputeBackend("cpu",log=lambda _:None)
        self.check(self.model,self.q,batch_fk_proposals(self.model,self.q,cpu))
        self.assertEqual(cpu.gpu_calls,0)
        self.assertGreater(cpu.cpu_calls,0)

    def test_analytic_fast_pass_keeps_collision_gate(self):
        from ATX_Pose_Feasibility import _analytic_fast_pass
        from unittest.mock import Mock
        rows=self.q[:12]
        p,r,*_=batch_fk_cpu(self.model,rows)
        tasks=[(xyz,rot,[q]) for xyz,rot,q in zip(p,r,rows)]
        scene=Mock()
        # Retries shrink the collision batch. Block by physical TCP even
        # when a different IK branch appears at a different batch index.
        def valid(joints):
            actual=batch_fk_cpu(self.model,np.asarray(joints))[0]
            return [np.argmin(np.linalg.norm(p-point,axis=1))%2==0 for point in actual]
        scene.valid_many.side_effect=valid
        accepted=_analytic_fast_pass(self.model,tasks,scene,lambda:None)
        self.assertEqual(len(scene.valid_many.call_args_list[0].args[0]),len(rows))
        self.assertEqual([v is not None for v in accepted],[i%2==0 for i in range(len(rows))])
        for i,v in enumerate(accepted):
            if v is not None:
                np.testing.assert_allclose(v["tcp_robot_m"],p[i],atol=1e-5)

    def test_at5_import_and_dense_corridor_still_reject_corruption(self):
        from AT5_Planner import reconstruct,dense_paint_check
        from Painting_Timing import PlanRejected
        from scipy.spatial.transform import Rotation
        from unittest.mock import patch
        t=np.linspace(0,10,389)
        q=np.tile(self.q[0],(len(t),1))
        q[:,0]+=.01*t
        p,r,*_=batch_fk_cpu(self.model,q)
        pose=np.column_stack((p,Rotation.from_matrix(r).as_quat()))
        group=dict(group_id="test",time_s=t,joints=q,poses=pose,velocity=.02)
        limits=(np.full(6,2.),np.full(6,3.),np.full(6,np.inf))
        with patch("AT5_Planner.joint_count",return_value=6):
            plan=reconstruct(group,self.model,limits,lambda:None)
            dense_paint_check(plan,group,self.model,t,lambda:None)
            bad=pose.copy();bad[200,0]+=.001
            corrupt=dict(group,poses=bad)
            with self.assertRaisesRegex(PlanRejected,"witness 201"):
                reconstruct(corrupt,self.model,limits,lambda:None)
            with self.assertRaisesRegex(PlanRejected,"leaves captured TCP corridor"):
                dense_paint_check(plan,corrupt,self.model,t,lambda:None)

    def test_cancellation_and_empty(self):
        calls=[]
        def stop():
            calls.append(1)
            if len(calls)==2:raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            batch_fk_cpu(self.model,self.q,stop)
        self.assertEqual(batch_fk_cpu(self.model,np.empty((0,6)))[2].shape,(0,3,6))

if __name__=="__main__":
    unittest.main()
