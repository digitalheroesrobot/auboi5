"""Joint/clock co-optimization and synthetic-connector regression."""
import time
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
from AT4_Joint_Clock import dynamic_jacobian, discrete_dynamics, joint_clock_candidates


class JointClockTests(unittest.TestCase):
    def test_sparse_coloring_matches_independent_difference(self):
        t=np.array([0.,.06,.13,.23,.44,.8,1.])
        rng=np.random.default_rng(13)
        q=rng.normal(size=(len(t),6))*.02
        limits=(np.ones(6),np.full(6,2.),np.full(6,np.inf))
        r,j=dynamic_jacobian(t,q,limits)
        for i in (1,2,4):
            for k in (0,3,6):
                tt=t.copy();qq=q.copy()
                if k==6:tt[i]+=1e-6
                else:qq[i,k]+=1e-6
                expected=(discrete_dynamics(tt,qq,limits)-r)/1e-6
                np.testing.assert_allclose(j[:,i*7+k].toarray().ravel(),expected,atol=1e-7)

    def test_joint_clock_preserves_source_count_and_pose_allowances(self):
        from test_aubo_axial_analytic import AnalyticTests
        model=AnalyticTests().model()
        n=21;u=np.linspace(0,1,n)
        t=4*u; t[10]=t[9]+.10
        q=np.tile([-.9,.4,-1.2,-.8,-1.7,0.],(n,1))
        q[:,2]+=.13*np.sin(2*np.pi*u);q[:,3]+=.2*u
        velocity=np.array([0,-.002,0.]);offset=np.zeros(3)
        poses=[];hits=[]
        for at,j in zip(t,q):
            p,r,*_=model.fk(j);rel=p-at*velocity
            poses.append(np.r_[rel,Rotation.from_matrix(r).as_quat()])
            hits.append(rel+.05*r[:,2])
        poses=np.asarray(poses);hits=np.asarray(hits)
        limits=(np.full(6,2.),np.full(6,3.),np.full(6,np.inf))
        proposals=list(joint_clock_candidates(model,poses,t,q,limits,velocity,offset,.35,None,
            (hits,np.full(n,.05)),lambda:None,lambda _:None,time.monotonic()+12,rounds=3))
        self.assertTrue(proposals)
        for clock,joints,score in proposals:
            self.assertEqual(len(clock),n)
            self.assertEqual(clock[0],0.);self.assertEqual(clock[-1],4.)
            np.testing.assert_allclose(joints[[0,-1]],q[[0,-1]])
            self.assertTrue(np.all(np.diff(clock)>0) and np.isfinite(score))
            for i,(at,j) in enumerate(zip(clock,joints)):
                p,r,*_=model.fk(j);p=p-at*velocity
                self.assertLessEqual(np.linalg.norm(p-poses[i,:3]),.0005)
                self.assertLessEqual(np.linalg.norm(p+.05*r[:,2]-hits[i]),.0001)
                expected=Rotation.from_quat(poses[i,3:]).as_matrix()[:,2]
                self.assertLessEqual(np.arccos(np.clip(r[:,2]@expected,-1,1)),np.deg2rad(.5))

    def test_connector_rephasing_never_changes_picked_or_anchor_rows(self):
        from core.atx_side_fixed_baseline import rephase_gap_connectors
        x=np.array([0.,.05,1.,3.,6.,10.]);xyz=np.c_[x,np.zeros((6,2))]
        quats=Rotation.from_euler("y",np.linspace(0,60,6)[:,None],degrees=True).as_quat()
        src=[dict(quat_xyzw=q.tolist(),nozzle_mm=p.tolist(),
            surface_mm=(p+50*Rotation.from_quat(q).as_matrix()[:,2]).tolist(),
            atx_pose_ids=[i] if i in (0,5) else [],
            connector_only=(0<i<5),side_gap_connector=(0<i<5))
            for i,(p,q) in enumerate(zip(xyz,quats))]
        new=rephase_gap_connectors(src,xyz)
        self.assertIsNotNone(new)
        self.assertEqual(len(new),len(src))
        self.assertEqual(new[0],src[0]);self.assertEqual(new[-1],src[-1])
        for i in range(6):self.assertEqual(new[i]["nozzle_mm"],src[i]["nozzle_mm"])
        old_angle=(Rotation.from_quat(src[0]["quat_xyzw"]).inv()*Rotation.from_quat(src[1]["quat_xyzw"])).magnitude()
        new_angle=(Rotation.from_quat(new[0]["quat_xyzw"]).inv()*Rotation.from_quat(new[1]["quat_xyzw"])).magnitude()
        self.assertLess(new_angle,old_angle/10)
        self.assertEqual(src[1]["quat_xyzw"],quats[1].tolist())
        # Protected anchor in a gap-looking row must remain unchanged.
        src[2]["atx_pose_ids"]=[100]
        candidate=rephase_gap_connectors(src,xyz)
        if candidate is not None:self.assertEqual(candidate[2],src[2])

    def test_generated_gap_regularization_rechecked_with_fallback(self):
        from core.atx_side_fixed_baseline import fit_fixed_baseline
        x=np.array([0.,.05,1.,3.,6.,10.]);xyz=np.c_[x,np.zeros((6,2))]
        quats=Rotation.from_euler("y",np.linspace(0,60,6)[:,None],degrees=True).as_quat()
        def point(p,q,gap):
            axis=Rotation.from_quat(q).as_matrix()[:,2]
            return dict(nozzle_mm=list(p),quat_xyzw=list(q),surface_mm=(p+50*axis).tolist(),
                surface_normal=(-axis).tolist(),face=-1 if gap else 0,surface_id=-1 if gap else 0,
                connector_only=gap,side_gap_connector=gap,atx_pose_ids=[])
        src=[point(p,q,0<i<5) for i,(p,q) in enumerate(zip(xyz,quats))]
        src[0]["atx_pose_ids"]=[1];src[-1]["atx_pose_ids"]=[2]
        class Search:
            ok=[True];labels=[0]
            def __init__(self,reject):self.reject=reject;self.modified_checked=0
            def witness(self,p,q):return point(np.asarray(p),np.asarray(q),False)
            def gap_witness(self,p,q):
                i=int(np.argmin(abs(x-np.asarray(p)[0])))
                if abs(np.dot(q,quats[i]))<1-1e-9:
                    self.modified_checked+=1
                    if self.reject:return None
                return point(np.asarray(p),np.asarray(q),True)
            def segment(self,a,b):return []
        part=dict(endpoint_first=True,start_x_m=.935,end_x_m=1.235,pose_ids=[1,2],
                  source_anchor_brackets={1:[(.935,1.235)],2:[(.935,1.235)]})
        for reject in (False,True):
            search=Search(reject)
            result=fit_fixed_baseline(part,src,search,{},np.eye(4),.03,350.,500.,
                                      lambda:None,compression_values=(0.,))
            self.assertIsNotNone(result)
            self.assertGreater(search.modified_checked,0)
            self.assertEqual(len(result["connected_points"]),len(src))
            self.assertEqual(result["pose_ids"],[1,2])
            original=np.asarray([v["quat_xyzw"] for v in src])
            actual=np.asarray([v["quat_xyzw"] for v in result["connected_points"]])
            if reject:np.testing.assert_allclose(actual,original)
            else:
                self.assertGreater(np.max(abs(actual-original)),.01)
                np.testing.assert_allclose(actual[[0,-1]],original[[0,-1]])


if __name__=="__main__":
    unittest.main()
