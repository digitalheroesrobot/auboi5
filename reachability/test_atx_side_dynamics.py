"""Upstream numerical side-route screening and coverage-preserving selection."""
import copy
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from Aubo_Axial_Analytic import NAMES
from Axial_IK import AxialIK
from ATX_Side_Dynamics import screen,PASS,quality
from core.atx_side_dynamics import rank,shape_risk


def synthetic_chain():
    # Analytic test chain, not a manufacturer fixture or hardware envelope.
    model=AxialIK.__new__(AxialIK)
    model.names=list(NAMES)
    rpy=([0,0,np.pi],[-np.pi/2,-np.pi/2,0],[-np.pi,0,0],
         [np.pi,0,np.pi/2],[-np.pi/2,0,0],[np.pi/2,0,0],[0,0,0])
    xyz=([0,0,.1],[0,.12,0],[.4,0,0],[.38,0,0],[0,.1,0],[0,-.1,0],[0,0,.06])
    model.chain=[(np.array(p),Rotation.from_euler("xyz",r).as_matrix(),
                  i if i<6 else None,np.array([0,0,1]) if i<6 else None)
                 for i,(p,r) in enumerate(zip(xyz,rpy))]
    model.lower=np.full(6,-2*np.pi);model.upper=-model.lower
    model.center=(model.lower+model.upper)/2;model.span=model.upper-model.lower
    return model


class NumericalTests(unittest.TestCase):
    def setUp(self):
        self.m=synthetic_chain()
        self.q=np.array([.7,-.4,.8,.5,-1.2,.3])
        position,rotation,*_=self.m.fk(self.q)
        self.axis=np.array([0.,-1.,0.]);self.corridor=(position@self.axis+.0125,.1)
        self.rows=[]
        for f in np.linspace(0,1,30):
            p=position+np.array([0.,0.,.06])*f
            self.rows.append(dict(nozzle_point_product=p.tolist(),
                surface_point_product=(p+.05*rotation[:,2]).tolist(),
                quaternion_product_xyzw=Rotation.from_matrix(rotation).as_quat().tolist(),
                surface_point_source="PICKED_SURFACE"))
        self.limits=(np.full(6,2.5),np.full(6,3.),np.full(6,np.inf))

    def assess(self,limits=None,stop=lambda:None,**kwargs):
        return screen(self.m,self.rows,np.eye(4),self.axis,.005,5.,.012,.35,
                      self.corridor,50.,45.,self.limits if limits is None else limits,
                      self.q,stop,budget=5.,**kwargs)

    def test_exact_dense_pass_not_execution_and_source_immutable(self):
        old=copy.deepcopy(self.rows);report=self.assess()
        self.assertEqual(report["status"],PASS)
        self.assertEqual(report["source_rows"],30)
        self.assertEqual(report["window_s"],5.)
        self.assertGreater(report["samples"],len(old))
        self.assertLess(report["ratio"],1.)
        self.assertEqual(self.rows,old)
        self.assertNotIn("trajectory",report)

    def test_dense_wall_gate_rejects_otherwise_valid_route(self):
        checked=[]
        def wall(q):
            checked.append(q.copy())
            return "link4 intersects +Y wall"
        report=self.assess(wall_check=wall)
        self.assertTrue(checked)
        self.assertNotEqual(report["status"],PASS)
        self.assertEqual(len(self.rows),30)

    def test_rejects_dynamics_without_relaxing_limits(self):
        limits=(np.full(6,.0001),np.full(6,.0001),np.full(6,np.inf))
        old=copy.deepcopy(self.rows)
        report=self.assess(limits)
        self.assertNotEqual(report["status"],PASS)
        self.assertGreater(report["ratio"],1.)
        self.assertEqual(self.rows,old)

    def test_independent_geometry_gate_not_bypassed_by_dynamic_pass(self):
        # An independently failed dense surface validator must keep the
        # route non-executable even when every dynamic hull is valid.
        from Painting_Timing import PlanRejected
        with patch("ATX_Side_Dynamics.validate_paint_geometry",
                   side_effect=PlanRejected("intermediate surface witness rejected")):
            report=self.assess()
        self.assertEqual(report["status"],"DYNAMICS_PASS_GEOMETRY_REJECTED")
        self.assertIn("surface witness",report["reason"])

    def test_cancelled_search_not_a_success_or_normal_rejection(self):
        def stop():raise RuntimeError("cancelled")
        with self.assertRaisesRegex(RuntimeError,"cancelled"):self.assess(stop=stop)

    def test_shape_rank_penalizes_sharp_axis_changes(self):
        path=[dict(nozzle_mm=[float(i),0.,0.],quat_xyzw=[0.,0.,0.,1.]) for i in range(10)]
        abrupt=copy.deepcopy(path)
        abrupt[4]["quat_xyzw"]=Rotation.from_euler("y",1.).as_quat().tolist()
        self.assertLess(shape_risk(path,1.),shape_risk(abrupt,1.))

    def test_geometry_first_can_propose_guides_before_dynamic_pass(self):
        import time
        from AT4_Side_Geometry import geometry_guided_candidates
        from test_at4_planner import LinearRobot
        class Model(LinearRobot):
            center=np.zeros(7);span=np.full(7,6.)
            def solve(self,p,r,seed):
                q=np.asarray(seed).copy();q[:3]=p
                return q,0.,0.,0.
        m=Model();t=np.array([0.,.05,.2,.5,1.])
        velocity=np.array([.03,0,0]);offset=np.zeros(3)
        poses=np.c_[np.zeros(5),np.linspace(0,.08,5),np.full(5,.2),
                    np.tile([0,0,0,1],(5,1))]
        q=np.c_[poses[:,:3]+t[:,None]*velocity,np.zeros((5,4))]
        limits=(np.full(7,.01),np.full(7,.01),np.full(7,np.inf))
        hits=poses[:,:3]+[0,0,.05]
        for upstream in (False,True):
            with patch("AT4_Side_Geometry._insertion_candidates",return_value=([],0.)) as insert:
                result=list(geometry_guided_candidates(m,poses,t,q,limits,velocity,offset,
                    .35,(.015,.1),(hits,np.full(5,.05)),lambda:None,lambda _:None,
                    time.monotonic()+5,rounds=1,geometry_first=upstream))
            self.assertEqual(bool(result),upstream)
            self.assertEqual(insert.called,upstream)
            if result:np.testing.assert_allclose(result[0][1],t)

    def test_product_to_robot_transform_and_corridor(self):
        from core.atx_side_dynamics import SideDynamics
        scorer=SideDynamics.__new__(SideDynamics)
        world_robot=np.eye(4);world_robot[:3,:3]=Rotation.from_euler("z",90,degrees=True).as_matrix()
        world_robot[:3,3]=[1.,2.,0.]
        scorer.robot_inverse=np.linalg.inv(world_robot)
        scorer.product=np.eye(4);scorer.product[:3,3]=[.5,2.5,.4]
        scorer.axis=scorer.robot_inverse[:3,:3]@[1.,0,0]
        scorer.conveyor=.03
        p=dict(nozzle_mm=[0.,0.,0.],surface_mm=[0.,0.,50.],quat_xyzw=[0.,0.,0.,1.])
        part=dict(start_x_m=.935,end_x_m=1.235,speed_mm_s=20.,
            fixed_baseline=dict(world_x_m=1.085,max_deviation_mm=145.2),
            connected_points=[p],fixed_baseline_source_points=[p])
        _,rows,transform,corridor,window=scorer._inputs(part)
        self.assertAlmostEqual(window,10.)
        np.testing.assert_allclose(transform[:3,3],[.5,.065,.4],atol=1e-9)
        np.testing.assert_allclose(scorer.axis,[0,-1,0],atol=1e-9)
        self.assertAlmostEqual(corridor[0],.085)
        self.assertAlmostEqual(corridor[1],.147)
        np.testing.assert_allclose(rows[0]["surface_point_product"],[0,0,.05])

    def test_rank_prefers_certified_result_and_balanced_proposal(self):
        good=dict(status=PASS,ratio=.9,geometry_error=.5)
        failed=dict(status="NOT_CERTIFIED",ratio=2.0,geometry_error=30.)
        better=dict(status="NOT_CERTIFIED",ratio=2.3,geometry_error=1.)
        for f in (quality,lambda p:rank({"side_dynamics":p})):
            self.assertLess(f(good),f(failed))
            self.assertLess(f(better),f(failed))


class SelectionTests(unittest.TestCase):
    def fixture(self):
        from test_atx_side_continuous import ContinuousTests
        f=ContinuousTests();f.setUp()
        cat=copy.deepcopy(f.cat);cat.update(robot_name="robot3",robot_family="aubo_i5_proxy")
        return f,cat

    def test_unresolved_route_retained_as_preview_not_job(self):
        from test_atx_side_continuous import PlaneSearch
        from core.atx_route_draft import select_sampled_groups,sparse_group_records
        f,cat=self.fixture();old=copy.deepcopy(cat["poses"])
        def assess(part,refine=False):
            part["side_dynamics"]=dict(status="NOT_CERTIFIED",ratio=2.,
                geometry_error=4.,reason="Joint acceleration limit exceeded",
                estimated_duration_s=20.,window_s=10.)
            return part
        with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()), \
             patch("core.atx_side_dynamics.SideDynamics") as cls:
            cls.return_value.assess.side_effect=assess
            result=select_sampled_groups(cat,selected_windows={1:(0,18)},side_context=f.context)
        self.assertEqual(result["groups"],[])
        failure=result["failed_groups"][0];preview=failure["preview_route"]
        self.assertTrue(preview["preview_only"])
        self.assertEqual(preview["baseline_first_status"],"NUMERICAL_ROUTE_UNRESOLVED")
        self.assertEqual(set(preview["covered_pose_ids"]),set(range(1,10)))
        self.assertIn("Joint acceleration",failure["reason"])
        self.assertEqual(cat["poses"],old)
        with self.assertRaisesRegex(ValueError,"preview-only"):
            sparse_group_records(preview,1.,np.eye(4),20.,{})

    def test_dynamic_failure_recovers_certified_partial_and_retains_originals(self):
        from test_atx_side_continuous import PlaneSearch
        from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        f,cat=self.fixture();old=copy.deepcopy(cat["poses"])
        def assess(part,refine=False):
            good=len(part["pose_ids"])<9
            part["side_dynamics"]=dict(status=PASS if good else "NOT_CERTIFIED",
                ratio=.8 if good else 2.,geometry_error=.5 if good else 4.,reason="Joint acceleration")
            return part
        with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()), \
             patch("core.atx_side_dynamics.SideDynamics") as cls:
            cls.return_value.assess.side_effect=assess
            result=select_sampled_groups(cat,selected_windows={1:(0,18)},side_context=f.context)
        self.assertEqual(result["failed_groups"],[])
        route=result["groups"][0]
        self.assertTrue(route["coverage_recovery"])
        self.assertEqual(route["coverage_status"],"PARTIAL_TARGETS_PENDING")
        self.assertEqual(route["side_dynamics"]["status"],PASS)
        retained=set(route["covered_pose_ids"]);pending=set(route["uncovered_pose_ids"])
        self.assertTrue(retained and pending and not retained&pending)
        self.assertEqual(retained|pending,set(range(1,10)))
        self.assertEqual(cat["poses"],old)
        self.assertEqual(route["start_x_m"],cat["world_x_m"][0])
        self.assertEqual(route["end_x_m"],cat["world_x_m"][18])
        sparse=sparse_group_records(route,1.,np.eye(4),150.,context_signature(*f.context))
        with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()):
            dense=finish_sparse_groups(sparse,*f.context,1.,np.eye(4),.03,20.,350.)
        self.assertEqual({p["pose_id"] for p in dense[0]["_atx_side_unscheduled_anchors"]},pending)
        self.assertEqual({i for r in dense for i in r["_atx_side_original_anchor_ids"]},retained)
        from core.trajectory_4 import pending_side_coverage,at4_source_records
        self.assertEqual(pending_side_coverage(dense),[dict(source_group=1,pending_pose_ids=sorted(pending))])
        self.assertFalse(any("_atx_side_unscheduled_anchors" in r for r in at4_source_records(dense)))


    def test_unsupported_analytic_route_retains_legacy_validation(self):
        from test_atx_side_continuous import PlaneSearch
        from core.atx_route_draft import select_sampled_groups
        f,cat=self.fixture()
        def assess(part,refine=False):
            part["side_dynamics"]=dict(status="UNSUPPORTED",reason="Non-coaxial TCP")
            return part
        with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()), \
             patch("core.atx_side_dynamics.SideDynamics") as cls:
            cls.return_value.assess.side_effect=assess
            result=select_sampled_groups(cat,selected_windows={1:(0,18)},side_context=f.context)
        self.assertEqual(result["failed_groups"],[])
        self.assertEqual(result["groups"][0]["side_dynamics"]["status"],"UNSUPPORTED")

    def test_certified_alternative_selected_at_same_coverage_and_window(self):
        from test_atx_side_continuous import PlaneSearch
        from core.atx_route_draft import select_sampled_groups
        f,cat=self.fixture()
        seen=[]
        def assess(part,refine=False):
            order=tuple(part["pose_ids"])
            if not seen:seen.append(order)
            different=order!=seen[0]
            part["side_dynamics"]=dict(status=PASS if different else "NOT_CERTIFIED",
                ratio=.8 if different else 2.5,geometry_error=.1 if different else 4.)
            return part
        with patch("core.atx_group_connection.ConnectionSearch",return_value=PlaneSearch()), \
             patch("core.atx_side_dynamics.SideDynamics") as cls:
            cls.return_value.assess.side_effect=assess
            result=select_sampled_groups(cat,selected_windows={1:(0,18)},side_context=f.context)
        self.assertEqual(result["failed_groups"],[])
        route=result["groups"][0]
        self.assertEqual(route["side_dynamics"]["status"],PASS)
        self.assertEqual(set(route["covered_pose_ids"]),set(range(1,10)))
        self.assertNotEqual(tuple(route["side_partials"][0]["pose_ids"]),seen[0])
        self.assertEqual(route["start_x_m"],cat["world_x_m"][0])
        self.assertEqual(route["end_x_m"],cat["world_x_m"][18])


if __name__=="__main__":unittest.main()
