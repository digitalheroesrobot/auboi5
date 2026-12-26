"""Robot-first regression: physical coverage, exact timing, GPU proposal fallback."""
import copy
import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation

from test_atx_side_dynamics import synthetic_chain
from ATX_Robot_First import optimize,guide_clock,batch_fk,certify
from AT2_Moving_Side import source_clock,solve_moving
from Compute_Backend import ComputeBackend
from Painting_Timing import PlanRejected
from core.atx_side_dynamics import SideDynamics
from core.atx_robot_first import audit,solve
from core.trajectory_4 import at4_source_records


class Plane:
    """An exact analytical plane ray/visibility fixture, not the user mesh."""
    minimum=50.;maximum=90.
    def __init__(self,height):
        self.height=height;self.ok=np.array([True]);self.labels=np.array([1])
        self.normal=np.array([[0.,0.,-1.]])
        self.surface=SimpleNamespace(visible=lambda origin,targets:np.ones(len(targets),bool))
        self.block=False
    def witness(self,p,q):
        p=np.asarray(p,float);a=Rotation.from_quat(q).as_matrix()[:,2]
        if self.block or a[2]<.707:return None
        d=(self.height-p[2])/a[2]
        if not self.minimum-1e-6<=d<=self.maximum+1e-6:return None
        return dict(nozzle_mm=p.tolist(),surface_mm=(p+d*a).tolist(),quat_xyzw=list(q),
            face=0,surface_id=1,surface_normal=[0.,0.,-1.])
    def segment(self,a,b):
        if self.block:return None
        return []


class RobotFirstTests(unittest.TestCase):
    def setUp(self):
        self.model=synthetic_chain()
        self.initial=np.array([.7,-.4,.8,.5,-1.2,.3])
        p,r,*_=self.model.fk(self.initial)
        z=r[:,2];x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x);y=np.cross(z,x)
        self.R=np.column_stack((x,y,z))
        self.tf=np.eye(4);self.tf[:3,:3]=self.R
        self.axis=x;self.conveyor=.03;self.clock=np.linspace(0.,2.,12)
        self.limits=(np.full(6,2.5),np.full(6,3.),np.full(6,np.inf))
        self.backend=ComputeBackend("cpu",log=lambda _:None)
        q=np.tile(self.initial,(len(self.clock),1))
        self.seed=q
        self.poses=np.c_[p-self.clock[:,None]*x*self.conveyor,np.tile(Rotation.from_matrix(r).as_quat(),(len(q),1))]
        self.hits=self.poses[:,:3]+.06*z
        self.corr=(float(p@x),.005)
        local=self.poses[:,:3]@self.R*1000
        rot=Rotation.from_matrix(self.R.T@r).as_quat()
        self.search=Plane(local[0,2]+60.)
        self.points=[dict(self.search.witness(pos,rot),atx_pose_ids=[i+1]) for i,pos in enumerate(local)]
        self.part=dict(connected_points=copy.deepcopy(self.points),fixed_baseline_source_points=copy.deepcopy(self.points),
            fixed_baseline=dict(world_x_m=float(local[0,0]/1000.),half_width_mm=5.,max_deviation_mm=4.,
                product_rotation=np.eye(3).tolist(),compression=1.,max_tcp_shift_mm=0.),
            start_x_m=0.,end_x_m=.06,speed_mm_s=30.,length_mm=60.,painting_time_s=2.,window_s=2.,
            pose_ids=list(range(1,len(q)+1)),baseline_first=True)
        self.dynamics=SimpleNamespace(model=self.model,initial=self.initial,limits=self.limits,
            product=np.eye(4),axis=x,conveyor=self.conveyor,maximum=.35,search=self.search,
            profile=dict(standoff_mm=50.,spray_cone_angle_deg=50.),nominal=50.,tilt=45.)

    def test_joint_space_optimizer_and_cad_admission(self):
        old=copy.deepcopy(self.part)
        scorer=SideDynamics.__new__(SideDynamics);scorer.product=np.eye(4)
        scorer.robot_inverse=self.tf;scorer.axis=self.axis;scorer.conveyor=self.conveyor
        _,rows,tf,corr,window=scorer._inputs(self.part)
        trial,report=solve(self.dynamics,self.part,rows,tf,corr,window,15.,lambda:None)
        self.assertIsNotNone(trial,report)
        self.assertEqual(report["status"],"NUMERICAL_PAINT_PASS_ONLY")
        self.assertTrue(trial["robot_first"])
        self.assertEqual(report["robot_first_required_rows"],len(self.points))
        self.assertEqual(self.part,old)
        self.assertEqual(trial["pose_ids"],self.part["pose_ids"])
        np.testing.assert_allclose(np.array(trial["robot_first_clock_s"])[trial["robot_first_required_indices"]][[0,-1]],[0.,2.])
        audit(trial,trial["connected_points"],self.search,self.dynamics.profile,np.eye(4),self.conveyor)
        # The exact same proposed path must fail if live CAD changes.
        self.search.block=True
        with self.assertRaises(ValueError):
            audit(trial,trial["connected_points"],self.search,self.dynamics.profile,np.eye(4),self.conveyor)
        self.search.block=False
        bad=copy.deepcopy(trial);bad["fixed_baseline_source_points"][bad["robot_first_required_indices"][1]]["surface_mm"][0]+=10.
        with self.assertRaisesRegex(ValueError,"target or anchor changed"):
            audit(bad,bad["connected_points"],self.search,self.dynamics.profile,np.eye(4),self.conveyor)

    def test_guide_clock_python310_compatible_and_preserves_all_source_rows(self):
        import ast
        import inspect
        import ATX_Robot_First
        # ast.parse(feature_version=...) alone can accept starred subscripts
        # on newer interpreters. Explicitly forbid Python 3.11 starred indices.
        tree=ast.parse(inspect.getsource(ATX_Robot_First),feature_version=(3,10))
        for node in ast.walk(tree):
            if isinstance(node,ast.Subscript):
                items=node.slice.elts if isinstance(node.slice,ast.Tuple) else [node.slice]
                self.assertFalse(any(isinstance(item,ast.Starred) for item in items))
        t=np.linspace(0.,10.,389)
        breaks=np.array([0.,.001,1.2345,5.,10.])
        proposal=SimpleNamespace(clock=t,curve=SimpleNamespace(t=breaks))
        for subdivisions in (1,2,3,4):
            with self.subTest(subdivisions=subdivisions):
                clock,indices=guide_clock(proposal,subdivisions)
                np.testing.assert_array_equal(clock[indices],t)
                self.assertTrue(np.all(np.diff(clock)>1e-5))
                self.assertTrue(np.all(np.isin(breaks,clock)))
                expected=np.concatenate([t,breaks]+[
                    t[:-1]+np.diff(t)*k/subdivisions for k in range(1,subdivisions)])
                self.assertEqual(len(clock),len(np.unique(expected)))
                self.assertLessEqual(len(clock),2048)

    def test_cad_feedback_projects_rejected_pose_without_mutating_targets(self):
        from core.atx_side_manifold import projected_guards
        from ATX_Robot_First import refit_with_cad
        old=copy.deepcopy(self.part)
        points=self.part["connected_points"];i=5
        # A CAD-rejected pose is too close to the plane. The projected
        # feedback must be a real checked witness, not a made-up hit.
        p=np.array(points[i]["nozzle_mm"])+[0.,0.,20.]
        quat=points[i]["quat_xyzw"]
        self.assertIsNone(self.search.witness(p,quat))
        result=projected_guards(self.dynamics,self.part,SimpleNamespace(clock=self.clock),
            [(self.clock[i],p,quat,i,False)],self.tf,lambda:None)
        self.assertIsNotNone(result)
        gt,gp,gz=result
        local=(gp-gt[:,None]*self.axis*self.conveyor)@self.R*1000.
        self.assertIsNotNone(self.search.witness(local[0],quat))
        self.assertEqual(self.part,old)
        normals=-Rotation.from_quat(self.poses[:,3:]).as_matrix()[:,:,2]
        proposals=optimize(self.model,self.poses,self.hits,np.zeros(len(self.clock),bool),self.clock,
            self.axis*self.conveyor,self.corr,self.limits,self.initial,.05,.09,45.,.35,
            budget=3.,seed=self.seed,backend=self.backend,max_proposals=1,surface_normals=normals)
        self.assertTrue(proposals)
        revised=refit_with_cad(self.model,self.poses,self.hits,np.zeros(len(self.clock),bool),proposals[0],
            self.axis*self.conveyor,self.corr,self.limits,.05,.09,45.,.35,self.backend,lambda:None,result,normals)
        self.assertTrue(np.isfinite(revised.curve(self.clock)).all())
        np.testing.assert_array_equal(revised.clock,self.clock)
        self.search.block=True
        self.assertIsNone(projected_guards(self.dynamics,self.part,SimpleNamespace(clock=self.clock),
            [(self.clock[i],p,quat,i,False)],self.tf,lambda:None))
        self.assertEqual(self.part,old)

    def test_feedback_loop_runs_before_independent_admission(self):
        from core import atx_robot_first as adapter
        scorer=SideDynamics.__new__(SideDynamics);scorer.product=np.eye(4)
        scorer.robot_inverse=self.tf;scorer.axis=self.axis;scorer.conveyor=self.conveyor
        _,rows,tf,corr,window=scorer._inputs(self.part)
        old=copy.deepcopy(self.part)
        materialize=adapter._materialize
        calls=[]
        def reject_first(dynamics,part,rows,transform,corridor,proposal,clock,indices,stop,feedback):
            calls.append(1)
            if len(calls)==1:
                j=5;p=part["connected_points"][j]
                feedback.append((float(proposal.clock[j]),np.asarray(p["nozzle_mm"])+[0.,0.,20.],
                    p["quat_xyzw"],j,False))
                return None
            return materialize(dynamics,part,rows,transform,corridor,proposal,clock,indices,stop,feedback)
        with patch("core.atx_robot_first._materialize",side_effect=reject_first):
            trial,report=solve(self.dynamics,self.part,rows,tf,corr,window,15.,lambda:None)
        self.assertGreaterEqual(report["robot_first_cad_feedback_rounds"],1,report)
        self.assertIsNotNone(trial,report)
        self.assertEqual(report["status"],"NUMERICAL_PAINT_PASS_ONLY")
        audit(trial,trial["connected_points"],self.search,self.dynamics.profile,np.eye(4),self.conveyor)
        self.assertEqual(self.part,old)

    def test_gpu_batch_and_cpu_fallback(self):
        q=np.tile(self.initial,(64,1))
        expected=batch_fk(self.model,q,self.backend,lambda:None)
        class Fake:
            def __init__(self):
                self.cuda=SimpleNamespace(Device=lambda device:contextlib.nullcontext())
                self.fail=False
            def asnumpy(self,x):
                if self.fail:raise RuntimeError("device lost")
                return np.asarray(x)
            def __getattr__(self,k):return getattr(np,k)
        fake=Fake();self.backend.cp=fake
        with patch("Compute_Backend.qualify_six_axis_backend",return_value=True):
            actual=batch_fk(self.model,q,self.backend,lambda:None)
            self.assertEqual(self.backend.gpu_calls,1)
            for a,b in zip(actual,expected):np.testing.assert_allclose(a,b,atol=1e-12)
            fake.fail=True
            fallback=batch_fk(self.model,q,self.backend,lambda:None)
            self.assertEqual(self.backend.name,"CPU")
            for a,b in zip(fallback,expected):np.testing.assert_allclose(a,b,atol=1e-12)

    def test_fixed_clock_preserved_and_tampering_rejected(self):
        t=self.clock.copy();t[3]+=.025
        rows=[dict(_atx_side_robot_first=True,_atx_side_source_time_s=float(x),
            _atx_side_source_group=1,_atx_side_robot_first_seed_rad=self.initial.tolist()) for x in t]
        self.assertTrue(np.array_equal(source_clock(self.poses,2.,.03,rows=rows),t))
        self.assertEqual(at4_source_records(rows),rows)
        for change in ("partial","end","speed","order"):
            bad=copy.deepcopy(rows)
            if change=="partial":bad[1].pop("_atx_side_robot_first")
            if change=="end":bad[-1]["_atx_side_source_time_s"]+=.1
            if change=="speed":bad[1]["_atx_side_source_time_s"]=.00001
            if change=="order":bad[2]["_atx_side_source_time_s"]=bad[1]["_atx_side_source_time_s"]
            with self.assertRaises(PlanRejected):
                source_clock(self.poses,2.,.03,rows=bad)
        np.testing.assert_allclose(source_clock(self.poses,2.,.03),self.clock)

    def test_preferred_seed_is_still_collision_checked(self):
        checked=[]
        def valid(i,t,q):checked.append(i);return True
        q=solve_moving(self.model,self.poses,self.clock,self.axis,self.conveyor,
            self.initial,*self.limits[:2],180.,lambda:None,valid,preferred=self.seed)
        np.testing.assert_allclose(q,self.seed,atol=1e-10)
        self.assertEqual(checked,list(range(len(q))))
        with patch("Aubo_Axial_Analytic.candidates",return_value=iter(())),patch("AT2_Moving_Side.exact_side_candidates",return_value=iter(())):
            with self.assertRaises(PlanRejected):
                solve_moving(self.model,self.poses,self.clock,self.axis,self.conveyor,
                    self.initial,*self.limits[:2],180.,lambda:None,lambda *a:False,preferred=self.seed)
            bad=self.seed.copy();bad[2,0]+=.01
            with self.assertRaises(PlanRejected):
                solve_moving(self.model,self.poses,self.clock,self.axis,self.conveyor,
                    self.initial,*self.limits[:2],180.,lambda:None,lambda *a:True,preferred=bad)



    def test_at4_independently_rechecks_explicit_clock_and_six_axis_seed(self):
        from AT4_Planner import moving_side_reference
        t=self.clock.copy();t[3]+=.02
        poses=self.poses.copy();poses[3,:3]-=.02*self.axis*self.conveyor
        rows=[dict(_atx_side_robot_first=True,_atx_side_source_time_s=float(x),
            _atx_side_source_group=1,_atx_side_baseline_first=True,_atx_calculated_speed=True,
            surface_point_source="PICKED_SURFACE",group_id=1,stroke_id=1) for x in t]
        section=dict(poses=poses,source_rows=list(range(1,len(poses)+1)),moving_seed_rad=self.seed,
                     moving_source_times_s=t)
        timing=dict(window=2.,nominal=2.,speed=.03)
        settings=dict(axis=self.axis,conveyor=self.conveyor,paint_speed=.35)
        with patch("AT4_Planner.joint_count",return_value=6):
            ref=moving_side_reference(section,rows,self.tf,0.,settings,self.model,timing,lambda:None)
            np.testing.assert_array_equal(ref["times"],t)
            bad=dict(section,moving_source_times_s=self.clock)
            with self.assertRaises(PlanRejected):
                moving_side_reference(bad,rows,self.tf,0.,settings,self.model,timing,lambda:None)
            bad=dict(section,moving_seed_rad=self.seed.copy())
            bad["moving_seed_rad"][3,0]+=.01
            with self.assertRaisesRegex(PlanRejected,"no longer matches"):
                moving_side_reference(bad,rows,self.tf,0.,settings,self.model,timing,lambda:None)

    def test_finish_materializes_exact_arrival_clock_and_seed_provenance(self):
        from test_atx_side_continuous import ContinuousTests,PlaneSearch
        from core.atx_route_draft import sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        from core.atx_side_continuous import _arc
        fixture=ContinuousTests();fixture.setUp()
        search=PlaneSearch()
        route=fixture.run_select("robot3",search)
        part=route["side_partials"][0];points=part["connected_points"]
        arc=_arc(points);clock=arc/part["speed_mm_s"]
        part.update(robot_first=True,robot_first_clock_s=clock.tolist(),
            robot_first_joint_seed_rad=[[0.]*6 for _ in points],robot_first_max_speed_mm_s=350.,
            robot_first_required_points=copy.deepcopy(part["fixed_baseline_source_points"]),
            robot_first_required_coverage=copy.deepcopy(points),
            robot_first_required_indices=list(range(len(points))))
        signature=context_signature(*fixture.context)
        records=sparse_group_records(route,1.,np.eye(4),150.,signature)
        with patch("core.atx_group_connection.ConnectionSearch",return_value=search):
            dense=finish_sparse_groups(records,*fixture.f.mesh,fixture.f.profile,5.,45.,1.,np.eye(4),.03,30.,350.,preferred_speed=150.)
        np.testing.assert_allclose([r["_atx_side_source_time_s"] for r in dense],clock)
        self.assertEqual(len(dense),len(points))
        self.assertTrue(all(r["_atx_side_robot_first"] is True and len(r["_atx_side_robot_first_seed_rad"])==6 for r in dense))
        np.testing.assert_allclose([r["t_product_s"]-dense[0]["t_product_s"] for r in dense],clock)

    def test_impossible_limits_and_cancellation_not_a_pass(self):
        proposals=optimize(self.model,self.poses,self.hits,np.zeros(len(self.clock),bool),self.clock,
            self.axis*self.conveyor,self.corr,self.limits,self.initial,.05,.09,45.,.35,
            budget=2.,seed=self.seed,backend=self.backend,max_proposals=1)
        self.assertTrue(proposals)
        # No mathematical proposal can bypass the exact independent hull
        # validator even if the fit itself has returned.
        from scipy.interpolate import CubicSpline,BPoly
        from AT4_Planner import check_bounds
        varied=self.seed.copy();varied[:,0]+=np.linspace(0.,.1,len(varied))
        with self.assertRaises(PlanRejected):
            check_bounds(BPoly.from_power_basis(CubicSpline(self.clock,varied,axis=0)),
                         self.model,(np.full(6,.001),np.full(6,.001),np.full(6,np.inf)))
        t,idx=guide_clock(proposals[0]);np.testing.assert_array_equal(t[idx],self.clock)
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            optimize(self.model,self.poses,self.hits,np.zeros(len(self.clock),bool),self.clock,
                self.axis*self.conveyor,self.corr,self.limits,self.initial,.05,.09,45.,.35,
                lambda:(_ for _ in ()).throw(RuntimeError("cancelled")),seed=self.seed,backend=self.backend)


if __name__=="__main__":unittest.main()
