"""Station-fixed repeating patterns: geometry, timing, and no executable export."""
import threading
import unittest
import numpy as np
from core.side_standard_pattern import cycle, standardize
from core.standard_target_preview import build_standard_target_preview
from core.visible_side_conveyor import config
from core.fast_paint_coverage import VTKSurface
from test_visible_side import panel, VIEW
from test_standard_special_patterns import PROFILE
from test_visible_side_conveyor import MOTION, BOUNDS

class StandardPatternTests(unittest.TestCase):
    def test_d_continuous_spray(self):
        from core.atx_cyclic_side import guide_from_preview
        v,f=panel();l=np.ones(len(f),int);cfg=config(np.eye(4),MOTION,BOUNDS)
        r=build_standard_target_preview(v,f,l,l>0,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,side_conveyor=cfg,
            connect_side_paths=True,standard_side_pattern="robot_sync")
        q=r["standard_side_pattern"]
        self.assertTrue(q["pass_spray_on"].all() and q["spray_on"].all())
        self.assertAlmostEqual(q["spray_time_s"],q["pass_time_s"])
        guide=guide_from_preview(r,v,f,l,[1],VIEW,cfg,PROFILE,5.,lambda:None)
        self.assertTrue(guide["spray_on"].all())
        np.testing.assert_allclose(np.ptp(q["pass_station_mm"][:,:2],axis=0),0,atol=1e-8)
        np.testing.assert_allclose(np.ptp(q["quat_xyzw"],axis=0),0,atol=1e-8)
        self.assertIsNone(q["d1_branch"])
        q["pass_verified_hit"][len(q["pass_clock_s"])//2]=False
        guide=guide_from_preview(r,v,f,l,[1],VIEW,cfg,PROFILE,5.,lambda:None)
        self.assertTrue(guide["spray_on"].all())
        np.testing.assert_array_equal(guide["impact_faces"]>=0,q["pass_verified_hit"])

    def test_atx_c_pass(self):
        from core.trajectory_x_pose import generate_sparse_controls
        from core.atx_route_draft import select_sampled_groups
        from ATX_Pose_Feasibility import scan
        from Compute_Backend import ComputeBackend
        from test_atx_pose import SimModel,Scene
        v,f=panel()
        labels=np.ones(len(f),int)
        cfg=config(np.eye(4),MOTION,BOUNDS)
        geometry=[]
        poses,_=generate_sparse_controls(v,f,labels,labels>0,[1],PROFILE,5.,
            surface_groups={1:1},methods={1:"side_surface"},tilt_deg=45.,stop=lambda:None,
            progress_callback=lambda _:None,geometry_callback=geometry.append,side_view=VIEW,
            side_conveyor=cfg,side_pattern="conveyor_sync")
        guide=geometry[0]["special_guides"][0]
        pattern=guide["pattern"]
        self.assertEqual(pattern["mode"],"conveyor_sync")
        np.testing.assert_array_equal([p["spray_on"] for p in poses],pattern["pass_spray_on"])
        np.testing.assert_array_equal([p["nozzle_mm"] for p in poses],pattern["pass_product_local_mm"])
        np.testing.assert_array_equal([p["quat_xyzw"] for p in poses],pattern["quat_xyzw"])
        np.testing.assert_allclose([p["conveyor_offset_m"] for p in poses],
                                   pattern["pass_clock_s"]*cfg["conveyor_mm_s"]/1000.)
        # The stock SimModel has a fixed +Z nozzle. Use a Cartesian
        # position + rotation vector fixture for the side-facing scan.
        from scipy.spatial.transform import Rotation
        class CartesianFixture(SimModel):
            lower=np.full(7,-4.)
            upper=np.full(7,4.)
            def fk(self,q):
                return q[:3],Rotation.from_rotvec(q[3:6]).as_matrix(),None,None
            def solve(self,p,r,seed):
                return np.r_[p,Rotation.from_matrix(r).as_rotvec(),0.],0.,0.,0.
        report=scan(CartesianFixture(),poses,np.eye(4),np.eye(4),0.,.5,.25,Scene(),
            workers=1,backend=ComputeBackend("cpu",log=lambda _:None),envelope=False,
            progress=lambda _:None)
        self.assertTrue(report["complete"])
        self.assertFalse(report["executable"])
        report.update(poses=poses,_standard_geometry=geometry[0],surface_methods={"1":"visible_side"})
        result=select_sampled_groups(report,availability={guide["group_id"]:{}},selected_windows={})
        from core.atx_route_draft import sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        from core.trajectory_4 import at4_source_records
        from AT2_Moving_Side import eligible,source_clock
        from core.atx_cyclic_side import select
        run=result["groups"][0]
        self.assertTrue(run["c_partial"])
        from core.atx_group_availability import export_windows
        band=export_windows(report,{},[run["group"]],[run])[run["group"]]
        self.assertEqual(band[0],run["passage_index"])
        self.assertTrue(run["uncovered_pose_ids"])
        self.assertTrue(all(p["spray_on"] for p in run["poses"]))
        sig=context_signature(v,f,labels,labels>0,PROFILE,5.,45.)
        records=sparse_group_records(run,1.,np.eye(4),150.,sig)
        dense=finish_sparse_groups(records,v,f,labels,labels>0,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        self.assertEqual(len(dense[0]["_atx_side_unscheduled_anchors"])+len(dense),len(poses))
        rows=at4_source_records(dense)
        self.assertTrue(eligible(rows))
        xyz=np.asarray([r["nozzle_point_product"] for r in rows])/1000.
        quat=np.asarray([r["quaternion_product_xyzw"] for r in rows])
        g=run["_special_guide"]
        clock=source_clock(np.c_[xyz,quat],g["conveyor_clock_s"][-1],g["conveyor_speed_mm_s"]/1000.,rows=rows)
        np.testing.assert_allclose(clock,g["conveyor_clock_s"])
        from AT4_Planner import atx_timing,side_corridor,check_side_corridor
        x=run["start_x_m"]
        timing=atx_timing(rows,x,dict(conveyor=.03,paint_speed=.35,x_min=0.,x_max=.5))
        self.assertAlmostEqual(timing["window"],clock[-1])
        transform=np.eye(4);transform[0,3]=x
        axis=np.array([1.,0.,0.])
        corridor=side_corridor(rows,transform,x,axis)
        for point,t in zip(xyz,clock):
            check_side_corridor(point+axis*(x+.03*t),axis,corridor)
        from core.atx_cyclic_side import confirmed_run
        self.assertGreater(len(run["c_options"]),1)
        key=run["c_options"][1][0]
        alternative=confirmed_run(report,guide,poses,None,choice=key)
        self.assertEqual(alternative["c_choice"],key)
        self.assertNotEqual(alternative["covered_pose_ids"],run["covered_pose_ids"])
        self.assertIsNone(confirmed_run(report,guide,poses,None,choice=(-1,1,2)))
        from ATX_Pose_Feasibility import _side_detail_ids
        anchor=run["poses"][0]["pose_id"]-1
        ids=np.delete(np.arange(len(poses)),anchor)
        detail=_side_detail_ids(ids,poses,[dict(pose_index=anchor)])
        self.assertEqual(len(set(detail)),128)
        self.assertNotIn(anchor,detail)
        self.assertTrue(np.any(np.diff(detail)==1))
        # Neither a missing middle result nor a mismatched X may be bridged.
        first=run["poses"][:7]
        self.assertEqual(len(first),7)
        subset={p["pose_id"] for p in first}
        station=next(s for s in report["stations"] if s["index"]==run["passage_index"])
        good=[s for s in station["solutions"] if poses[s["pose_index"]]["pose_id"] in subset]
        only=dict(report,stations=[dict(station,solutions=good)])
        self.assertEqual(len(confirmed_run(only,guide,poses,None)["poses"]),7)
        bad=[dict(s,actual_world_x_m=99.) if poses[s["pose_index"]]["pose_id"]==first[3]["pose_id"] else s for s in good]
        self.assertIsNone(confirmed_run(dict(report,stations=[dict(station,solutions=bad)]),guide,poses,None))
        self.assertIsNone(confirmed_run(dict(report,stations=[dict(station,solutions=bad[:3])]),guide,poses,None))
        for p,t in zip(run["poses"],clock):
            old=poses[p["pose_id"]-1]
            self.assertAlmostEqual(run["start_x_m"]+.03*t,
                report["world_x_m"][run["passage_index"]]+old["conveyor_offset_m"])
        failure=select(report,guide,poses,None)
        route=failure["preview_route"]
        self.assertTrue(route["preview_only"])
        self.assertEqual(route["total"],len(poses))
        self.assertTrue(route["all_independent_poses_passed"])
        self.assertTrue(route["all_selected_witnesses_covered"])
        # A partial coating remains partial even with every pose accepted.
        from core.atx_cyclic_side import select
        partial=dict(pattern,all_selected_witnesses_covered=False,
                     uncovered_witness_count=4292,sampled_swept_coverage_percent=94.26)
        failure=select(report,dict(guide,pattern=partial),poses,None)
        route=failure["preview_route"]
        self.assertTrue(route["preview_only"])
        self.assertTrue(route["all_independent_poses_passed"])
        self.assertFalse(route["all_selected_witnesses_covered"])
        self.assertEqual(route["uncovered_witness_count"],4292)
        self.assertEqual(route["sampled_swept_coverage_percent"],94.26)
        self.assertIn("Partial sampled coating",failure["reason"])

    def test_sparse_first_coverage_matches_full_query_with_occlusion(self):
        from core.side_regional_sweep import _coverage
        class Surface:
            def visible(self,origin,targets):
                return targets[:,0] < 180.
        x=np.linspace(-100.,200.,1501)
        p=np.column_stack((x,np.zeros((len(x),2))))
        weights=np.linspace(1.,3.,len(p))
        origins=np.zeros((35,3))
        origins[:,0]=np.linspace(-90.,190.,35)
        origins[:,2]=50.
        active=np.ones(35,bool)
        active[10:14]=False
        route=dict(nozzle_mm=origins,direction=np.tile([0.,0.,-1.],(35,1)),spray_on=active)
        mask,percent=_coverage(route,p,np.zeros(len(x),int),weights,np.array([[0.,0.,1.]]),
            Surface(),dict(standoff_mm=50.,spray_cone_angle_deg=30.),lambda:None)
        expected=(x<180.) & (np.min(abs(x[:,None]-origins[active,0]),axis=1)<=50.*np.tan(np.pi/12))
        np.testing.assert_array_equal(mask,expected)
        self.assertAlmostEqual(percent,100.*weights[expected].sum()/weights.sum())

    def test_closed_regular_raster_and_round_turns(self):
        e=np.eye(3)
        xyz,paint,starts,controls=cycle(e[2],e[0],-e[1],50.,0.,100.,[0.,20.,40.,60.],.4)
        np.testing.assert_array_equal(xyz[0],xyz[-1])
        np.testing.assert_allclose(xyz[:,1],-50.)
        for j,a in enumerate(starts):
            end=np.flatnonzero(~paint[a+1:])[0]+a
            self.assertAlmostEqual(abs(xyz[end,2]-xyz[a,2]),100.)
            self.assertAlmostEqual(xyz[end,0],j*20.)
            self.assertEqual(np.sign(xyz[end,2]-xyz[a,2]),(-1)**j)
        ds=np.diff(xyz,axis=0)
        tangents=ds/np.linalg.norm(ds,axis=1)[:,None]
        self.assertGreater(np.min(np.sum(tangents[1:]*tangents[:-1],axis=1)),.99)
        self.assertGreater(tangents[0]@tangents[-1],.99)

    def test_both_modes_conveyor_scope_and_preservation(self):
        v,f=panel();l=np.ones(len(f),int);cfg=config(np.eye(4),MOTION,BOUNDS)
        r=build_standard_target_preview(v,f,l,l>0,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,side_conveyor=cfg,
            connect_side_paths=True,standard_side_pattern="vertical")
        regional=r["side_connected_path"]
        saved=regional["nozzle_mm"].copy()
        original=r["coverage_surface_mm"].copy()
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        vertical=r["standard_side_pattern"]
        horizontal=standardize(r,regional,v,f,l,[1],VIEW,cfg,surface,PROFILE,5.,threading.Event(),mode="horizontal")
        for q in (vertical,horizontal):
            self.assertFalse(q["executable"])
            self.assertEqual(q["mechanical_invalid_count"],0)
            self.assertAlmostEqual(q["sampled_swept_coverage_percent"],100.,delta=.2)
            np.testing.assert_array_equal(q["nozzle_mm"][0],q["nozzle_mm"][-1])
            self.assertTrue(np.all(np.diff(q["clock_s"])>0))
            self.assertAlmostEqual(q["cycle_travel_mm"],q["cycle_time_s"]*cfg["conveyor_mm_s"])
            self.assertAlmostEqual(q["vertical_extent_mm"],np.ptp(original[:,2]))
            self.assertEqual(len(q["coverage_witness_passed"]),len(original))
            np.testing.assert_allclose(q["pass_station_mm"]-q["pass_product_local_mm"],
                q["pass_conveyor_offset_mm"][:,None]*np.asarray(cfg["axis"])[None,:])
            self.assertFalse(np.any(q["pass_spray_on"]&~q["pass_mechanical_valid"]))
            self.assertTrue(q["all_selected_witnesses_covered"])
            self.assertTrue(q["sampled_gun_clearance_passed"])
            self.assertAlmostEqual(q["cycle_equivalents"],q["pass_time_s"]/q["cycle_time_s"])
            self.assertEqual(q["complete_cycles"]+q["partial_cycles"],q["cycles_intersected"])
            self.assertEqual(q["spray_active_cycles"],len(np.unique(q["pass_cycle_index"][q["pass_spray_on"]])))
            np.testing.assert_allclose(q["direction"][0],q["direction"][-1])
            self.assertAlmostEqual(abs(q["quat_xyzw"][0]@q["quat_xyzw"][-1]),1.)
            self.assertGreaterEqual(q["spray_distance_range_mm"][0],PROFILE["standoff_mm"]-1e-5)
        self.assertLessEqual(vertical["station_x_span_mm"],cfg["corridor_mm"]+1e-8)
        self.assertAlmostEqual(horizontal["stroke_extent_mm"],np.ptp(original[:,0]))
        np.testing.assert_array_equal(original,r["coverage_surface_mm"])
        np.testing.assert_array_equal(saved,regional["nozzle_mm"])
        # Conveyor speed changes the required recurrence, not the station geometry.
        faster=standardize(r,regional,v,f,l,[1],VIEW,dict(cfg,conveyor_mm_s=cfg["conveyor_mm_s"]*2),
                           surface,PROFILE,5.,threading.Event())
        np.testing.assert_allclose(faster["nozzle_mm"],vertical["nozzle_mm"])
        self.assertAlmostEqual(faster["required_vertical_speed_mm_s"],2*vertical["required_vertical_speed_mm_s"])

    def test_c_fixed_x_clock_and_speed_limit(self):
        from core.side_conveyor_sync import sweep_clock
        t,x,z,n,pitch=sweep_clock(-60.,60.,0.,100.,30.,55.,25.,2.5,350.)
        np.testing.assert_allclose(x+30.*t,x[0],atol=1e-10)
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertLessEqual(np.max(np.abs(np.diff(z)/np.diff(t))),350.)
        self.assertIsNone(sweep_clock(-60.,60.,0.,100.,30.,1.,25.,2.5,350.))

    def test_c_interleaves_regions_in_conveyor_order(self):
        from core.side_regional_sweep import conveyor_stroke_order
        def stroke(x):
            return dict(nozzle_mm=np.array([[x,0.,0.],[x,0.,100.]]))
        original=[(1,stroke(150.)),(1,stroke(20.)),(2,stroke(120.)),(2,stroke(40.))]
        ordered=conveyor_stroke_order(original,np.array([1.,0.,0.]))
        self.assertEqual([r for r,_ in ordered],[1,2,2,1])
        self.assertEqual([s["nozzle_mm"][0,0] for _,s in ordered],[150.,120.,40.,20.])
        self.assertEqual([s["nozzle_mm"][0,0] for _,s in original],[150.,20.,120.,40.])
        self.assertEqual({id(s) for _,s in ordered},{id(s) for _,s in original})

    def test_spray_clock_preserves_off_edges_and_limits_turn_speed(self):
        from core.side_conveyor_sync import spray_clock
        p=np.array([[0.,0.,0.],[1.,0.,0.],[2.,0.,0.],[2.02,0.,0.],
                    [2.04,.001,0.],[3.,.1,0.],[4.,.2,0.]])
        a=np.tile([0.,0.,1.],(len(p),1))
        on=np.array([False,True,True,True,True,True,False])
        ds=np.linalg.norm(np.diff(p,axis=0),axis=1)
        old=np.r_[0.,np.cumsum(ds/250.)]
        new=spray_clock(old,p,a,on,np.eye(3)[0],
            dict(conveyor_mm_s=30.,minimum=20.,preferred=250.,maximum=350.))
        self.assertTrue(np.all(np.diff(new)>=np.diff(old)-1e-12))
        np.testing.assert_allclose(np.diff(new)[[0,-1]],np.diff(old)[[0,-1]])
        self.assertLess((ds/np.diff(new))[2],100.)

    def test_c_retime_regional_world_velocity_and_no_disconnected_route(self):
        from core.side_conveyor_sync import retime_regional
        axis=np.array([1.,0.,0.])
        cfg=dict(conveyor_mm_s=30.,minimum=20.,preferred=150.,maximum=350.)
        p=np.array([[200.,0.,0.],[200.,0.,100.],[100.,10.,100.],[100.,10.,0.],[0.,10.,0.]])
        route=dict(nozzle_mm=p,direction=np.tile([0.,1.,0.],(len(p),1)),
                   spray_on=np.ones(len(p),bool),stroke_starts=np.array([0,2]),
                   sampled_cad_valid=True,break_before=[])
        t,q,a,on,starts=retime_regional(route,axis,cfg,2.5)
        world=q+30.*t[:,None]*axis
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(world,axis=0),axis=1)/np.diff(t)),350.+1e-6)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(world,axis=0),axis=1)),2.5+1e-8)
        self.assertLessEqual(np.max(np.linalg.norm(np.diff(q,axis=0),axis=1)),2.5+1e-8)
        np.testing.assert_allclose(q[starts],p[[0,2]])
        self.assertFalse(on[0]);self.assertFalse(on[-1])
        self.assertIsNone(retime_regional(dict(route,break_before=[2]),axis,cfg,2.5))
        self.assertIsNone(retime_regional(dict(route,sampled_cad_valid=False),axis,cfg,2.5))

    def test_c_local_height_and_tracking_clock(self):
        from core.side_conveyor_sync import adaptive_clock
        # Left half lower than right half: turn heights must adapt locally.
        x=np.repeat(np.linspace(-150.,150.,301),2)
        z=np.column_stack((np.zeros(301),np.where(x[::2]<0,40.,160.))).ravel()
        t,u,h,n,pitch=adaptive_clock(-150.,150.,0.,160.,30.,55.,10.,2.5,350.,0,
            x,z,longitudinal_margin=40.,tracking_mm=60.)
        self.assertTrue(np.all(np.diff(t)>0))
        self.assertTrue(np.all(np.diff(u)<0))
        self.assertAlmostEqual(np.ptp(u+30.*t),60.)
        self.assertLessEqual(np.max(np.hypot(np.diff(h),np.diff(u+30.*t))/np.diff(t)),350.+1e-8)
        self.assertLess(np.max(h[u<-100.]),100.)
        self.assertGreater(np.max(h[u>100.]),150.)

    def test_c_recovery_margin_and_guided_aim(self):
        from scipy.spatial import cKDTree
        from core.side_conveyor_sync import sweep_clock,guided_pose_field
        e=np.eye(3)
        base=sweep_clock(-60.,60.,0.,100.,30.,55.,25.,2.5,350.)
        ext=sweep_clock(-60.,60.,0.,100.,30.,55.,25.,2.5,350.,longitudinal_margin=80.)
        self.assertGreater(ext[0][-1],base[0][-1])
        np.testing.assert_allclose(ext[1]+30.*ext[0],ext[1][0],atol=1e-10)
        p=np.array([[0.,0.,0.],[20.,0.,20.]])
        outward=-e[1]
        aim=guided_pose_field(np.array([-50.,50.]),np.array([0.,20.]),p,
            np.tile(outward,(2,1)),e[0],e[2],outward,np.full(2,60.),.1,
            cKDTree(p[:,[0,2]]))
        np.testing.assert_allclose(np.linalg.norm(aim,axis=1),1.)
        self.assertTrue(np.all(aim@(-outward)>=np.cos(np.deg2rad(35.))-1e-10))

    def test_c_standard_preview_and_exact_moving_transform(self):
        v,f=panel();l=np.ones(len(f),int);cfg=config(np.eye(4),MOTION,BOUNDS)
        r=build_standard_target_preview(v,f,l,l>0,[1],PROFILE,5.,threading.Event(),
            surface_groups={1:1},methods={1:"visible_side"},side_view=VIEW,side_conveyor=cfg,
            connect_side_paths=True,standard_side_pattern="conveyor_sync")
        q=r["standard_side_pattern"]
        self.assertNotIn("side_connected_path",r)
        self.assertEqual(q["status"],"STANDARD_PATTERN_PREVIEW")
        self.assertIn("generation_stage_seconds",q)
        self.assertGreaterEqual(q["full_mechanical_rows"],len(q["pass_clock_s"]))
        self.assertFalse(q["executable"]);self.assertFalse(q["periodic"])
        if not q.get("regional_retimed"):
            self.assertLessEqual(q["station_x_span_mm"],60.+1e-8)
        self.assertLessEqual(q["peak_tcp_speed_mm_s"],cfg["maximum"]+1e-8)
        self.assertTrue(q["sampled_gun_clearance_passed"])
        self.assertEqual(len(q["coverage_witness_passed"]),len(r["coverage_surface_mm"]))
        np.testing.assert_allclose(q["pass_station_mm"]-q["pass_product_local_mm"],
            q["pass_conveyor_offset_mm"][:,None]*np.asarray(cfg["axis"])[None,:],atol=1e-8)
        self.assertFalse(np.any(q["pass_spray_on"]&~q["pass_mechanical_valid"]))
        self.assertFalse(q["pass_spray_on"][0]);self.assertFalse(q["pass_spray_on"][-1])
        self.assertTrue(q["pass_spray_on"].any())
        from core.atx_cyclic_side import guide_from_preview
        guide=guide_from_preview(r,v,f,l,[1],VIEW,cfg,PROFILE,5.,lambda:None)
        np.testing.assert_array_equal(guide["spray_on"],q["pass_spray_on"])
        np.testing.assert_allclose(guide["quat_xyzw"],q["quat_xyzw"])
        np.testing.assert_array_equal(guide["control_indices"],np.arange(len(q["pass_clock_s"])))
        self.assertFalse(guide["conveyor_ready"])
        self.assertTrue(np.all(guide["impact_faces"][~guide["spray_on"]]==-1))

    def test_c_separating_plane_and_reused_mechanical_checks(self):
        from core.side_conveyor_sync import separated_rows
        from core.side_regional_sweep import check
        from core.visible_side import CameraView
        v,f=panel()
        surface=VTKSurface(v,f,PROFILE,1.,solid_gun=True)
        camera=CameraView(VIEW,v,surface)
        outward=np.array([0.,-1.,0.])
        p=np.array([[0.,-100.,50.],[0.,-10.,50.]])
        aim=np.tile(-outward,(len(p),1))
        normals=np.tile(outward,(len(f),1))
        allowed=np.ones(len(f),bool);stop=lambda:None
        mask=separated_rows(p,aim,outward,float(np.max(v@outward)),50.,surface,PROFILE)
        np.testing.assert_array_equal(mask,[True,False])
        full=check(p,aim,False,50.,surface,camera,allowed,normals,stop)[0]
        self.assertTrue(full[0]);self.assertFalse(full[1])
        normal=check(p[:1],aim[:1],True,50.,surface,camera,allowed,normals,stop)
        reuse=check(p[:1],aim[:1],True,50.,surface,camera,allowed,normals,stop,mechanical_checked=True)
        for a,b in zip(normal,reuse):np.testing.assert_array_equal(a,b)

    def test_unavailable_and_cancelled_remain_non_executable(self):
        out=standardize({}, {}, None,None,None,None,None,None,None,None,None,threading.Event())
        self.assertFalse(out["executable"])
        self.assertEqual(out["status"],"STANDARD_PATTERN_UNAVAILABLE")

    def test_adaptive_fields_preserve_projection_and_periodic_orientation(self):
        from core.side_adaptive_nozzle import proposals,periodic_quaternions
        e=np.eye(3);v,f=panel()
        # Add an outward protrusion confined to the upper region.
        extra=np.array([[-20.,-40.,80.],[20.,-40.,80.],[20.,-40.,100.],[-20.,-40.,100.]])
        v=np.vstack((v,extra));f=np.vstack((f,[[4,5,6],[4,6,7]]))
        xyz,paint,starts,_=cycle(e[2],e[0],-e[1],90.05,0.,100.,[0.,20.],2.)
        fields=list(proposals(xyz,starts,paint,v,f,e[0],e[2],-e[1],50.,.05,
                              v,np.tile(-e[1],(len(v),1)),np.ones(len(v))))
        self.assertGreaterEqual(len(fields),16)
        self.assertGreater(np.ptp(fields[1][1][:,1]),1.)
        for _,q,aim in fields:
            np.testing.assert_allclose(q[:,[0,2]],xyz[:,[0,2]],atol=1e-9)
            np.testing.assert_allclose(q[0],q[-1])
            np.testing.assert_allclose(aim[0],aim[-1])
            np.testing.assert_allclose(np.linalg.norm(aim,axis=1),1.)
            quat=periodic_quaternions(aim,e[2])
            self.assertAlmostEqual(abs(quat[0]@quat[-1]),1.)
