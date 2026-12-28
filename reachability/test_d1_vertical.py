"""Synthetic six-axis chain and moving scene. No ROS or physical robot."""
import unittest
from unittest.mock import patch
import numpy as np
from scipy.spatial.transform import Rotation
from Axial_IK import AxialIK
from Aubo_Axial_Analytic import NAMES
from D1_Vertical import paths,limits,demand
from ATX_Pose_Feasibility import scan
from Compute_Backend import ComputeBackend


def fixture():
    pi=np.pi
    angles=[[0,0,pi],[-pi/2,-pi/2,0],[-pi,0,0],[pi,0,pi/2],[-pi/2,0,0],[pi/2,0,0],[0,0,0]]
    offsets=[[0,0,.12],[0,.12,0],[.41,0,0],[.38,0,0],[0,.1,0],[0,-.09,0],[0,0,.12]]
    xml='<robot>'
    for i,(r,p) in enumerate(zip(angles,offsets)):
        name,kind=(NAMES[i],"revolute") if i<6 else ("tip","fixed")
        xml+=f'<joint name="{name}" type="{kind}"><child link="{i+1}"/><parent link="{i}"/>'
        xml+='<origin xyz="%s" rpy="%s"/>'%(' '.join(map(str,p)),' '.join(map(str,r)))
        xml+='<axis xyz="0 0 1"/><limit lower="-3.14" upper="3.14"/></joint>'
    return AxialIK(xml+'</robot>',"0","7",NAMES)


class Scene:
    model=dict(joints=NAMES,limits={j:dict(has_velocity_limits=True,max_velocity=1.,
            has_acceleration_limits=True,max_acceleration=2.) for j in NAMES})
    def place(self,m):self.x=m[0,3]
    def valid(self,q):return not self.block or abs(self.x-.03)>1e-7
    def verify(self):pass


class Tests(unittest.TestCase):
    def setUp(self):
        self.model=fixture()
        p,r,*_=self.model.fk(np.array([.2,-.6,.8,.3,1.1,.7]))
        self.t=np.linspace(0,2,65)
        self.xyz=p+np.cos(np.pi*self.t)[:,None]*[0,0,.018]
        self.r=np.tile(r,(len(self.t),1,1))

    def test_branch_and_dynamics(self):
        bounds=limits(Scene.model)
        trial=paths(self.model,self.xyz,self.r,self.t,bounds,lambda:None)
        self.assertTrue(trial)
        for ratio,margin,q in trial:
            self.assertLessEqual(ratio,1)
            np.testing.assert_allclose(q,q[::-1],atol=1e-8)
            self.assertGreater(demand(q,self.t/100,bounds),1.)
        self.xyz[19,2]=4.
        self.assertFalse(paths(self.model,self.xyz,self.r,self.t,bounds,lambda:None))

    def test_scan_atomic(self):
        scene=Scene()
        poses=[dict(nozzle_mm=(1000*p-[30*t,0,0]).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
                    special_kind="visible_side",spray_on=True,conveyor_offset_m=.03*t,d1_time_s=t,d1_start_m=0.)
               for p,r,t in zip(self.xyz,self.r,self.t)]
        for scene.block in (False,True):
            result=scan(self.model,poses,np.eye(4),np.eye(4),0.,.06,.06,scene,
                        workers=1,backend=ComputeBackend("cpu",log=lambda s:None),progress=lambda s:None,
                        joint_names=NAMES,envelope=False)
            self.assertEqual(result["best_pass_count"],0 if scene.block else len(poses))
            self.assertFalse(result["executable"])

    def test_panel_to_full_atx_run(self):
        self.panel_run("robot_sync")

    def test_powder_panel_to_full_atx_run(self):
        self.panel_run("powder_sync")

    @patch("core.side_scope.INSPECTION_ONLY",False)
    def test_auto_side_panel_to_full_atx_run(self):
        self.panel_run("auto_side")

    def panel_run(self,mode):
        from unittest.mock import patch
        from types import SimpleNamespace
        from core.trajectory_x_pose import generate_sparse_controls
        from core.visible_side_conveyor import config
        from core.atx_cyclic_side import confirmed_run
        from test_visible_side import panel,VIEW
        from test_visible_side_conveyor import MOTION,BOUNDS
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        labels=np.ones(len(f),int)
        robot=np.eye(4)
        robot[:3,:3]=np.eye(3)[:,[2,0,1]]@self.r[0].T
        robot[:3,3]=[.16,-PROFILE["standoff_mm"]*.001,.05]-robot[:3,:3]@self.xyz[16]
        cfg=dict(config(np.eye(4),MOTION,BOUNDS),robot_base=robot.tolist(),
                 product_frame=np.eye(4).tolist(),workspace=[0.,.5],grid_step_m=.1)
        geo=[]
        spec=dict(Scene.model,urdf="",base="",tip="")
        with patch.dict("sys.modules",{"core.aubo_atx":SimpleNamespace(active=lambda:True),
                "core.aubo_preview":SimpleNamespace(load_model=lambda _: (spec,None))}),patch("Axial_IK.AxialIK",return_value=self.model):
            poses,_=generate_sparse_controls(v,f,labels,labels>0,[1],PROFILE,5.,
                surface_groups={1:1},methods={1:"side_surface"},tilt_deg=45.,stop=lambda:None,
                progress_callback=lambda _:None,geometry_callback=geo.append,side_view=VIEW,
                side_conveyor=cfg,side_pattern=mode)
        guide=geo[0]["special_guides"][0]
        if mode in ("powder_sync","auto_side"):
            pattern=guide["pattern"]
            self.assertTrue(pattern["powder_study"])
            self.assertAlmostEqual(sum(pattern["powder_deposit"]["areas"]),100.)
            self.assertTrue(np.all(pattern["pass_spray_on"]))
            self.assertTrue(all(p["powder_sync"] for p in poses))
            low,high=pattern["spray_distance_range_mm"]
            self.assertGreaterEqual(low,100.-1e-5)
            self.assertLessEqual(high,150.+1e-5)
        scene=Scene()
        scene.block=False
        result=scan(self.model,poses,np.eye(4),robot,0.,.5,.1,scene,workers=1,
                    backend=ComputeBackend("cpu",log=lambda s:None),progress=lambda s:None,joint_names=NAMES)
        run=confirmed_run(result,guide,poses,None)
        self.assertTrue(run["d1_full"])
        self.assertEqual(len(run["poses"]),len(poses))
        self.assertTrue(run["_special_guide"]["conveyor_ready"])
        self.assertFalse(run["c_partial"])
        from core.atx_route_draft import select_sampled_groups,sparse_group_records,finish_sparse_groups
        from core.atx_catalogue import context_signature
        from core.atx_group_availability import export_windows
        result.update(_standard_geometry=geo[0],surface_methods={"1":"visible_side"})
        gid=guide["group_id"]
        run=select_sampled_groups(result,availability={gid:{}},selected_windows={})["groups"][0]
        self.assertIn(gid,export_windows(result,{},[gid],[run]))
        sig=context_signature(v,f,labels,labels>0,PROFILE,5.,45.)
        records=sparse_group_records(run,1.,np.eye(4),150.,sig)
        dense=finish_sparse_groups(records,v,f,labels,labels>0,PROFILE,5.,45.,1.,np.eye(4),.03,20.,350.)
        np.testing.assert_allclose([r["timestamp"] for r in dense],guide["conveyor_clock_s"])
        self.assertTrue(all(r["spray_on"] for r in dense))
        from core.trajectory_4 import at4_source_records
        from AT2_Moving_Side import eligible,source_clock
        from AT4_Planner import atx_timing
        rows=at4_source_records(dense)
        self.assertTrue(eligible(rows))
        timing=atx_timing(rows,run["start_x_m"],dict(conveyor=.03,paint_speed=.35,x_min=0.,x_max=.5))
        coordinates=np.asarray([r["nozzle_point_product"] for r in rows])/1000.
        quats=np.asarray([r["quaternion_product_xyzw"] for r in rows])
        clock=source_clock(np.c_[coordinates,quats],timing["window"],timing["speed"],rows=rows)
        np.testing.assert_allclose(clock,guide["conveyor_clock_s"])
        station=next(s for s in result["stations"] if s["solutions"])
        station["solutions"].pop(len(poses)//2)
        self.assertIsNone(confirmed_run(result,guide,poses,None))

    def test_powder_occlusion_and_symmetry(self):
        from core.side_powder import deposition
        class Mask:
            def visible(self,origin,points):
                return points[:,0]!=15
        p=np.array([[0.,0.,120.],[10.,0.,120.],[-10.,0.,120.],[15.,0.,120.],[0.,0.,180.]])
        stats=deposition(p,np.tile([0.,0.,-1.],(5,1)),np.ones(5),
                         np.zeros((3,3)),np.tile([0.,0.,1.],(3,1)),np.array([0.,.3,1.]),
                         50,lambda:None,Mask())
        dose=stats["relative"]
        self.assertGreater(dose[0],dose[1])
        self.assertEqual(dose[1],dose[2])
        self.assertEqual(stats["areas"][0],40.)
        np.testing.assert_array_equal(dose[3:],0.)

    def test_powder_recess_tracking(self):
        from core.side_powder import shortlist
        xyz=np.array([[x,20.*(x>0),z] for x in range(-60,61,5) for z in range(0,101,5)])
        options=shortlist(xyz,np.tile([0.,-1.,0.],(len(xyz),1)),np.ones(len(xyz)),
                          np.eye(3)[0],np.eye(3)[2],-np.eye(3)[1],0.,
                          dict(standoff_mm=50,spray_cone_angle_deg=50),30.,350.,2.5,lambda:None)
        t,p,aim,*_=next(item for item in options if "tracking" in item[-1])
        self.assertGreater(np.ptp(p[:,1]),1.)
        self.assertLessEqual(np.ptp(p[:,1]),50.)
        self.assertLess(np.ptp(p[:,0]+30*t),1e-7)

    def test_powder_recovery_keeps_heights_and_uses_selected_plane(self):
        from core.side_powder import search_passes, failure_summary
        points=np.array([[x,0.,z] for x in range(-60,61,10) for z in range(0,101,10)])
        options=search_passes(points,np.tile([0.,-1.,0.],(len(points),1)),np.ones(len(points)),
                              np.eye(3)[0],np.eye(3)[2],-np.eye(3)[1],80.,
                              dict(standoff_mm=50,spray_cone_angle_deg=50),30.,350.,2.5,lambda:None,[])
        heights=set()
        for t,p,aim,n,phase,field in options:
            if field.startswith("100 mm · yaw 0° · tilt 0° · selected plane") and phase==0:
                np.testing.assert_allclose(p[:,1],-100.)
                heights.add(round(float(np.ptp(p[:,2])),5))
        self.assertGreater(len(heights),1)
        message=failure_summary([dict(reason="gun_collision")]*3+[dict(reason="no_hit")],0)
        self.assertIn("gun_collision: 3",message)
        self.assertIn("no_hit: 1",message)

    def test_batched_visibility_matches_vtk_across_occluder(self):
        from core.fast_paint_coverage import VTKSurface
        from core.side_powder import visible_batch
        from test_standard_special_patterns import PROFILE
        from test_visible_side import panel
        v,f=panel()
        front=v.copy()
        front[:,1]=-40.
        front[:,0]*=.25
        surface=VTKSurface(np.vstack([v,front]),np.vstack([f,f+len(v)]),PROFILE,1.,solid_gun=True)
        origin=np.array([0.,-120.,50.])
        targets=np.c_[np.linspace(-59.,59.,4097),np.zeros(4097),np.full(4097,50.)]
        expected=surface.visible(origin,targets)
        self.assertTrue(expected.any() and not expected.all())
        np.testing.assert_array_equal(visible_batch(surface,origin,targets,lambda:None),expected)

    @patch("core.side_scope.INSPECTION_ONLY",False)
    def test_auto_retry_reuses_bank_and_validates_only_side(self):
        import threading
        from types import SimpleNamespace
        from unittest.mock import patch
        from core.trajectory_x_pose import generate_and_scan
        from test_visible_side import panel,VIEW
        from test_visible_side_conveyor import MOTION,BOUNDS
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        labels=np.ones(len(f),int)
        robot=np.eye(4)
        robot[:3,:3]=np.eye(3)[:,[2,0,1]]@self.r[0].T
        robot[:3,3]=[.16,-PROFILE["standoff_mm"]*.001,.05]-robot[:3,:3]@self.xyz[16]
        scene=Scene()
        scene.block=False
        log=[]
        attempts=[]
        def run_scan(request,*args):
            return scan(self.model,request["poses"],np.eye(4),robot,0.,.5,.1,scene,workers=1,
                backend=ComputeBackend("cpu",log=lambda _:None),progress=log.append,joint_names=NAMES)
        def search(rows,*args,**kw):
            from AT2_Moving_Side import eligible,STATUS
            self.assertTrue(eligible(rows))
            self.assertTrue(all(len(r["_atx_side_robot_first_seed_rad"])==6 for r in rows))
            self.assertTrue(kw["confirmed_only"] and kw["retain_jobs"])
            x=rows[0]["_atx_side_area_start_x_m"]
            attempts.append(np.array([r["nozzle_point_product"] for r in rows]))
            return dict(groups=[dict(selected_x_m=x,validated_job=dict(plan=dict(status=STATUS)))])
        def at4(*args,**kw):
            if len(attempts)==1:raise RuntimeError("compensated painting trajectory rejected")
            return dict(phases=[dict(phase="PAINT")])
        spec=dict(Scene.model,urdf="",base="",tip="")
        with patch.dict("os.environ",AUBO_PAINTING_MODE="1"),patch.dict("sys.modules",{
                "core.aubo_atx":SimpleNamespace(active=lambda:True,validate_profile=lambda _:None,run_scan=run_scan),
                "core.aubo_preview":SimpleNamespace(load_model=lambda _: (spec,None)),
                "core.trajectory_x_search":SimpleNamespace(search=search,cad_signature=lambda *a:"test")}),\
                patch("Axial_IK.AxialIK",return_value=self.model),patch("core.trajectory_4.run_at4",at4):
            result=generate_and_scan(v,f,labels,labels>0,[1],PROFILE,5.,np.eye(4),robot,MOTION,
                threading.Event(),directory=".",surface_groups={1:1},methods={1:"side_surface"},
                tilt_deg=45.,progress_callback=log.append,side_view=VIEW,side_speed_bounds=BOUNDS,
                side_pattern="auto_side")
        self.assertEqual(len(attempts),2)
        self.assertFalse(np.array_equal(*attempts))
        self.assertIn("_auto_side_output",result)
        self.assertEqual(result["side_conveyor"]["d1_skip"],1)
        self.assertTrue(any("Reusing" in line for line in log))

    def test_auto_roll_and_mirrored_stroke(self):
        from core.auto_side import vertical_choices
        from unittest.mock import patch
        with patch("D1_Vertical.paths",wraps=paths) as solve:
            choices=vertical_choices(self.model,self.xyz,self.r,self.t,limits(Scene.model),lambda:None,{})
        self.assertEqual(len(solve.call_args.args[1]),33)
        self.assertTrue(choices)
        for _,_,q,roll in choices:
            self.assertAlmostEqual((q[:,5].min()+q[:,5].max())/2,self.model.center[5])
            for i in (0,16,32,48,64):
                pos,rotation,*_=self.model.fk(q[i])
                np.testing.assert_allclose(pos,self.xyz[i],atol=1e-6)
                np.testing.assert_allclose(rotation,self.r[i]@Rotation.from_rotvec([0,0,roll]).as_matrix(),atol=1e-6)

    def test_auto_lateral_limit_is_scoped(self):
        scene=Scene()
        scene.block=False
        poses=[dict(nozzle_mm=(1000*p-[30*t,0,0]).tolist(),quat_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
                    special_kind="visible_side",spray_on=True,conveyor_offset_m=.03*t,d1_time_s=t,
                    d1_start_m=0.,powder_sync=True) for p,r,t in zip(self.xyz,self.r,self.t)]
        def run():
            return scan(self.model,poses,np.eye(4),np.eye(4),0.,.06,.06,scene,workers=1,
                        backend=ComputeBackend("cpu",log=lambda _:None),progress=lambda _:None,
                        joint_names=NAMES,envelope=False)
        for t,row in zip(self.t,poses):row["nozzle_mm"][0]+=3*np.sin(np.pi*t/2)**2
        with self.assertRaises(ValueError):run()
        for row in poses:row["auto_side"]=True
        self.assertEqual(run()["best_pass_count"],len(poses))
        poses[32]["nozzle_mm"][0]+=6
        with self.assertRaises(ValueError):run()

    def test_stage_one_scope(self):
        import threading
        from core.standard_target_preview import build_standard_target_preview
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[0.,30.,0.],v+[140.,0.,0.]]
        f=np.r_[f,f+4,f+8]
        labels=np.repeat([1,2,3],2)
        with patch("core.side_conveyor_sync.generate",side_effect=AssertionError):
            r=build_standard_target_preview(v,f,labels,labels>0,[1,2,3],PROFILE,5.,
                threading.Event(),surface_groups={1:1,2:2,3:3},
                methods={1:"visible_side",2:"visible_side",3:"hole"},side_view=VIEW,
                standard_side_pattern="auto_side",connect_side_paths=True)
        self.assertEqual(r["status"],"F_SIDE_SCOPE_ONLY")
        self.assertNotIn("nozzle_mm",r)
        self.assertFalse(r["executable"])
        np.testing.assert_allclose(r["area_mm2"],[12000,0,12000],atol=1e-5)
        self.assertTrue(np.all(r["face_ids"]<4))

    def test_stage_one_rejects_atx_before_scan(self):
        from core.trajectory_x_pose import generate_sparse_controls
        with self.assertRaisesRegex(ValueError,"Stage 1"):
            generate_sparse_controls(None,None,None,None,[1],{},5.,surface_groups={1:1},
                methods={1:"side_surface"},tilt_deg=45.,stop=lambda:None,
                progress_callback=lambda _:None,side_pattern="auto_side")

    def test_stage_two_world_y(self):
        from core.side_scope import distance_window
        for sign in (-1,1):
            for depth in (40,70):
                r=distance_window([0.,depth],[1,2],sign)
                self.assertEqual(r["best_y_mm"],depth+80 if sign==1 else -80)
                self.assertAlmostEqual(r["common"][1]-r["common"][0],70-depth)
            r=distance_window([0,80],[1,2],sign)
            self.assertIsNone(r["common"])
            self.assertEqual(r["missing_mm"],10)
            self.assertEqual(r["best_y_mm"],80+sign*80)
        self.assertEqual(distance_window([0,70,100],[1,2,1],1)["best_y_mm"],150)

    def test_stage_two_occlusion_and_transform(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[0.,30.,0.]]
        f=np.r_[f,f+4]
        frame=np.eye(4)
        frame[1,3]=.4
        r=analyse(v,f,[1,1,2,2],[True]*4,[1,2],{1:"visible_side",2:"visible_side"},
                  PROFILE,VIEW,threading.Event(),lambda _:None,product=frame)
        self.assertEqual(r["distance"]["common"],(250,320))
        self.assertAlmostEqual(r["weights_mm2"][r["eligible"]].sum(),12000.)
        self.assertFalse(r["executable"])

    def test_multi_plane_keeps_hidden_area_in_denominator(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[0,30,0]]
        f=np.r_[f,f+4]
        r=analyse(v,f,[1]*4,[True]*4,[1],{1:"visible_side"},PROFILE,VIEW,threading.Event(),lambda _:None)
        m=r["multi"]
        self.assertTrue(m["passed"])
        self.assertGreaterEqual(m["percent"],90.)
        self.assertLess(m["percent"],97.)
        self.assertAlmostEqual(sum(x["area_mm2"] for x in m["settings"]),m["area_mm2"])
        self.assertAlmostEqual(m["percent"],100*m["area_mm2"]/24000)
        self.assertFalse(r["executable"])

    def test_multi_plane_disjoint_depths(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[180,95,0]]
        f=np.r_[f,f+4]
        r=analyse(v,f,[1]*4,[True]*4,[1],{1:"visible_side"},PROFILE,VIEW,threading.Event(),lambda _:None)
        m=r["multi"]
        self.assertTrue(m["passed"])
        self.assertAlmostEqual(m["percent"],100.)
        self.assertEqual(len(m["settings"]),2)
        for j,item in enumerate(m["settings"]):
            y=r["points_mm"][m["owner"]==j,1]
            d=(y-item["y_mm"])/item["spray"][1]
            self.assertTrue(np.all((d>=80-1e-6)&(d<=150+1e-6)))

    def test_reverse_approach_is_reported_separately(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[180.,0.,0.]]
        f=np.r_[f,f[:,::-1]+4]
        r=analyse(v,f,[1]*4,[True]*4,[1],{1:"visible_side"},PROFILE,VIEW,threading.Event(),lambda _:None)
        m=r["multi"]
        self.assertFalse(m["same_passed"])
        self.assertAlmostEqual(m["same_percent"],50.)
        self.assertTrue(m["passed"])
        self.assertTrue(any(s["reverse"] for s in m["settings"]))

    def test_auto_side_scope_uses_base_and_excludes_only_rear(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        v=np.r_[v,v+[0,30,0],v+[0,15,0]]
        f=np.r_[f,f[:,::-1]+4,f+8]
        for sign in (-1,1):
            robot=np.eye(4)
            robot[1,3]=sign
            r=analyse(v,f,[1]*6,[True]*6,[1],{1:"visible_side"},PROFILE,
                dict(VIEW,direction=[0,0,-1]),threading.Event(),lambda _:None,robot_base=robot)
            auto=r["auto"]
            self.assertEqual(r["side_sign"],sign)
            self.assertAlmostEqual(auto["area"],24000.)
            self.assertFalse(auto["excluded"][r["face_ids"]>=4].any())
            self.assertFalse(np.any(auto["covered"] & auto["excluded"]))
            self.assertTrue(all(not item["reverse"] for item in auto["settings"]))
            self.assertFalse(r["executable"])

    def test_stage_three_fixed_branch_and_nozzle_projection(self):
        from core.side_vertical_screen import screen,bands
        axis=self.r[0,:,2]
        self.assertGreater(abs(axis[1]),1e-4)
        nozzle=self.xyz*1000
        target=nozzle+110*axis
        data=dict(points_mm=target,auto=dict(area=100.),multi=dict(owner=np.zeros(len(target),int),
                  settings=[dict(reverse=False,y_mm=nozzle[0,1],area_mm2=100.,spray=axis.tolist())]))
        row=bands(data,np.eye(4))[0]
        self.assertAlmostEqual(row["low"],nozzle[:,2].min())
        self.assertAlmostEqual(row["high"],nozzle[:,2].max())
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=.05,workspace_x_resolution_mm=25.,
                    workspace_conveyor_speed_mm_s=30.)
        result=screen(data,np.eye(4),np.eye(4),motion,150.,350.,self.model,
                      limits(Scene.model),lambda:None,lambda _:None)
        self.assertAlmostEqual(result["percent"],100.)
        self.assertTrue(result["mask"].all())
        self.assertLessEqual(result["rows"][0]["demand"],.800001)
        self.assertGreater(result["rows"][0]["margin"],0.)
        target[0,0]+=100
        with self.assertRaisesRegex(ValueError,"window"):
            screen(data,np.eye(4),np.eye(4),motion,150.,350.,self.model,
                   limits(Scene.model),lambda:None,lambda _:None)

    def test_stage_three_gate_keeps_stage_two(self):
        import threading
        from core.side_scope import analyse
        from test_visible_side import panel,VIEW
        from test_standard_special_patterns import PROFILE
        v,f=panel()
        robot=np.eye(4)
        robot[1,3]=-.6
        with patch("core.side_vertical_screen.installed",side_effect=FileNotFoundError("model missing")) as run:
            r=analyse(v,f,[1,1],[True]*2,[1],{1:"visible_side"},PROFILE,None,
                      threading.Event(),lambda _:None,robot_base=robot,vertical_config=({},150,350))
            self.assertEqual(run.call_count,1)
            self.assertIn("model missing",r["vertical_error"])
            self.assertTrue(r["auto"]["passed"])
            self.assertFalse(r["executable"])
            r=analyse(np.r_[v,v+[0,5,0]],np.r_[f,f+4],[1]*4,[True]*4,[1],{1:"visible_side"},
                      PROFILE,VIEW,threading.Event(),lambda _:None,robot_base=robot,vertical_config=({},150,350))
            self.assertEqual(run.call_count,1)
            self.assertIn("below 90%",r["vertical_error"])

    def test_stage_four_time_budget(self):
        from core.side_passage import budget
        rows=[dict(index=i,seconds=1.) for i in range(3)]
        masks=[np.array([0,1]),np.array([1,2]),np.array([0,1])]
        windows=np.tile([8.,9.],(3,1))
        r=budget(rows,masks,windows,np.ones(3),3.,30.,lambda:None)
        self.assertEqual(r["status"],"OVER_BUDGET")
        self.assertAlmostEqual(r["seconds"],2.)
        self.assertEqual(r["percent"],100.)
        if r["upper_percent"] is not None:self.assertAlmostEqual(r["upper_percent"],200/3)
        self.assertFalse(r["executable"])
        windows[:,1]=12.
        r=budget(rows,masks,windows,np.ones(3),3.,30.,lambda:None)
        self.assertEqual(r["status"],"NEEDS_SCHEDULING")
        self.assertFalse(r["executable"])

    def test_stage_four_replay(self):
        from core.fast_paint_coverage import VTKSurface
        from core.side_passage import passage
        from test_visible_side import panel
        v,f=panel()
        samples=np.array([[-30.,0.,70.],[30.,0.,30.]])
        row=dict(index=0,xmin=-30.,xmax=30.,low=20.,high=80.,left=30.,right=270.,
                 y=-110.,axis=[0.,1.,0.],seconds=.8)
        vertical=dict(rows=[row],percent=100.,area=2.,mask=[True,True],x=150.,window_s=10.)
        data=dict(vertical=vertical,weights_mm2=np.ones(2),excluded=np.zeros(2,bool),
                  points_mm=samples,face_ids=np.array([1,0]))
        def run():
            return passage(data,v,f,np.eye(4),VTKSurface(v,f,{},1.),lambda:None,lambda _:None)
        result=run()
        self.assertAlmostEqual(result["speed_mm_s"],30.)
        self.assertAlmostEqual(result["span_s"],2.)
        self.assertFalse(result["executable"])
        vertical["percent"]=89.
        self.assertEqual(run()["status"],"STAGE_3_BELOW_TARGET")
        vertical["percent"]=100.
        row["y"]=-160.
        with self.assertRaises(ValueError):run()
