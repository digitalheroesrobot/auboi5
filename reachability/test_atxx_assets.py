"""ATXX staging and orchestration tests. No live scene or controller."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import json
import numpy as np
from core import atxx, atxx_auto as auto, atxx_saved as saved, f6_cell
from core.f6_groups import GROUP
from test_atxx import item


class Assets(TestCase):
    def setUp(self):
        tmp=TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        self.ctx=dict(vertices=np.eye(3),faces=np.tile([0,1,2],(5,1)),labels=np.arange(1,6),
                      product=np.eye(4),profile=dict(spray_cone_angle_deg=60.),
                      bases={"robot1":np.eye(4)},atxx_files={},vertical_config=(self.motion,100.,250.))
        self.mask=np.ones(5,bool)
        self.work={k:({i},{}) for k,i in GROUP.items()}
        self.starts=dict(flange=100.,hole=250.,large_opening=400.,visible_side=560.)
        self.jobs=[]
        self.log=[]

    def write(self,k,*,passed=True,combined=False):
        x=self.starts[k]
        i=GROUP[k]
        t=np.arange(101)/100
        path=dict(met=True,spray_on=[True]*len(t),time_s=t.tolist(),origin_x_mm=(x+30*t).tolist(),
                  world_mm=np.c_[x+130*t,t*0,t*0].tolist(),display_mm=np.c_[100*t,t*0,t*0].tolist(),
                  world_quat_xyzw=[[0,0,0,1]]*len(t))
        report=dict(passed=passed,stages={"6-6":passed,"6-9":passed},scene="BLOCKED_BY_SPLINE",
                    joints_rad=np.zeros((len(t),6)).tolist())
        file=self.root/(k+".npz")
        np.savez(file,vertices_mm=self.ctx["vertices"],faces=self.ctx["faces"],product=np.eye(4),
                 six_json=json.dumps(report),trajectory_json=json.dumps(path),ml_robot_base=np.eye(4),
                 hole_json=json.dumps(dict(holes=[dict(surface_id=i)])),
                 flange_json=json.dumps(dict(selected_surface_ids=[i],entrance_label=i,open_orbit=k=="large_opening")),
                 cycle_json=json.dumps(dict(cone_deg=60.)),face_ids=[3,4] if combined else [i-1])
        self.ctx["atxx_files"][k]=str(file)
        return path

    def generate(self,kinds):
        case=self
        class Pool:
            def __init__(self,*a,**kw):
                f6_cell._event=Event()
                f6_cell._messages=kw["initargs"][5]
                atxx.station._inputs=(case.ctx,"robot1",case.mask,case.work)
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def submit(self,fn,key,k,bounds,root):
                case.jobs.append((k,fn,bounds))
                out=Future()
                if fn is auto.imported:
                    out.set_result(fn(key,k,bounds,root))
                elif fn is auto.original:
                    start=case.starts[k]
                    out.set_result(item(k,start,start+30))
                else:
                    case.assertIs(fn,auto.relocated)
                    if k=="hole" and getattr(case,"interrupt_hole",False):
                        out.set_exception(RuntimeError("ATXX validation unavailable · AT3 worker interrupted twice"))
                        return out
                    out.set_result(item(k,*bounds))
                return out
        def validate_source(key,k,bounds,root,*,saved_mean):
            p=f6_cell._event.atxx_path
            np.testing.assert_array_equal(p["_side_joints"],np.zeros((101,6)))
            np.testing.assert_array_equal(p["display_mm"][:,0],100*(np.arange(101)/100))
            np.testing.assert_array_equal(p["origin_x_mm"],self.starts[k]+30*(np.arange(101)/100))
            return dict(item(k,*p["origin_x_mm"][[0,-1]]),joint_reuse=True)
        model=dict(urdf="",srdf="",joints=list("abcdef"),limits={j:dict(max_velocity=2.) for j in "abcdef"})
        work={k:self.work[k] for k in kinds}
        with patch.object(atxx,"ProcessPoolExecutor",Pool),patch("core.aubo_motion.enabled",return_value=True), \
             patch("core.aubo_preview.load_model",return_value=(model,None)), \
             patch.object(atxx.station,"tasks",return_value=work),patch.object(atxx.checks,"candidate",validate_source), \
             patch.object(atxx.station,"validate",return_value=({},{})) as validate, \
             patch.object(atxx.checks,"package") as package,patch.object(atxx.checks,"replay"), \
             patch.object(atxx,"dashboard",return_value={}),patch.object(f6_cell,"_event",None,create=True), \
             patch.object(atxx.station,"_inputs",None,create=True),patch.object(f6_cell,"_messages",None,create=True):
            result=atxx.generate(self.ctx,"robot1",self.mask,self.root,Event(),self.log.append)
            validate.assert_called_once()
            package.assert_called_once()
            return result

    def test_four_assets_original_clock_and_barrier(self):
        for k in GROUP:self.write(k)
        _,plan,_,data=self.generate(GROUP)
        self.assertEqual(self.jobs[0],(auto.SIDE,auto.imported,(560.,590.)))
        self.assertEqual(len(self.jobs),4)
        self.assertEqual([c["start_mm"] for c in plan],sorted(self.starts.values()))
        m=data["atxx_metrics"]
        self.assertEqual((m["f6"],m["ik"],m["joint_reuse"],m["repositioned"]),(0,0,4,0))

    def test_no_files(self):
        self.generate(GROUP)
        self.assertEqual(self.jobs[0][0],auto.SIDE)
        self.assertEqual(len(self.jobs),4)
        self.assertTrue(all(y<560 or x>590 for _,_,(x,y) in self.jobs[1:]))

    def test_overlap_skips_blocked_ik(self):
        self.starts["hole"]=560.
        for k in (auto.SIDE,"hole"):self.write(k)
        _,plan,_,_=self.generate([auto.SIDE,"hole"])
        self.assertEqual(len(self.jobs),2)
        self.assertEqual(self.jobs[1],("hole",auto.relocated,(510.,540.)))
        self.assertEqual(plan[1]["start_mm"],560.)

    def test_insufficient_workspace(self):
        self.motion.update(workspace_x_min_m=.55,workspace_x_max_m=.60)
        self.starts["hole"]=560.
        for k in (auto.SIDE,"hole"):self.write(k)
        with self.assertRaisesRegex(ValueError,"No export"):
            self.generate(["hole",auto.SIDE])
        self.assertEqual(len(self.jobs),1)
        self.assertFalse(list(self.root.glob("ATXX_*")))

    def test_failed_and_changed_base(self):
        self.write("hole",passed=False)
        self.ctx["atxx_robot"]="robot1"
        self.ctx["bases"]["robot1"][0,3]=.2
        src=saved.stage(self.ctx,self.mask,self.work,self.root,self.log.append)
        self.assertFalse(src["hole"]["passed"])
        path=auto.source(self.root,"hole")
        self.assertIn("installation",str(path["source_changes"]))
        self.assertIn("6-6",str(path["source_reason"]))
        self.assertFalse(path["executable"])
        self.assertEqual(path["_side_joints"].shape,(101,6))
        self.assertTrue(self.generate(["hole"])[1][0]["repaired"])

    def test_rear_flange_joins_curved_surface(self):
        self.ctx["methods"]={"1":"flange","4":"visible_side","5":"flange"}
        mask=np.isin(self.ctx["labels"],[1,4,5])
        with patch("core.flange_back.rear_ids",return_value={5}):
            kinds=atxx.station.classified(self.ctx,mask)
            self.assertEqual(kinds,{1:"flange",4:auto.SIDE,5:auto.SIDE})
            work=atxx.station.tasks(self.ctx,"robot1",mask,lambda:None,allow_open_orbit=True)
        self.assertEqual(work,{"flange":({1},{}),auto.SIDE:({4,5},{})})
        self.write(auto.SIDE,combined=True)
        sources=saved.stage(self.ctx,mask,work,self.root,self.log.append)
        self.assertEqual(set(sources),{auto.SIDE})
        self.assertTrue(sources[auto.SIDE]["passed"])

    def test_rear_only_uses_group_four(self):
        mask=self.ctx["labels"]==5
        self.assertNotIn("rear_flange",GROUP)
        for kind in ("flange","rear_flange"):
            self.ctx["methods"]={"5":kind}
            with patch("core.flange_back.rear_ids",return_value={5} if kind=="flange" else set()):
                work=atxx.station.tasks(self.ctx,"robot1",mask,lambda:None,allow_open_orbit=True)
            self.assertEqual(work,{auto.SIDE:({5},{})})
            self.assertEqual(GROUP[auto.SIDE],4)

    def test_changed_conveyor_keeps_product_geometry(self):
        original=self.write("hole")
        self.motion["workspace_conveyor_speed_mm_s"]=35.
        saved.stage(self.ctx,self.mask,self.work,self.root,self.log.append)
        p=auto.source(self.root,"hole")
        np.testing.assert_array_equal(p["display_mm"],original["display_mm"])
        self.assertEqual(p["origin_x_mm"][-1],285.)
        np.testing.assert_array_equal(p["source_x"],original["origin_x_mm"])

    def test_integrated_round_trip_independent_assets(self):
        combined=dict(vertices_mm=self.ctx["vertices"],faces=self.ctx["faces"],product=np.eye(4))
        for k in GROUP:
            trajectory=self.write(k)
            record=dict(key=k,method=k,robot="robot1")
            report=dict(passed=True,stages={"6-9":True},joints_rad=np.zeros((101,6)))
            saved.save_asset(dict(trajectory=trajectory,six=report),record,self.ctx,self.mask,
                             *self.work[k],self.root)
            with np.load(self.root/(k+".asset.npz"),allow_pickle=False) as z:
                combined.update({"asset_"+k+"_"+key:z[key] for key in z.files})
        file=self.root/"robot1.npz"
        np.savez(file,**combined)
        self.ctx["atxx_files"]=dict.fromkeys(GROUP,str(file))
        _,plan,_,_=self.generate(GROUP)
        self.assertEqual(len(plan),4)
        self.assertTrue(all(c["joint_reuse"] for c in plan))

    def test_locked_hole_with_side_movement_disabled(self):
        self.ctx["atxx_relocate"]=False
        self.starts["hole"]=560.
        for k in ("hole",auto.SIDE):self.write(k)
        with self.assertRaisesRegex(ValueError,"anchor"):
            self.generate(["hole",auto.SIDE])
        self.assertFalse(self.jobs)

    def test_side_can_move_only_with_explicit_consent(self):
        self.ctx.update(atxx_relocate=False,atxx_move_side=True)
        self.starts["hole"]=560.
        for k in ("hole",auto.SIDE):self.write(k)
        _,plan,_,_=self.generate(["hole",auto.SIDE])
        self.assertEqual(self.jobs[0][1],auto.relocated)
        self.assertEqual(plan[1]["start_mm"],560.)

    def test_local_splice_and_boundaries(self):
        from scipy.spatial.transform import Rotation
        from test_d1_vertical import fixture
        from core.side_validation import saved_solution
        model=fixture()
        q=np.tile([.3,1.1,-1.2,-.5,.9,1.2],(40,1))
        p,r,*_=model.fk(q[0])
        path=dict(time_s=np.arange(len(q))*.01,world_mm=np.tile(1000*p,(len(q),1)),
                  world_quat_xyzw=np.tile(Rotation.from_matrix(r).as_quat(),(len(q),1)))
        bad=q.copy()
        bad[20,1]=99.
        fixed=saved.repair_joints(bad,path,np.eye(4),model,lambda:None)
        self.assertTrue(fixed["local_repair"])
        np.testing.assert_array_equal(fixed["joints_rad"][[0,-1]],q[[0,-1]])
        saved_solution(fixed["joints_rad"],path,np.eye(4),model,lambda:None)

    def test_saved_dispatch_preserves_method_context_for_all_groups(self):
        from core.f6_groups import current_method
        event=Event()
        event.atxx_path={"met":True}
        def check(path,*args,kind,ownership):
            self.assertIs(path,event.atxx_path)
            self.assertIs(ownership[1],self.mask)
            self.assertEqual(ownership[2],self.work[kind][0])
            self.assertEqual(current_method()["group_id"],GROUP[kind])
            return current_method()["method"]
        with patch.object(saved,"validate_side",autospec=True,side_effect=check) as validator:
            for k in GROUP:
                with self.subTest(method=k):
                    result=f6_cell.analyse_method(self.ctx,"robot1",self.mask,k,*self.work[k],event,self.log.append)
                    self.assertEqual(result,k)
                    self.assertIsNone(current_method())
            self.assertEqual(validator.call_count,4)

    def test_side_subset_replans_only_changed_group(self):
        for k in ("flange","hole"):
            self.write(k)
        self.write(auto.SIDE,combined=True)
        self.generate(["flange","hole",auto.SIDE])
        self.assertEqual(self.jobs[0][:2],(auto.SIDE,auto.original))
        self.assertTrue(all(fn is auto.imported for _,fn,_ in self.jobs[1:]))
        self.assertTrue(any("Side target triangles changed" in line for line in self.log))
        self.assertFalse(any("Ambiguous combined" in line for line in self.log))

    def test_interrupted_hole_keeps_old_candidate_for_new_flange(self):
        self.interrupt_hole=True
        def batches(root,bank,*args,**kwargs):
            yield {"hole":(150.,180.),"flange":(300.,330.)}
        self.starts["flange"]=self.starts["hole"]
        with patch.object(auto,"mixed_batches",batches):
            _,plan,_,_=self.generate(["hole","flange",auto.SIDE])
        self.assertEqual([(c["method"],c["start_mm"]) for c in plan],
                         [("hole",250.),("flange",300.),(auto.SIDE,560.)])
        self.assertTrue(any("retaining 1 verified" in s for s in self.log))
