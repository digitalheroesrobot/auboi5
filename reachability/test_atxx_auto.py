"""Offline regression tests for independent F6 clocks and AT5 batches."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from concurrent.futures import Future
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from core import atxx_auto as auto, atxx, f6_cell
from AT5_Planner import _checked, PlanRejected
from Aubo_Batch import check_at4


class Automatic(TestCase):
    def test_positions_scale_with_conveyor_and_both_orders(self):
        widths=dict(hole=100.,flange=40.,visible_side=300.)
        def positions(speed):
            return list(auto.placements(widths,700,0,1700,speed,np.ones(6)*3,False))
        a,b = positions(20),positions(40)
        self.assertAlmostEqual(700-b[0]["flange"][1],2*(700-a[0]["flange"][1]))
        self.assertEqual({min(row,key=row.get) for row in a},{"hole","flange"})
        for row in a:
            first,second=sorted(row.values())
            self.assertTrue(0<=first[0]<first[1]<second[0]<second[1]<700)
        self.assertTrue(any(auto.SIDE in row for row in
            auto.placements(widths,700,0,1700,20,np.ones(6)*3,True)))

    def test_original_without_temporary_inspection_files(self):
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        ctx=dict(product=np.eye(4),vertical_config=(motion,100.,250.),atxx_descending=True)
        path=dict(time_s=[0,.01],origin_x_mm=[0,.3],world_mm=[[0,0,0],[2.3,0,0]],
                  display_mm=[[0,0,0],[2.,0,0]],world_quat_xyzw=[[0,0,0,1]]*2,spray_on=[True]*2)
        def compute(ctx,robot,job,root,event,progress,*,capture):
            self.assertFalse(ctx["atxx_descending"])
            return {},capture(dict(trajectory=path))
        work={"flange":({1},{}),"hole":({2},{})}
        with TemporaryDirectory() as tmp, patch.object(auto.station,"_inputs",(ctx,"r",None,work),create=True), \
             patch.object(auto.station,"_candidate",compute),patch.object(f6_cell,"_event",Event(),create=True), \
             patch.object(auto.checks,"candidate",return_value={"key":"ok"}) as replay:
            root=Path(tmp)
            self.assertIsNone(auto.original("a","flange",(0,1000),root))
            replay.assert_not_called()
            self.assertEqual(auto.original("b","hole",(0,1000),root)["key"],"ok")
            self.assertEqual(replay.call_args.kwargs["saved_mean"],200.)
            bank={"hole":[],"flange":[],auto.SIDE:[dict(start_mm=800.,end_mm=900.)]}
            stream=auto.batches(root,bank,{},0,1000,30,100,np.ones(6)*3)
            self.assertEqual(set(next(stream)),set(bank))
            trial=next(stream)
            self.assertAlmostEqual(np.ptp(trial["hole"]),.3)
            self.assertAlmostEqual(np.ptp(trial["flange"]),.6)
            ctx["atxx_files"]={"hole":"original.npz"}
            with patch.object(auto.atxx_saved,"read_path",return_value=path), \
                    patch.object(auto.station,"_candidate",side_effect=AssertionError("F6 repeated")):
                self.assertIsNone(auto.original("loaded","hole",(0,1000),root))
                np.testing.assert_allclose(auto.source(root,"hole")["display_mm"],path["display_mm"])
            path["spray_on"][0]=False
            ctx["atxx_files"]={}
            with self.assertRaisesRegex(ValueError,"continuous"):
                auto.original("c","hole",(0,1000),root)

    def test_three_groups_use_independent_f6_then_reposition(self):
        from test_atxx import item
        jobs=[]
        class Pool:
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def submit(self,solver,key,kind,bounds,root):
                jobs.append((solver,kind))
                result=Future()
                if solver is auto.original:
                    np.savez(root/(kind+".seed.npz"),time_s=[0.,1.],display_mm=[[0,0,0],[100,0,0]])
                    result.set_result(item(kind,800,830) if kind!= "flange" else None)
                elif solver is auto.relocated:
                    result.set_result(item(kind,*bounds))
                else:
                    raise AssertionError("unnecessary complete F6 retry")
                return result
        model=dict(joints=list("abcdef"),limits={j:dict(max_velocity=3.) for j in "abcdef"})
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        ctx=dict(vertical_config=(motion,100.,200.))
        work={k:({i},{}) for i,k in enumerate(["flange","hole","visible_side"])}
        with TemporaryDirectory() as tmp, patch.object(atxx,"ProcessPoolExecutor",Pool), \
                patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.aubo_preview.load_model",return_value=(model,None)), \
                patch.object(atxx.station,"tasks",return_value=work), \
                patch.object(atxx.station,"validate",return_value=({},{})) as validate, \
                patch.object(atxx.checks,"package"),patch.object(atxx.checks,"replay"), \
                patch.object(atxx,"dashboard"):
            _,plan,_,_=atxx.generate(ctx,"robot1",None,tmp,Event(),lambda line:None)
            validate.assert_called_once()
            self.assertEqual([c["method"] for c in plan],["hole","flange","visible_side"])
            self.assertEqual([j[0] for j in jobs],[auto.original]*3+[auto.relocated]*2)

    def test_preflight_rejects_no_solution(self):
        src=dict(origin_x_mm=np.arange(3),time_s=np.arange(3)*.01,display_mm=np.eye(3),
                 world_quat_xyzw=np.tile([0.,0.,0.,1.],(3,1)))
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=20.)
        with patch("Trajectory_Search.ranked",return_value=[]):
            with self.assertRaisesRegex(ValueError,"analytic IK"):
                auto.preflight(src,(200.,200.4),np.eye(4),np.eye(4),motion,None,None,
                               lambda:None,redistribute=True)


    def test_reuse_first_wave_in_every_three_group_order(self):
        from itertools import permutations
        from test_atxx import item
        class Pool:
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def submit(self,solver,key,kind,bounds,root):
                if solver is not auto.original:
                    raise AssertionError("Compatible stored candidates were recomputed")
                start=100.+200.*order.index(kind)
                result=Future()
                result.set_result(item(kind,start,start+50.))
                return result
        model=dict(joints=list("abcdef"),limits={j:dict(max_velocity=3.) for j in "abcdef"})
        motion=dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        ctx=dict(vertical_config=(motion,100.,200.))
        work={k:({i},{}) for i,k in enumerate(["flange","hole","visible_side"])}
        for order in permutations(work):
            with self.subTest(order=order), TemporaryDirectory() as tmp, \
                 patch.object(atxx,"ProcessPoolExecutor",Pool), \
                 patch("core.aubo_motion.enabled",return_value=True), \
                 patch("core.aubo_preview.load_model",return_value=(model,None)), \
                 patch.object(atxx.station,"tasks",return_value=work), \
                 patch.object(atxx.station,"validate",return_value=({},{})) as validate, \
                 patch.object(atxx.checks,"package"),patch.object(atxx.checks,"replay") as replay, \
                 patch.object(atxx,"dashboard"):
                _,plan,_,_=atxx.generate(ctx,"robot1",None,tmp,Event(),lambda line:None)
                validate.assert_called_once()
                replay.assert_called_once()
                self.assertEqual(tuple(c["method"] for c in plan),order)


class Batch(TestCase):
    def test_all_points_and_early_rejection(self):
        samples=np.arange(277)/100.
        for paint in (False,True):
            plan=dict(paint=paint,spline=lambda t:np.tile(t[:,None],(1,6)))
            def run(fn):
                return _checked(plan,1.,.6,.03,fn,lambda:None,lambda n:None,lambda s:None,
                                "phase",samples=samples)
            serial=[];actual=[];refs=[]
            run(lambda x,q:serial.append([x,*q]) is None)
            def collision(x,q):
                self.fail()
            def check(points):
                actual.extend([[x,*q] for x,q in points])
                def service(q,offset):
                    np.testing.assert_allclose(offset[:,0],(q[:,0]-q[0,0])*.03,atol=1e-12)
                    return np.ones(len(q),int),min(4,len(q))
                return check_at4(points,[1,0,0],service,lambda x,q:refs.append(x) is None,
                                 lambda:None,stage="AT5")
            with patch.dict("os.environ",AUBO_AT5_COMPARE="0"):
                collision.batch=check
                np.testing.assert_array_equal(run(collision),samples)
                np.testing.assert_array_equal(actual,serial)
                self.assertEqual(len(refs),6)
            collision.batch=lambda pts:[1]*13+[0]+[1]*(len(pts)-14)
            with self.assertRaisesRegex(PlanRejected,"collision"):
                run(collision)
            collision.batch=lambda pts:[1]
            with self.assertRaisesRegex(RuntimeError,"Malformed"):
                run(collision)

    def test_bad_batch_cannot_fall_back_silently(self):
        points=[(.2,np.zeros(6)),(.3,np.ones(6))]
        with self.assertRaisesRegex(RuntimeError,"AT5 batch/serial"):
            check_at4(points,[1,0,0],lambda q,x:([1,0],2),lambda x,q:True,lambda:None,stage="AT5")
