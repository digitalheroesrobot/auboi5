"""ATXX offline scheduling regression tests, X in mm."""
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from core import atxx


def item(kind, start, end, quality=1.):
    return dict(method=kind, robot="robot1", speed=30., seconds=(end-start)/30., start_mm=start, end_mm=end,
                q=np.zeros((2,6)), coverage={"1":quality}, payload_id=f"{kind}-{start}")


class ATXX(TestCase):
    def test_nested_windows_both_orders(self):
        bank = dict(flange=[item("flange",829.6,886.4)], hole=[item("hole",812.2,978.2)])
        def options():
            return atxx.schedules(bank,30.,np.ones(6),set())
        self.assertFalse(options())
        bank["hole"].extend([item("hole",600.,766.),item("hole",920.,1086.)])
        self.assertEqual({p[0]["method"] for _,p in options()}, {"hole","flange"})
        bank["visible_side"] = [item("visible_side",1100.,1150.)]
        self.assertTrue(all(len(p)==3 and p[-1]["method"]=="visible_side" for _,p in options()))

    def test_joint_lower_bound_and_overlap(self):
        a = item("hole",0,30)
        b = item("flange",31,45)
        b["q"][0,0] = .2
        bank = dict(hole=[a], flange=[b,item("flange",30,50)])
        self.assertFalse(atxx.schedules(bank,30.,np.ones(6),set()))

    def test_quality_and_fallback(self):
        bank = dict(hole=[item("hole",0,10)], flange=[item("flange",15,30,.98),item("flange",40,55)])
        options = atxx.schedules(bank,30.,np.ones(6),set())
        self.assertEqual(options[0][1][-1]["start_mm"],40)
        tried = {options[0][0][-1]}
        self.assertEqual(atxx.schedules(bank,30.,np.ones(6),tried),options[1:])

    def test_repair_windows(self):
        bank = dict(hole=[item("hole",400,500)],flange=[item("flange",450,600)])
        windows = list(atxx.windows(bank,0,1000))
        self.assertTrue(any(b["flange"][0]>500 for b in windows if "flange" in b))
        self.assertTrue(any(b["flange"][1]<400 for b in windows if "flange" in b))

    def test_dashboard_clock(self):
        groups = [SimpleNamespace(name=str(i), paint=i!=1, world_x=np.array(x),
                    target_xyz=np.zeros((len(x),3)), target_quat=np.tile([0.,0.,0.,1.],(len(x),1))) for i,x in enumerate(([0,.03],[.045],[.06,.09]))]
        ctx = dict(bases={"robot1":np.eye(4)},product=np.eye(4),vertices=np.eye(3),
                   faces=np.array([[0,1,2]]),labels=np.array([1]))
        ctx["bases"]["robot1"][:3,:3]=np.array([[0,0,1],[0,1,0],[-1,0,0]])
        data = atxx.dashboard(ctx,SimpleNamespace(groups=groups),[item("hole",0,30),item("flange",60,90)])
        from ui.flange_result_dashboard import quaternion_z_axes
        axes=quaternion_z_axes(data["trajectory"]["world_quat_xyzw"])
        np.testing.assert_allclose(axes,np.tile([1.,0.,0.],(5,1)),atol=1e-12)
        np.testing.assert_allclose(data["trajectory"]["time_s"],[0,1,1.5,2,3])
        self.assertEqual(data["trajectory"]["paint"].tolist(),[True,True,False,True,True])

    def test_at5_rejection_retries_before_publish(self):
        class Pool:
            def __init__(self,*args,**kwargs): pass
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def submit(self,fn,key,kind,bounds,root):
                start = 400 if key.endswith("_0") else 0
                future = Future()
                future.set_result(item(kind,start,start+50))
                return future
        model = dict(joints=list("abcdef"),limits={j:dict(max_velocity=1.) for j in "abcdef"})
        motion = dict(workspace_x_min_m=0.,workspace_x_max_m=1.,workspace_conveyor_speed_mm_s=30.)
        ctx = dict(vertical_config=(motion,100.,200.))
        work = dict(flange=({1},{}),hole=({2},{}))
        def package(*args):
            for suffix in (".csv",".csv.joints.json",".npz"):
                (args[-1]/("robot1"+suffix)).touch()
        with TemporaryDirectory() as tmp, patch.object(atxx,"ProcessPoolExecutor",Pool), \
                patch("core.aubo_motion.enabled",return_value=True), \
                patch("core.aubo_preview.load_model",return_value=(model,None)), \
                patch.object(atxx.station,"tasks",return_value=work), \
                patch.object(atxx.station,"_progress_event"), \
                patch.object(atxx.station,"validate",side_effect=[ValueError("AT5"),({}, {})]) as validate, \
                patch.object(atxx.checks,"package",side_effect=package), \
                patch.object(atxx.checks,"replay"), patch.object(atxx,"dashboard"):
            folder, plan, _, _ = atxx.generate(ctx,"robot1",None,tmp,Event(),lambda line:None)
            self.assertEqual(validate.call_count,2)
            self.assertEqual(list(Path(tmp).iterdir()),[folder])
            self.assertEqual(len(list(folder.iterdir())),3)
            self.assertLess(plan[0]["end_mm"],plan[1]["start_mm"])

    def test_final_directory_for_each_station(self):
        with patch.object(atxx, "__file__", "/home/ubuntu/aubo_ros_ws/aubo-painting-robot/core/atxx.py"):
            for robot in ("robot1","robot2","robot3"):
                self.assertEqual(atxx.final_directory(robot),
                    Path("/home/ubuntu/aubo_ros_ws/aubo-painting-robot/trajectories") / robot / "final")
            with self.assertRaises(ValueError):
                atxx.final_directory("../robot1")

    def test_final_set_keeps_matching_stems_and_prior_files(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            staged=dest/"staged"
            staged.mkdir()
            suffixes=(".csv",".csv.joints.json",".npz")
            for suffix in suffixes:
                (staged/("robot1"+suffix)).write_text(suffix)
            self.assertEqual(atxx._publish_final(staged,dest,"robot1"),"robot1")
            (dest/"robot1_1.npz").write_text("prior")
            self.assertEqual(atxx._publish_final(staged,dest,"robot1"),"robot1_2")
            self.assertEqual((dest/"robot1_1.npz").read_text(),"prior")
            for stem in ("robot1","robot1_2"):
                for suffix in suffixes:
                    self.assertEqual((dest/(stem+suffix)).read_text(),suffix)

    def test_incomplete_set_is_not_published(self):
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            staged=dest/"staged"
            staged.mkdir()
            (staged/"robot2.npz").touch()
            with self.assertRaises(FileNotFoundError):
                atxx._publish_final(staged,dest,"robot2")
            self.assertEqual(list(dest.iterdir()),[staged])
