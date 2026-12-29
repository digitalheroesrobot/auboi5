import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import time
import unittest
from unittest.mock import patch
import numpy as np

from core.f6_cell import distribute, generate, station, STATIONS, GROUP
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS


def simulated(ctx, robot, mask, kind, selected, views, event, progress):
    gid = GROUP[kind]
    x = .1 if kind == "hole" or ctx.get("overlap") else .2
    xs = [x, x+.03]
    csv = ",".join(AT4_WAYPOINT_COLUMNS)+"\n"
    for t, pos in enumerate(xs):
        csv += f"{t},{pos},0,0,0,0,0,0,1,{gid}\n"
    group = dict(robot_name=robot, group_id=gid, time_s=[0,1], world_x_m=xs,
                 joints=[[float(robot[-1])]*6]*2, velocity=.1, joint_names=list("abcdef"),
                 validation_scope="PAINT_ONLY_SIMULATION", executable=False, execution_preflight_required=True)
    clock = dict(time_s=[0,1], origin_x_mm=np.array(xs)*1000, conveyor_mm_s=30.,
                  robot=robot, method=kind, patches=sorted(map(int,selected)), group_id=gid)
    return dict(at4=dict(track_clock=clock,
                _export_payload=(csv.encode(),json.dumps([group]).encode(),b"")))


def fixture(ctx, robot, job, folder, event, progress):
    # Barrier proves that all stations run concurrently even on a single CPU.
    (folder / robot).write_text(str(os.getpid()))
    limit = time.monotonic()+15
    while not all((folder / r).exists() for r in STATIONS):
        if time.monotonic()>limit:
            raise RuntimeError("workers did not overlap")
        time.sleep(.01)
    from core.aubo_motion import planning_scene
    with planning_scene(event):
        marker = folder / "scene"
        marker.touch(exist_ok=False)
        time.sleep(.04)
        marker.unlink()
    with patch("core.f6_cell.analyse_method",simulated), \
         patch("core.aubo_motion.export_identity",return_value=(list("abcdef"),None)):
        return station(ctx,robot,job,folder,event,progress)


class CellTest(unittest.TestCase):
    def setUp(self):
        self.ctx = dict(vertical_config=({"workspace_conveyor_speed_mm_s":30.},100.,300.),
                        vertices=np.eye(3),faces=[[0,1,2]],product=np.eye(4),
                        bases={r:np.eye(4) for r in STATIONS})
        self.jobs = distribute(np.array([1,2,3,4]),np.ones(4,bool),
            {1:"robot1",2:("robot2","robot3"),3:STATIONS,4:"robot1"},
            [("flange",{3},{}),("hole",{1,2},{"hole_views":{1:"a",2:"b"}}),
             ("hole",{4},{"hole_views":{4:"c"}})])

    def test_parallel_export(self):
        self.assertEqual(self.jobs["robot1"][1]["hole"],({1,4},{1:"a",4:"c"}))
        self.assertEqual(self.jobs["robot2"][1]["hole"],({2},{2:"b"}))
        with TemporaryDirectory() as tmp:
            folder, records = generate(self.ctx,self.jobs,tmp,Event(),lambda _:None,worker=fixture)
            self.assertEqual(len({(folder/r).read_text() for r in STATIONS}),3)
            self.assertEqual(len(records),6)
            for robot in STATIONS:
                groups=json.loads((folder/(robot+".csv.joints.json")).read_bytes())
                self.assertEqual(len((folder/(robot+".csv")).read_text().splitlines()),5)
                with np.load(folder/(robot+".npz"),allow_pickle=False) as z:
                    np.testing.assert_equal(z["group_id"],[2,2,1,1])
                    np.testing.assert_equal(z["joints_rad"],np.full((4,6),int(robot[-1])))
                    np.testing.assert_equal(z["time_s"],np.concatenate([g["time_s"] for g in groups]))

    def test_overlap_publishes_nothing(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError,"Overlapping"):
                generate(dict(self.ctx,overlap=True),self.jobs,tmp,Event(),lambda _:None,worker=fixture)
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_existing_f6_dispatch(self):
        from core import f6_cell, hole_auto, flange_auto, big_hole, side_scope
        ctx = dict(self.ctx, labels=np.array([1]), profile={}, spacing=5., plan={"patches":[1]})
        for kind, module in [("flange", flange_auto), ("hole", hole_auto),
                             ("large_opening", big_hole), ("visible_side", side_scope)]:
            with self.subTest(kind=kind), patch.object(f6_cell,"run_method") as run:
                f6_cell.analyse_method(ctx,"robot2",np.ones(1,bool),kind,{1},{},Event(),print)
                args, kw = run.call_args
                self.assertEqual(args[0],kind)
                self.assertEqual(args[1],{1})
                self.assertIs(getattr(args[2],"func",args[2]),module.analyse)
                self.assertEqual(args[8],{1:kind})
                self.assertNotIn("cell_plan",kw)
                self.assertIs(kw["robot_base"],ctx["bases"]["robot2"])

    def test_cancel_does_not_publish(self):
        with TemporaryDirectory() as tmp:
            cancel = Event()
            cancel.set()
            with self.assertRaisesRegex(RuntimeError,"cancelled"):
                generate(self.ctx,self.jobs,tmp,cancel,print,worker=fixture)
            self.assertEqual(list(Path(tmp).iterdir()),[])
