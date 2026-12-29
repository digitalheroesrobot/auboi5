"""Offline station scheduling tests. No controller or ROS."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from core import f6_station as station
from core.f6_regions import GROUP
from core.trajectory_4 import AT4_WAYPOINT_COLUMNS


def simulated(ctx, robot, mask, kind, selected, views, event, progress):
    motion = ctx["vertical_config"][0]
    lo,hi = [motion["workspace_x_"+k+"_m"] for k in ("min","max")]
    # All four full-window jobs collide. Restricted windows force re-planning.
    x = round((lo+hi)/2, 6)
    xs = [x,round(x+.03,6)]
    gid = GROUP[kind]
    csv = ",".join(AT4_WAYPOINT_COLUMNS)+"\n"
    for t,pos in enumerate(xs):
        csv += f"{t},{pos},0,0,0,0,0,0,1,{gid}\n"
    group = dict(robot_name=robot, group_id=gid, time_s=[0,1], world_x_m=xs,
                 joints=[[0.]*6]*2, velocity=.1, joint_names=list("abcdef"),
                 validation_scope="PAINT_ONLY_SIMULATION", executable=False, execution_preflight_required=True)
    phase = dict(context="test", verified_mm2=1., robot=robot, method=kind, conveyor=30.,
                 model="m", signature="s", target_patches=sorted(selected), requested=100.,
                 passed=np.array([True]), remaining_mm2=0.)
    return dict(phase2=phase,at4=dict(region_display=dict(time_s=[0,1],origin_x_mm=np.array(xs)*1000),
                region_hits=np.array([True]),_export_payload=(csv.encode(),json.dumps([group]).encode(),b"")))


def compute(*args):
    from core.f6_station import _compute
    with patch("core.f6_cell.analyse_method",simulated):
        return _compute(*args)


class StationTest(TestCase):
    def setUp(self):
        self.ctx = dict(vertical_config=(dict(workspace_conveyor_speed_mm_s=30.,
            workspace_x_min_m=-.6,workspace_x_max_m=.6),100.,300.),
            vertices=np.eye(3),faces=np.tile([0,1,2],(4,1)),product=np.eye(4),
            bases={"robot1":np.eye(4)},labels=np.arange(4),
            methods={"0":"hole","1":"hole","2":"visible_side","3":"flange"},plan=None)
        self.mask = np.ones(4,bool)

    def test_group_and_cancel(self):
        work = station.tasks(self.ctx,"robot1",self.mask,lambda:None)
        self.assertEqual(work["hole"][0],{0,1})
        self.assertEqual(set(work["hole"][1]),{0,1})
        event = Event()
        event.set()
        with self.assertRaisesRegex(RuntimeError,"cancelled"):
            station.generate(self.ctx,"robot1",self.mask,None,event,print)

    def test_incomplete(self):
        data = simulated(self.ctx,"robot1",None,"hole",{0,1},None,None,None)
        data["at4"]["region_hits"][0] = False
        with self.assertRaisesRegex(ValueError,"coverage"):
            station.complete(data,{0,1},"robot1","hole")

    def test_opening_owns_the_shell_once(self):
        from test_cavity_selection import pocket
        v,f,labels = pocket()
        self.ctx.update(vertices=v,faces=f,labels=labels,
            methods={str(i):"visible_side" if i<10 else "large_opening" for i in range(11)})
        self.ctx["bases"]["robot1"][2,3] = 1.
        work = station.tasks(self.ctx,"robot1",np.ones(len(f),bool),lambda:None)
        self.assertEqual(set(work),{"large_opening"})

    def test_repair_only_missing_method(self):
        bank = dict(hole=[],flange=[dict(key="f",start_mm=1,end_mm=4)])
        repair = next(station.windows(bank,0,12))
        self.assertEqual(set(repair),{"hole"})
        self.assertGreater(repair["hole"][0],4)

    def test_one_method_needs_no_transfer(self):
        with TemporaryDirectory() as tmp, patch.object(station,"_compute",compute), \
             patch("core.aubo_motion.export_identity",return_value=(list("abcdef"),None)), \
             patch("core.trajectory_5.run_at5") as check:
            folder, plan = station.generate(self.ctx,"robot1",self.ctx["labels"]<2,tmp,Event(),lambda _:None)
            self.assertEqual(plan[0]["patches"],[0,1])
            self.assertFalse(check.called)
            with np.load(folder/"robot1.npz",allow_pickle=False) as z:
                self.assertFalse(z["transfer_checked"])

    def test_overlap_and_touch(self):
        for start in (1,2):
            bank = dict(a=[dict(start_mm=0,end_mm=2)],b=[dict(start_mm=start,end_mm=3)])
            self.assertFalse(station.schedules(bank,set()))

    def test_retry_and_export(self):
        work = {kind:({i},{}) for i,kind in enumerate(GROUP)}
        success = dict(painting_live_limit_failures=[],transfer_live_limit_failures=[],
                       joints=b"[]",csv=b"test")
        with TemporaryDirectory() as tmp, patch.object(station,"tasks",return_value=work), \
             patch.object(station,"_compute",compute), \
             patch("core.aubo_motion.export_identity",return_value=(list("abcdef"),None)), \
             patch("core.trajectory_5.run_at5",side_effect=[ValueError("gap"),success]) as check:
            folder, records = station.generate(self.ctx,"robot1",self.mask,tmp,Event(),lambda _:None)
            self.assertEqual(check.call_count,2)
            self.assertEqual(len(records),4)
            self.assertEqual(len(list(folder.iterdir())),3)
            with np.load(folder/"robot1.npz",allow_pickle=False) as z:
                self.assertTrue(np.all(np.diff(z["time_s"])>0))
                self.assertEqual(set(z["group_id"]),{1,2,3,4})
                self.assertTrue(z["transfer_checked"])
                self.assertIn("gap",str(z["failures_json"]))
                self.assertEqual(z["output_csv"].tobytes(),(folder/"robot1.csv").read_bytes())
                self.assertNotIn(b"spray_on",z["output_csv"].tobytes())

    def test_no_partial_publication(self):
        with TemporaryDirectory() as tmp, patch.object(station,"_compute",compute), \
             patch("core.aubo_motion.export_identity",return_value=(list("abcdef"),None)), \
             patch("core.trajectory_5.run_at5",side_effect=ValueError("transfer failed")):
            with self.assertRaisesRegex(ValueError,"No export"):
                station.generate(self.ctx,"robot1",self.mask,tmp,Event(),lambda _:None)
            self.assertFalse(list(Path(tmp).iterdir()))
