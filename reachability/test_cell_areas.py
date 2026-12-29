import unittest
from threading import Event
from unittest.mock import patch
import numpy as np

from core.aubo_workplace import STATIONS, signature
from core.cell_areas import allocate, compare
from core.f6_regions import Regions, merge


class CellAreas(unittest.TestCase):
    def test_groups_and_balance(self):
        masks = np.ones((3, 5), bool)
        masks[1:, 0] = False
        owners, loads = allocate([1,2,3,4,5], [4,3,4,3,2], masks, [(2,1),(5,2)])
        np.testing.assert_array_equal(owners, [0,0,1,2,0])
        np.testing.assert_allclose(loads, [9,4,3])

    def test_partial_disjoint_and_missing(self):
        masks = np.array([[1,0,0,1],[0,1,0,0],[0,0,0,0]], bool)
        owners, loads = allocate([1,1,2,3], [4,2,1,5], masks, [])
        np.testing.assert_array_equal(owners, [-1,-1,-1,0])
        np.testing.assert_allclose(loads, [5,0,0])
        with self.assertRaises(ValueError):
            merge([dict(passed=np.array([True]), face_ids=[0,1])])

    def test_opening_percent_uses_assessed_area(self):
        r = dict(face_ids=np.array([0,0]), points_mm=np.array([[0,0,0],[1,0,0]]),
                 weights_mm2=np.array([80.,20.]), normals=np.array([[0.,0.,1.]]*2))
        reg = Regions("large_opening", r, np.array([True,False]), np.eye(3),
                      np.array([[0,1,2]]), [100], dict(spray_cone_angle_deg=30))
        reg.selection = dict(original_mm2=10.)
        report = reg.summary(dict(at4=dict(region_hits=np.ones(2,bool))))
        self.assertEqual(report["paintability_percent"], 80)
        self.assertEqual(report["remaining_mm2"], 20)
        self.assertEqual(report["original_mm2"], 10)

    def test_scan_union_and_provenance(self):
        bases = {s:np.eye(4) for s in STATIONS}
        for i,s in enumerate(STATIONS):
            bases[s][0,3] = i+.5
        ctx = dict(vertices=np.eye(3), faces=np.array([[0,1,2]]), product=np.eye(4))
        config = dict(allowed=[True], labels=[1], selected={1}, links=[],
                      motion=dict(workspace_x_min_m=0, workspace_x_max_m=3, workspace_conveyor_speed_mm_s=10))
        stale = False
        def scan(ctx, data, xs, event, progress):
            name = data["robot_name"]
            result = []
            for i,x in enumerate(xs):
                pose = ctx["product"].copy()
                pose[0,3] = x/1000
                hits = np.array([name=="robot1" and i==1,name!="robot3",False])
                report = dict(product=pose, passed=hits, robot_name=name, executable=False,
                    robot_base=bases[name], workplace_sha256=signature(name,bases[name],bases),
                    model_sha256="stale" if stale and name=="robot3" else "model",
                    face_ids=np.zeros(3,int), patch_ids=np.ones(3,int), points_mm=np.eye(3),
                    normals=np.eye(3), weights_mm2=np.array([5.,3.,2.]), selected_area_mm2=10.,
                    standoff_mm=100, joint_names=list("abcdef"))
                result.append((pose,None,None,report))
            return result
        with patch("core.cell_areas.saved_bases",return_value=bases), patch("core.cell_areas.inspect_positions",scan):
            event = Event()
            def run():
                return compare(ctx,config,0,event,lambda _:None)[3]
            r = run()
            self.assertFalse(r["executable"])
            self.assertEqual((r["union_mm2"], r["overlap_mm2"], r["missing_mm2"]), (8,3,2))
            self.assertEqual(r["pending_mm2"],10)
            stale = True
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                run()
            event.set()
            with self.assertRaises(RuntimeError):
                run()

    def test_clock_never_clips_a_track(self):
        from core.aubo_cell_collision import synchronized_samples
        from core.aubo_replay import Track, PaintGroup
        times = np.array([0.,.1])
        group = PaintGroup("A", times, times, np.zeros((2,6)))
        track = Track("robot1", None, (group,), 1.)
        poses = {s: np.zeros(6) for s in STATIONS}
        for name, origin, duration, speed in (("robot2",0.,.1,1.), ("robot1",0.,.09,1.),
                                               ("robot1",.01,.1,1.), ("robot1",0.,.1,2.)):
            with self.assertRaises(ValueError):
                list(synchronized_samples({name:track}, poses, origin, duration, speed))
        poses["robot2"][1] = np.nan
        with self.assertRaises(ValueError):
            list(synchronized_samples({"robot1":track}, poses, 0., .1, 1.))

    def test_split_preview_only_assigns_passing_samples(self):
        from core.cell_areas import split_preview
        passed = np.array([[1,0,0,1,1],[0,1,0,1,1],[0,0,0,0,0]],bool)
        w = np.array([4.,3.,9.,2.,1.])
        labels = np.ones(5,int)
        owner, loads = allocate(labels,w,passed,[])
        draft, area = split_preview(labels,w,passed,owner,loads)
        np.testing.assert_array_equal(owner, [-1]*5)
        np.testing.assert_array_equal(draft,[0,1,-1,1,1])
        np.testing.assert_array_equal(area, [4.,6.,0.])
