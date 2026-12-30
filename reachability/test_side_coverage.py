"""Side selection, validation and cross-robot accounting regressions."""
from io import BytesIO
import unittest

import numpy as np

from core.side_coverage import accepted, combine, inspection_masks
from core.side_cycle import rank
from core.side_passage import budget
from core.side_scope import automatic_report


class SideCoverage(unittest.TestCase):
    def test_original_area_at_stage_two(self):
        for covered, passed in [(6990, False), (7000, True), (8999, True), (9000, True)]:
            with self.subTest(covered=covered):
                multi = dict(owner=np.array([0, -1, -1]), excluded=np.array([False, True, False]),
                             settings=[dict(reverse=False, spray=[0,-1,0], area_mm2=covered)])
                report = automatic_report(multi, np.array([covered, 500, 9500-covered]))
                self.assertEqual(report["area"], 10000)
                self.assertEqual(report["percent"], covered/100)
                self.assertEqual(report["passed"], passed)
                self.assertEqual(accepted(report["percent"]), passed)

    def test_partial_set_cover(self):
        rows = [dict(index=i, seconds=1.) for i in range(2)]
        result = budget(rows, [np.array([0,1]), np.array([1,2])],
                        np.array([[0.,5.],[0.,5.]]), np.array([30.,20.,20.,30.]),
                        100., 10., lambda: None)
        self.assertEqual(result["percent"], 70.)
        self.assertEqual(result["mask"].tolist(), [True,True,True,False])

    def test_timed_preference(self):
        self.assertGreater(rank(90.,10.,[]), rank(89.99,1.,[]))
        self.assertGreater(rank(89.99,10.,[]), rank(70.,1.,[]))

    def test_validated_partial_survives_failed_replay(self):
        from core.side_scope import validation_rank
        def score(percent, passed=True):
            report = dict(passed=passed, stages={"6-9":passed}, scene="CLEAR")
            if passed:
                report["_at4"] = object()
            return validation_rank(dict(percent=percent), dict(met=True), report)
        self.assertEqual(max(score(70), score(85), score(95, False)), score(85))
        self.assertGreater(score(90), score(89.99))
        self.assertFalse(score(69.9)[0])

    def test_replay_weights_whole_selection(self):
        from threading import Event
        from unittest.mock import patch
        from core import integrated_f6
        ctx = dict(vertices=None, faces=None, profile=dict(spray_cone_angle_deg=60),
                   labels=np.array([1,2]))
        weights = np.array([700.,300.])
        geometry = dict(cad=None, visible_side=(None,np.arange(2),weights,None,None))
        def replay():
            return integrated_f6.coverage(ctx, None, "visible_side", [1,2],
                                          np.zeros((1,3)), [[0,0,0,1]], Event())
        with patch.object(integrated_f6, "geometry", geometry, create=True), \
                patch("core.fast_paint_coverage.cone_hit_indices", return_value=[0]), \
                patch("core.compute_backend.get_backend", return_value=None):
            self.assertEqual(replay(), {"1":1., "2":0.})
            weights[:] = [699.,301.]
            with self.assertRaisesRegex(ValueError, "below|minimum"):
                replay()

    def test_transfer_fallbacks(self):
        from core import atxx, integrated_f6
        def candidate(percent, faces):
            return dict(payload_id=str(percent), method="visible_side", coverage=faces,
                        side_coverage_percent=percent, start_mm=0., end_mm=percent)
        bank = {"visible_side": [candidate(80, {"a":.8, "b":.8}),
                                 candidate(90, {"a":1., "b":.6}),
                                 candidate(85, {"a":.9, "b":.7})]}
        for plans in (integrated_f6.ranked(bank,10.,np.ones(6),set(),{}),
                      atxx.schedules(bank,10.,np.ones(6),set())):
            self.assertEqual([p[0]["side_coverage_percent"] for _,p in plans], [90,85,80])

    def record(self, hits, rear, passed=True):
        w = np.array([60.,10.,10.,15.,5.])
        data = dict(weights_mm2=w, auto=dict(excluded=np.array(rear,bool)),
                    cycle=dict(mask=np.array(hits,bool)),
                    six={"passed":passed, "stages":{"6-9":passed}})
        return dict(vertices_mm=np.eye(3), faces=np.array([[0,1,2]]),
                    face_ids=np.zeros(5,int), points_mm=np.arange(15).reshape(5,3),
                    weights_mm2=w, **inspection_masks(data))

    def test_saved_union(self):
        a = self.record([1,1,0,0,0], [0,0,1,0,1])
        b = self.record([1,0,1,0,0], [0,0,0,0,1])
        self.assertEqual(a["unresolved"].tolist(), [False,False,False,True,False])
        self.assertEqual(a["remaining"].tolist(), [False,False,True,True,True])
        stream = BytesIO()
        np.savez_compressed(stream, **a)
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as saved:
            result = combine([saved,b,a])
        self.assertEqual(result["percent"], 80.)
        self.assertEqual(np.flatnonzero(result["rear_excluded"]).tolist(), [4])
        self.assertEqual(np.flatnonzero(result["unresolved"]).tolist(), [3])
        b["points_mm"][0,0] += 1
        with self.assertRaises(ValueError):
            combine([a,b])

    def test_failed_validation_earns_no_credit(self):
        failed = self.record([1,1,1,1,0], [0,0,0,0,1], False)
        self.assertEqual(failed["percent"], 0.)
        self.assertEqual(failed["timed_hits"].sum(), 4)
        self.assertTrue(failed["remaining"].all())
        with self.assertRaises(ValueError):
            combine([failed])
