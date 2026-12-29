"""ATXX entrance-only paths must never claim closed-wall coverage."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from core import atxx, atxx_auto, f6_station
from core.cavity_selection import IncompleteShell


class OpenOrbit(TestCase):
    def setUp(self):
        square = np.array([[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]])
        vertices = np.vstack([square*80, square*50, square*50 + [0, 0, 40]])
        faces = []
        for start in (0, 4):
            for i in range(start, start+4):
                j = start + (i+1) % 4
                faces.extend([[i, j, j+4], [i, j+4, i+4]])
        faces.extend([[8, 9, 10], [8, 10, 11]])
        self.ctx = dict(vertices=vertices, faces=np.array(faces), product=np.eye(4),
                        labels=np.repeat([27, 28], [8, 10]),
                        methods={"27":"large_opening", "28":"visible_side"}, bases={},
                        opening_views={27:dict(direction=np.array([0., 0., 1.]))})
        for i in (1, 2, 3):
            base = np.eye(4)
            base[2, 3] = -.5 if i == 1 else .5
            self.ctx["bases"][f"robot{i}"] = base

    def tasks(self, robot="robot1", *, approved=False, orbit=True):
        mask = self.ctx["labels"] == 27
        return f6_station.tasks(self.ctx, robot, mask | approved, lambda: None,
                                allow_open_orbit=orbit)

    def test_unpaired_rim_all_stations(self):
        for k in ("faces", "labels"):
            self.ctx[k] = self.ctx[k][:8]
        with self.assertRaises(IncompleteShell):
            self.tasks(orbit=False)
        for robot in self.ctx["bases"]:
            selected, view = self.tasks(robot)["large_opening"]
            self.assertEqual(selected, {27})
            self.assertTrue(view["orbit_only"])
            self.assertEqual(view["shell_rows"].size, 0)
            np.testing.assert_equal(view["direction"], [0., 0., 1.])

    def test_closed_shell_still_requires_ownership(self):
        with self.assertRaisesRegex(ValueError, "unapproved"):
            self.tasks()
        work = self.tasks(approved=True)
        self.assertEqual(set(work), {"large_opening"})
        self.assertEqual(work["large_opening"][1]["shell_rows"].size, 10)

    def test_invalid_rim_is_not_an_orbit(self):
        self.ctx["labels"][2:8] = 28
        with self.assertRaisesRegex(ValueError, "entrance"):
            self.tasks()

    def test_orbit_only_ranking_needs_no_fake_score(self):
        item = dict(method="large_opening", payload_id="orbit", start_mm=1., coverage={})
        self.assertEqual(len(atxx.schedules({"large_opening":[item]}, 30., np.ones(6), set())), 1)

    def test_fixed_opening_keeps_both_other_clocks_clear(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for kind in ("hole", "flange"):
                np.savez(root/(kind+".seed.npz"), time_s=[0., 2.], display_mm=[[0,0,0],[100,0,0]])
            bank = {"large_opening":[dict(start_mm=537., end_mm=666.)]}
            trials = list(atxx_auto.around_opening(root, bank, 0., 1200., 30., 25., np.ones(6)*3))
        self.assertTrue(trials)
        for trial in trials:
            self.assertAlmostEqual(np.ptp(trial["hole"]), 60.)
            self.assertAlmostEqual(np.ptp(trial["flange"]), 120.)
            a, b, c = sorted([*trial.values(), (537., 666.)])
            self.assertTrue(0 <= a[0] < a[1] < b[0] < b[1] < c[0] < c[1] <= 1200)

    def test_overlap_detection_preserves_clear_and_partial_files(self):
        import json
        from core.atxx_saved import opening_conflict
        with TemporaryDirectory() as tmp:
            files = {}
            def save(kind, start, end, **extra):
                files[kind] = Path(tmp)/(kind+".npz")
                np.savez(files[kind], trajectory_json=json.dumps(dict(origin_x_mm=[start,end])), **extra)
            save("hole",329.55,550.29)
            save("flange",418.10,486.84)
            self.assertFalse(opening_conflict(files))
            save("large_opening",537.53,666.36)
            self.assertEqual(opening_conflict(files), "hole / flange, hole / large_opening")
            save("hole",100,418.10)
            self.assertEqual(opening_conflict(files), "hole / flange")
            save("hole",329.55,550.29,atxx_proposed_x_mm=[100.,350.])
            self.assertFalse(opening_conflict(files))

    def test_explicit_fixed_overlap_stops_before_workers(self):
        from threading import Event
        from unittest.mock import patch
        from core import atxx_saved
        files = dict.fromkeys(atxx_saved.OPENING_SET, "unused.npz")
        motion = dict(workspace_x_min_m=0.,workspace_x_max_m=5.1,workspace_conveyor_speed_mm_s=30.)
        ctx = dict(atxx_files=files,atxx_relocate=False,vertical_config=(motion,100.,250.))
        with patch("core.aubo_motion.enabled", return_value=True), \
                patch.object(f6_station, "tasks", return_value=files), \
                patch.object(atxx_saved, "opening_conflict", return_value="hole / flange"), \
                patch.object(atxx, "ProcessPoolExecutor") as pool:
            with self.assertRaisesRegex(ValueError, "Enable automatic repositioning"):
                atxx.generate(ctx, "robot2", None, None, Event(), lambda line: None)
            pool.assert_not_called()
