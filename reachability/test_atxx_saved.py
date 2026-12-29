"""Fixed ATXX inspections and residual scheduling, without a controller."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import numpy as np

from core.atxx import free_windows
from core.atxx_saved import read_path


class FixedWindows(TestCase):
    def test_side_then_hole_then_flange_in_both_gaps(self):
        bank = dict(visible_side=[],hole=[],flange=[])
        batches = free_windows(bank, {"visible_side":"side.npz"}, -50., 5100.)
        self.assertEqual(next(batches), {"visible_side":(-50.,5100.)})
        bank["visible_side"].append(dict(start_mm=937.81,end_mm=1831.2))
        self.assertEqual(next(batches), {"hole":(0.,922.81),"flange":(0.,922.81)})
        bank["flange"].append(dict(method="flange",start_mm=600.,end_mm=800.))
        bank["hole"].append(dict(method="hole",start_mm=500.,end_mm=700.))
        self.assertGreater(next(batches)["flange"][0],700.)
        self.assertLess(next(batches)["flange"][1],500.)
        retried = False
        for batch in batches:
            self.assertNotIn("visible_side",batch)
            for kind,(lo,hi) in batch.items():
                self.assertTrue(0 <= lo < hi <= 937.81)
                if kind=="flange":
                    self.assertTrue(hi<=500 or lo>=700)
                elif hi < 922.81:
                    retried = True
        self.assertTrue(retried)

    def test_fresh_side_then_parallel_probes_if_hole_fails(self):
        bank = dict(visible_side=[],hole=[],flange=[])
        batches = free_windows(bank, {}, 120., 5100.)
        self.assertEqual(next(batches), {"visible_side":(120.,5100.)})
        bank["visible_side"].append(dict(start_mm=930.,end_mm=1700.))
        for batch in batches:
            self.assertEqual(set(batch), {"hole","flange"})
            self.assertEqual(batch["hole"],batch["flange"])
            self.assertTrue(120. <= batch["hole"][0] < batch["hole"][1] <= 930.)

    def test_fixed_flange_after_side_is_rejected(self):
        bank = dict(visible_side=[dict(start_mm=300.,end_mm=500.)],
                    flange=[dict(start_mm=600.,end_mm=700.)])
        with self.assertRaisesRegex(ValueError,"before the side"):
            list(free_windows(bank,bank,0.,1000.))

    def test_locked_groups_cannot_overlap_or_touch(self):
        for start in (9.,10.):
            bank = dict(hole=[dict(start_mm=0.,end_mm=10.)],
                        flange=[dict(start_mm=start,end_mm=20.)])
            with self.assertRaisesRegex(ValueError,"overlap"):
                list(free_windows(bank,bank,0.,100.))

    def test_all_fixed(self):
        bank = dict(hole=[dict(start_mm=0.,end_mm=10.)],
                    flange=[dict(start_mm=20.,end_mm=30.)])
        self.assertEqual(len(list(free_windows(bank,bank,0.,100.))),1)

    def test_wrong_method(self):
        with self.assertRaisesRegex(ValueError,"unselected"):
            list(free_windows({"hole":[]},{"flange":"a.npz"},0.,100.))


class Import(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)/"inspection.npz"
        self.motion = dict(workspace_x_min_m=.1,workspace_x_max_m=.6,
                           workspace_conveyor_speed_mm_s=30.)
        self.ctx = dict(vertices=np.eye(3),faces=np.array([[0,1,2]]),product=np.eye(4),
                        labels=np.array([3]),profile=dict(spray_cone_angle_deg=70.),
                        vertical_config=(self.motion,100.,350.))
        self.raw = dict(met=True,spray_on=[True,True],time_s=[4.,4.01],origin_x_mm=[120.,120.3],
                        world_mm=[[120.,0,0],[121.3,0,0]],display_mm=[[0,0,0],[1,0,0]],
                        world_quat_xyzw=[[0,0,0,1]]*2)
        self.data = dict(vertices_mm=np.eye(3),faces=self.ctx["faces"],product=np.eye(4),
                         six_json=json.dumps(dict(passed=True,stages={"6-9":True})),
                         cycle_json=json.dumps(dict(cone_deg=70.)),face_ids=[0])

    def load(self,kind="visible_side"):
        np.savez(self.path,**self.data,trajectory_json=json.dumps(self.raw))
        return read_path(self.path,kind,self.ctx,np.array([True]),{3})

    def test_inspection_types_and_rebase(self):
        self.data.update(hole_json=json.dumps(dict(holes=[dict(surface_id=3)])),
                         flange_json=json.dumps(dict(selected_surface_ids=[3])))
        for kind in ("visible_side","hole","flange","large_opening"):
            if kind=="large_opening":
                self.data["flange_json"]=json.dumps(dict(open_orbit=True,entrance_label=3))
            path = self.load(kind)
            self.assertAlmostEqual(path["time_s"][0],20/30)
            self.assertAlmostEqual(np.ptp(path["time_s"]),.01)
            self.assertNotIn("six",path)
            self.assertNotIn("joints_rad",path)

    def test_optional_proposed_clock(self):
        self.data.update(flange_json=json.dumps(dict(selected_surface_ids=[3])),
                         atxx_proposed_x_mm=[150.,150.75])
        path = self.load("flange")
        np.testing.assert_allclose(path["origin_x_mm"],[150,150.25,150.5,150.75])
        np.testing.assert_allclose(path["world_mm"][[0,-1],0],[150,151.75])
        self.assertTrue(path["spray_on"].all())
        self.assertFalse(path["executable"])
        for x in ([150,149],[150,601],[150,np.nan],[150]):
            self.data["atxx_proposed_x_mm"] = x
            with self.assertRaises(ValueError):
                self.load("flange")
        self.data["six_json"] = json.dumps(dict(passed=False))
        with self.assertRaisesRegex(ValueError,"successful"):
            self.load("flange")

    def test_changed_speed_and_cad(self):
        self.motion["workspace_conveyor_speed_mm_s"]=40.
        with self.assertRaisesRegex(ValueError,"conveyor"):
            self.load()
        self.ctx["vertices"][0,0]=2
        with self.assertRaisesRegex(ValueError,"CAD"):
            self.load()

    def test_spray_and_selection(self):
        self.raw["spray_on"][1]=False
        with self.assertRaisesRegex(ValueError,"continuous"):
            self.load()
        self.data["face_ids"]=[1]
        with self.assertRaisesRegex(ValueError,"triangles"):
            self.load()

    def test_preview_runs_side_f6_without_importing_joints(self):
        from core.atxx_saved import prepare_side
        from core.f6_cell import analyse_method
        np.savez(self.path,product=np.eye(4),preview_only=True,passed=False,
                 side_stroke_proposal_v1=json.dumps(dict(schedule=[dict(index=1)])),
                 joints_rad=np.full((2,6),999.))
        files=dict(visible_side=str(self.path),hole="h.npz",flange="f.npz")
        ctx=dict(self.ctx,atxx_files=files,bases={"robot1":np.eye(4)})
        mask=np.array([True])
        result=prepare_side(ctx,mask,{"visible_side":({3},{})},lambda _:None)
        self.assertEqual(result["atxx_files"],dict(hole="h.npz",flange="f.npz"))
        self.assertEqual(len(files),3)
        with patch("core.side_scope.analyse",return_value="fresh") as solve:
            self.assertEqual(analyse_method(result,"robot1",mask,"visible_side",{3},{},None,print),"fresh")
            self.assertEqual(solve.call_args.kwargs["side_seed"],str(self.path))
            self.assertNotIn("joints_rad",solve.call_args.kwargs)

    def test_changed_target_replans_only_side_and_preserves_strict_checks(self):
        from core.atxx_saved import prepare_side
        self.data["faces"]=self.ctx["faces"]=np.array([[0,1,2],[1,2,0]])
        self.ctx.update(labels=np.array([3,4]),atxx_files=dict(visible_side=str(self.path),hole="h.npz"))
        np.savez(self.path,**self.data,trajectory_json=json.dumps(self.raw))
        mask=np.ones(2,bool)
        def run(selected):
            return prepare_side(self.ctx,mask,{"visible_side":(selected,{})},log.append)
        log=[]
        self.assertIs(run({3}),self.ctx)
        result=run({4})
        self.assertEqual(result["atxx_files"],dict(hole="h.npz"))
        self.assertIsNone(result["atxx_side_seed"])
        self.assertIn("added 1 triangles",log[0])
        self.assertIn("removed 1 triangles",log[0])
        self.raw["spray_on"][0]=False
        np.savez(self.path,**self.data,trajectory_json=json.dumps(self.raw))
        with self.assertRaisesRegex(ValueError,"continuous"):
            run({4})

    def test_side_bypasses_search(self):
        from core.side_scope import analyse
        from threading import Event
        event = Event()
        event.atxx_path = self.load()
        with patch("core.atxx_saved.validate_side",return_value="checked") as check:
            result = analyse(np.eye(3),self.ctx["faces"],self.ctx["labels"],np.array([True]),
                             {3},{3:"visible_side"},{},None,event,lambda _:None)
            self.assertEqual(result,"checked")
            check.assert_called_once()


class FilePicker(TestCase):
    def test_groups_independent(self):
        os.environ.setdefault("QT_QPA_PLATFORM","offscreen")
        from PySide6.QtWidgets import QApplication
        from ui.atxx_files import InspectionFiles
        app = QApplication.instance() or QApplication([])
        dlg = InspectionFiles({"visible_side","hole"})
        grid = dlg.layout()
        with patch("PySide6.QtWidgets.QFileDialog.getOpenFileName",return_value=("side.npz","")):
            grid.itemAtPosition(4,2).widget().click()
        self.assertEqual(dlg.files,{"visible_side":"side.npz"})
        grid.itemAtPosition(4,3).widget().click()
        self.assertEqual(dlg.files,{})
        dlg.close()
        app.processEvents()
