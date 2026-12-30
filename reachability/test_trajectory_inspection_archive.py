"""Historical ATX NPZ result-window loading."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from core.flange_auto import save_inspection as save_flange
from core.hole_auto import save_inspection as save_hole
from core.trajectory_export_naming import save_side_inspection
from core.trajectory_inspection_archive import load_inspection_archive


class HistoricalATXArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        product = np.eye(4)
        product[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        product[:3, 3] = [.1, .2, .3]
        self.ctx = dict(
            robot="robot1",
            vertices=np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
            faces=np.array([[0, 1, 2]]),
            product=product,
            robot_base=np.eye(4),
            labels=np.array([3]),
            profile={"spray_cone_angle_deg": 70.},
            vertical_config=(
                dict(workspace_x_min_m=.1, workspace_x_max_m=.6,
                     workspace_conveyor_speed_mm_s=30.),
                100., 350.,
            ),
            allowed=np.array([True]),
            selected=[3],
        )
        self.path = dict(
            met=True,
            spray_on=[True, True],
            time_s=[4., 4.01],
            origin_x_mm=[120., 120.3],
            world_mm=[[120., 200., 300.], [120.3, 201., 300.]],
            display_mm=[[100., 200., 300.], [100., 201., 300.]],
            world_quat_xyzw=[[0., 0., 0., 1.], [0., 0., 0., 1.]],
        )
        self.six = dict(
            passed=True,
            stages={f"6-{i}": True for i in range(1, 10)},
            joints_rad=np.zeros((2, 6)),
        )
        self.at4 = dict(
            paint_summary="validated historical replay",
            at4_display=self.path,
        )
        self.data = dict(
            status="FLANGE_INSPECTION",
            robot_name="robot1",
            trajectory=self.path,
            at4=self.at4,
            six=self.six,
            selected_surface_ids=[3],
            coverage_surface_mm=np.array([[10., 20., 30.]]),
            coverage_face_ids=np.array([0]),
            coverage_weights_mm2=np.array([12.5]),
            coverage_owner_index=np.array([0]),
            selected_area_mm2=12.5,
            represented_area_mm2=12.5,
            motion={"workspace_conveyor_speed_mm_s": 30.},
        )

    def test_flange_archive_reopens_as_historical_dashboard_data(self):
        filename = save_flange(self.root / "flange.npz", self.ctx, self.data)
        ctx, data = load_inspection_archive(filename)
        self.assertTrue(data["historical_npz"])
        self.assertEqual(data["status"], "FLANGE_INSPECTION")
        self.assertEqual(ctx["robot"], "robot1")
        np.testing.assert_array_equal(ctx["vertices"], self.ctx["vertices"])
        np.testing.assert_array_equal(data["trajectory"]["time_s"], [4., 4.01])
        self.assertEqual(data["at4"]["paint_summary"], "validated historical replay")
        np.testing.assert_array_equal(data["coverage_owner_index"], [0])

    def test_side_archive_reconstructs_final_at4_path_without_at4_json(self):
        side = dict(
            self.data,
            status="F_SIDE_SCOPE_ONLY",
            points_mm=np.array([[0., 0., 0.], [1., 0., 0.]]),
            face_ids=np.array([0, 0]),
            weights_mm2=np.array([2., 3.]),
            visible=np.array([True, True]),
            classes=np.array([0, 0]),
            eligible=np.array([True, True]),
            side_sign=1,
            auto=dict(
                covered=np.array([True, True]),
                excluded=np.array([False, False]),
                settings={},
            ),
            multi=dict(owner=np.array([0, 1])),
            cycle=dict(mask=np.array([True, True]), percent=100., seconds=.01),
            passage={"status": "PASS", "seconds": .01},
            vertical={"percent": 100., "x": 120.},
        )
        filename = save_side_inspection(self.root / "side.npz", self.ctx, side)
        ctx, data = load_inspection_archive(filename)
        self.assertEqual(data["status"], "F_SIDE_SCOPE_ONLY")
        self.assertTrue(data["historical_npz"])
        self.assertIn("at4_display", data["at4"])
        np.testing.assert_allclose(
            data["at4"]["at4_display"]["display_mm"], self.path["display_mm"], atol=1e-8
        )
        self.assertEqual(data["auto"]["percent"], 100.)

    def test_hole_archive_reopens_without_coating_coverage_claim(self):
        hole = dict(self.data, status="HOLE_INSPECTION", holes=[{"surface_id": 3}])
        filename = save_hole(self.root / "hole.npz", self.ctx, hole)
        _, data = load_inspection_archive(filename)
        self.assertEqual(data["status"], "HOLE_INSPECTION")
        self.assertFalse(data["coverage_evaluated"])
        self.assertTrue(data["historical_npz"])

    def test_failed_archive_is_not_presented_as_a_successful_result(self):
        failed = dict(self.data, six=dict(passed=False, stages={}))
        filename = save_flange(self.root / "failed.npz", self.ctx, failed)
        with self.assertRaisesRegex(ValueError, "successful ATX validation"):
            load_inspection_archive(filename)

    def test_legacy_npz_without_ml_metadata_is_supported(self):
        filename = self.root / "legacy.npz"
        with open(filename, "wb") as stream:
            np.savez_compressed(
                stream,
                vertices_mm=self.ctx["vertices"],
                faces=self.ctx["faces"],
                product=self.ctx["product"],
                six_json=json.dumps(self.six),
                trajectory_json=json.dumps(self.path),
                at4_json=json.dumps(self.at4),
                flange_json=json.dumps({
                    "status": "FLANGE_INSPECTION",
                    "robot_name": "robot1",
                    "motion": {"workspace_conveyor_speed_mm_s": 30.},
                }),
                points_mm=np.array([[10., 20., 30.]]),
                face_ids=np.array([0]),
                weights_mm2=np.array([12.5]),
                owner=np.array([0]),
            )
        _, data = load_inspection_archive(filename)
        self.assertTrue(data["historical_npz"])
        self.assertEqual(data["status"], "FLANGE_INSPECTION")


if __name__ == "__main__":
    unittest.main()
