import unittest
import tempfile
from pathlib import Path

import numpy as np

from core.trajectory_export_naming import (
    inspection_npz_filename,
    inspection_npz_path,
    inspection_validation_passed,
    trajectory_export_filename,
    trajectory_export_stem,
    unique_export_path,
)
from core.world_pose import build_cad_to_world_transform


class TrajectoryExportNamingTests(unittest.TestCase):
    def test_unique_export_path_increments_until_a_free_name_is_found(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "robot3_side.npz"
            self.assertEqual(unique_export_path(base), base)
            base.touch()
            first = Path(directory) / "robot3_side_1.npz"
            self.assertEqual(unique_export_path(base), first)
            first.touch()
            self.assertEqual(unique_export_path(base).name, "robot3_side_2.npz")

    def test_unique_export_path_reserves_companion_files_as_one_set(self):
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory) / "robot3_side.csv"
            Path(str(base)+".joints.json").write_text("existing joint file")
            candidate = unique_export_path(
                base,
                related_paths=lambda path: (Path(str(path)+".joints.json"),),
            )
            self.assertEqual(candidate.name, "robot3_side_1.csv")
            self.assertFalse(candidate.exists())

    def test_side_filename_contains_robot_method_start_x_and_current_world_rpy(self):
        ctx = {
            "robot": "robot3",
            "product": build_cad_to_world_transform(
                [10.0, 0.0, 90.0], [0.5, -0.2, 1.0]
            ),
            "product_rpy_deg": (10.0, 0.0, 90.0),
        }
        data = {
            "status": "F_SIDE_SCOPE_ONLY",
            "trajectory": {
                "origin_x_mm": np.array([1995.3, 2170.7]),
                "time_s": np.array([0.0, 5.848]),
            },
        }

        self.assertEqual(
            trajectory_export_filename(ctx, data, "npz"),
            "robot3_side_1.9953_10_0_90.npz",
        )
        self.assertEqual(
            trajectory_export_filename(ctx, data, ".csv"),
            "robot3_side_1.9953_10_0_90.csv",
        )

    def test_configured_rpy_values_take_precedence_over_matrix_decomposition(self):
        ctx = {
            "robot": "robot3",
            "product": build_cad_to_world_transform(
                [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
            ),
            "product_rpy_deg": (12.34, -5.67, 89.12),
        }
        data = {
            "status": "F_SIDE_SCOPE_ONLY",
            "trajectory": {"origin_x_mm": np.array([1250.0])},
        }
        self.assertEqual(
            trajectory_export_stem(ctx, data),
            "robot3_side_1.25_12.34_-5.67_89.12",
        )

    def test_each_inspection_method_gets_a_stable_method_token(self):
        ctx = {
            "robot": "robot2",
            "product": build_cad_to_world_transform(
                [0.0, -5.5, 180.0], [0.0, 0.0, 0.0]
            ),
        }
        for status, method in (
            ("FLANGE_INSPECTION", "flange"),
            ("HOLE_INSPECTION", "hole"),
            ("CAVITY_INSPECTION", "big_hole"),
        ):
            data = {
                "status": status,
                "trajectory": {"origin_x_mm": np.array([500.0, 600.0])},
            }
            self.assertEqual(
                trajectory_export_stem(ctx, data),
                f"robot2_{method}_0.5_0_-5.5_180",
            )

    def test_only_all_nine_f6_stages_and_at4_payload_get_clean_npz_name(self):
        passed = {
            "six": {
                "passed": True,
                "stages": {f"6-{index}": True for index in range(1, 10)},
            },
            "at4": {"paint_summary": "Replay verified"},
        }
        self.assertTrue(inspection_validation_passed(passed))
        self.assertEqual(
            str(inspection_npz_path("side.npz", passed)),
            "side.npz",
        )

    def test_failed_or_unreached_stage_adds_failed_before_npz_extension(self):
        failed = {
            "six": {
                "passed": True,
                "stages": {f"6-{index}": True for index in range(1, 10)},
            },
            "at4": {"paint_summary": "Replay verified"},
        }
        failed["six"]["stages"]["6-6"] = False
        self.assertFalse(inspection_validation_passed(failed))
        self.assertEqual(
            str(inspection_npz_path("side.npz", failed)),
            "side_failed.npz",
        )
        failed["six"]["stages"]["6-6"] = None
        self.assertEqual(
            str(inspection_npz_path("side.npz", failed)),
            "side_failed.npz",
        )

    def test_missing_at4_or_validation_report_is_failed_and_suffix_is_idempotent(self):
        for incomplete in ({}, {"six": {"passed": True, "stages": {
            f"6-{index}": True for index in range(1, 10)
        }}}):
            self.assertFalse(inspection_validation_passed(incomplete))
            self.assertEqual(
                str(inspection_npz_path("inspection.npz", incomplete)),
                "inspection_failed.npz",
            )
            self.assertEqual(
                str(inspection_npz_path("inspection_failed.npz", incomplete)),
                "inspection_failed.npz",
            )

    def test_default_npz_filename_displays_failed_suffix_for_incomplete_result(self):
        ctx = {
            "robot": "robot3",
            "product": build_cad_to_world_transform(
                [10.0, 0.0, 90.0], [0.5, -0.2, 1.0]
            ),
            "product_rpy_deg": (10.0, 0.0, 90.0),
        }
        data = {
            "status": "F_SIDE_SCOPE_ONLY",
            "trajectory": {"origin_x_mm": np.array([1995.3])},
            "six": {"passed": False, "stages": {}},
        }
        self.assertEqual(
            inspection_npz_filename(ctx, data, "F_side_inspection.npz"),
            "robot3_side_1.9953_10_0_90_failed.npz",
        )

    def test_filename_requires_real_robot_start_x_and_product_pose(self):
        data = {
            "status": "F_SIDE_SCOPE_ONLY",
            "trajectory": {"origin_x_mm": np.array([1000.0])},
        }
        with self.assertRaises(ValueError):
            trajectory_export_stem({}, data)
        with self.assertRaises(ValueError):
            trajectory_export_stem({"robot": "robot1"}, data)


if __name__ == "__main__":
    unittest.main()
