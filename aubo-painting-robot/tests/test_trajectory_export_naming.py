import unittest

import numpy as np

from core.trajectory_export_naming import (
    trajectory_export_filename,
    trajectory_export_stem,
)
from core.world_pose import build_cad_to_world_transform


class TrajectoryExportNamingTests(unittest.TestCase):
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
