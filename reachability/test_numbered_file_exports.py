"""Collision-safe numbering for multi-file trajectory exports."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from core.trajectory_reachability import write_conveyor_preview_csv


def preview():
    world_product = np.eye(4)
    world_product[0, 3] = 0.5
    return {
        "status": "TIMED_KINEMATIC_PREVIEW",
        "analysis_only": True,
        "failures": [],
        "entry_world_x_m": 0.5,
        "reference_world_x_m": 0.5,
        "conveyor_speed_mm_s": 30.0,
        "input_count": 2,
        "frame_context": {
            "world_robot": np.eye(4).tolist(),
            "world_product_reference": world_product.tolist(),
        },
        "groups": [{
            "group_id": "1",
            "row_indices": [1, 2],
            "times_s": [0.0, 1.0],
            "world_x_m": [0.5, 0.53],
            "targets": [
                {"x": 0.5, "y": 0.0, "z": 0.0,
                 "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
                {"x": 0.53, "y": 0.0, "z": 0.0,
                 "qx": 0.0, "qy": 0.0, "qz": 0.0, "qw": 1.0},
            ],
        }],
    }


class NumberedConveyorExportTests(unittest.TestCase):
    def test_repeated_moving_and_fixed_exports_share_the_same_numeric_suffix(self):
        with tempfile.TemporaryDirectory() as directory:
            moving = Path(directory) / "moving.csv"
            fixed = Path(directory) / "moving_fixed.csv"

            first_moving, first_fixed = write_conveyor_preview_csv(
                moving, preview(), "robot1", fixed_path=fixed
            )
            self.assertEqual(first_moving, moving)
            self.assertEqual(first_fixed, fixed)
            original = moving.read_bytes()
            original_fixed = fixed.read_bytes()
            original_audit = Path(str(moving)+".analysis.json").read_bytes()
            original_fixed_audit = Path(str(fixed)+".analysis.json").read_bytes()

            second_moving, second_fixed = write_conveyor_preview_csv(
                moving, preview(), "robot1", fixed_path=fixed
            )
            self.assertEqual(second_moving.name, "moving_1.csv")
            self.assertEqual(second_fixed.name, "moving_1_fixed.csv")
            self.assertTrue(second_moving.is_file() and second_fixed.is_file())
            self.assertTrue(Path(str(second_moving)+".analysis.json").is_file())
            self.assertTrue(Path(str(second_fixed)+".analysis.json").is_file())
            self.assertEqual(moving.read_bytes(), original)
            self.assertEqual(fixed.read_bytes(), original_fixed)
            self.assertEqual(Path(str(moving)+".analysis.json").read_bytes(), original_audit)
            self.assertEqual(Path(str(fixed)+".analysis.json").read_bytes(), original_fixed_audit)


if __name__ == "__main__":
    unittest.main()
