"""Pure geometry and timing checks for the F6 flange result dashboard."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np

from ui.flange_result_dashboard import trajectory_segment_profile, trajectory_segment_speeds, quaternion_z_axes
from core.flange_auto import save_inspection


class FlangeResultDashboardDataTests(unittest.TestCase):
    def test_product_relative_segment_speeds(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [3., 0., 0.], [3., 4., 0.]]),
            "time_s": np.array([10., 11., 13.]),
            "origin_x_mm": np.array([100., 110., 130.]),
        }
        x_positions, speeds = trajectory_segment_profile(path)
        np.testing.assert_allclose(x_positions, [0.105, 0.120])
        np.testing.assert_allclose(speeds, [3.0, 2.0])
        np.testing.assert_allclose(trajectory_segment_speeds(path), [3.0, 2.0])

    def test_invalid_or_zero_duration_intervals_are_ignored(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]),
            "time_s": np.array([0., 0., 1.]),
            "origin_x_mm": np.array([200., 201., 203.]),
        }
        np.testing.assert_allclose(trajectory_segment_speeds(path), [2.0])

    def test_x_profile_uses_midpoint_product_position_for_each_interval(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [0., 2., 0.], [0., 5., 0.]]),
            "time_s": np.array([0., 1., 2.]),
            "origin_x_mm": np.array([800., 810., 830.]),
        }
        x_positions, speeds = trajectory_segment_profile(path)
        np.testing.assert_allclose(x_positions, [0.805, 0.820])
        np.testing.assert_allclose(speeds, [2., 3.])

    def test_missing_product_x_data_returns_empty_profile(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [1., 0., 0.]]),
            "time_s": np.array([0., 1.]),
        }
        x_positions, speeds = trajectory_segment_profile(path)
        self.assertEqual(x_positions.size, 0)
        self.assertEqual(speeds.size, 0)

    def test_inspection_npz_preserves_cad_trajectory_diagnostics_and_at4(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "flange_inspection.npz"
            ctx = {
                "vertices": np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]),
                "faces": np.array([[0, 1, 2]]),
                "product": np.eye(4),
            }
            data = {
                "coverage_surface_mm": np.array([[10., 20., 30.]]),
                "coverage_face_ids": np.array([7]),
                "coverage_weights_mm2": np.array([12.5]),
                "coverage_owner_index": np.array([0]),
                "six": {"passed": True, "stages": {"6-9": True}},
                "trajectory": {
                    "display_mm": np.array([[0., 0., 0.], [1., 0., 0.]]),
                    "time_s": np.array([0., 1.]),
                    "origin_x_mm": np.array([800., 810.]),
                },
                "at4": {"paint_summary": "validated", "replay_detail": {"samples": 2}},
                "attempts": [{"candidate": 1, "reason": "checked"}],
                "motion": {"workspace_conveyor_speed_mm_s": 30.0},
            }
            save_inspection(str(path), ctx, data)
            with np.load(path) as archive:
                self.assertIn("vertices_mm", archive.files)
                self.assertIn("points_mm", archive.files)
                self.assertIn("six_json", archive.files)
                self.assertIn("trajectory_json", archive.files)
                self.assertIn("at4_json", archive.files)
                self.assertIn("flange_json", archive.files)
                self.assertEqual(json.loads(archive["six_json"].item()), data["six"])
                self.assertEqual(json.loads(archive["trajectory_json"].item())["origin_x_mm"], [800., 810.])
                self.assertEqual(json.loads(archive["at4_json"].item()), data["at4"])
                saved_summary = json.loads(archive["flange_json"].item())
                self.assertEqual(saved_summary["attempts"], data["attempts"])
                self.assertEqual(saved_summary["motion"], data["motion"])
                self.assertEqual(saved_summary["paint_summary"], "validated")

    def test_tool_positive_z_axis_is_used_for_spray_posture(self):
        # 180 degrees about X: tool +Z points toward world -Z / the surface.
        quaternions = np.array([[1., 0., 0., 0.], [0., 0., 0., 1.]])
        axes = quaternion_z_axes(quaternions)
        np.testing.assert_allclose(axes[0], [0., 0., -1.], atol=1e-12)
        np.testing.assert_allclose(axes[1], [0., 0., 1.], atol=1e-12)

    def test_bad_quaternion_array_returns_empty(self):
        self.assertEqual(quaternion_z_axes([[0., 0., 0.]]).shape, (0, 3))


if __name__ == "__main__":
    unittest.main()
