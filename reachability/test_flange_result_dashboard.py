"""Pure geometry and timing checks for the F6 flange result dashboard."""
import unittest
import json
import tempfile
from pathlib import Path
import numpy as np

from ui.flange_result_dashboard import (trajectory_segment_profile, trajectory_segment_speeds,
                                         quaternion_z_axes, flange_stage_statuses,
                                         trajectory_speed_statistics,
                                         _generation_time_text,
                                         FlangeResultDashboard)
from core.flange_auto import save_inspection


class FlangeResultDashboardDataTests(unittest.TestCase):
    def test_generation_time_formats_hours_minutes_seconds(self):
        self.assertEqual(_generation_time_text(958.61), "00:15:58.61")
        self.assertEqual(_generation_time_text(3600.0), "01:00:00.00")
        self.assertEqual(_generation_time_text(3661.239), "01:01:01.24")
        self.assertEqual(_generation_time_text(90061.2), "25:01:01.20")

    def test_generation_time_rounding_carries_into_next_minute(self):
        self.assertEqual(_generation_time_text(59.999), "00:01:00.00")

    def test_invalid_generation_time_uses_placeholder(self):
        self.assertEqual(_generation_time_text(None), "—")
        self.assertEqual(_generation_time_text(float("nan")), "—")
        self.assertEqual(_generation_time_text(-1.0), "—")

    def test_atxx_transfers_excluded_from_paint_speeds(self):
        path = dict(display_mm=np.array([[x,0,0] for x in (0,1,110,130,134)]),
                    time_s=np.arange(5), origin_x_mm=np.arange(5)*30,
                    paint=np.array([True,True,False,True,True]), phase=np.array(list("aaxbb")))
        np.testing.assert_allclose(trajectory_segment_speeds(path), [1.,4.])

    def test_speed_statistics_match_graph_footer_values(self):
        path = {
            "display_mm": np.array([
                [0., 0., 0.], [3., 0., 0.], [3., 4., 0.], [3., 4., 12.]
            ]),
            "time_s": np.array([0., 1., 3., 6.]),
            "origin_x_mm": np.array([0., 10., 20., 30.]),
        }
        minimum, average, maximum = trajectory_speed_statistics(path)
        self.assertAlmostEqual(minimum, 2.0)
        self.assertAlmostEqual(average, (3.0 + 2.0 + 4.0) / 3.0)
        self.assertAlmostEqual(maximum, 4.0)

    def test_speed_statistics_return_empty_values_without_valid_segments(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [1., 0., 0.]]),
            "time_s": np.array([0., 0.]),
            "origin_x_mm": np.array([0., 1.]),
        }
        self.assertEqual(trajectory_speed_statistics(path), (None, None, None))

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
            saved_path = save_inspection(str(path), ctx, data)
            with np.load(saved_path) as archive:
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

    def test_duplicate_inspection_npz_uses_incremented_filename(self):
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
                "six": {"passed": True, "stages": {f"6-{i}": True for i in range(1, 10)}},
                "trajectory": {"display_mm": np.array([[0., 0., 0.], [1., 0., 0.]]),
                              "time_s": np.array([0., 1.]), "origin_x_mm": np.array([800., 810.])},
                "at4": {"paint_summary": "validated"},
            }
            first = save_inspection(str(path), ctx, data)
            second = save_inspection(str(path), ctx, data)
            self.assertEqual(first.name, "flange_inspection.npz")
            self.assertEqual(second.name, "flange_inspection_1.npz")
            self.assertTrue(first.is_file() and second.is_file())

    def test_all_four_dashboard_stages_show_pass(self):
        data = {
            "six": {
                "at2_passed": True,
                "at3_samples": 5,
                "stages": {
                    "6-1": True, "6-2": True, "6-3": True, "6-4": True,
                    "6-5": True, "6-6": True, "6-7": True, "6-8": True, "6-9": True,
                },
            },
            "at4": {"paint_summary": "validated"},
            "trajectory": {"time_s": np.array([0., 1., 2.]),
                           "spray_on": np.ones(3, dtype=bool)},
        }
        states = {name: state for name, state, _detail in flange_stage_statuses(data)}
        self.assertEqual(states, {
            "AT2": "PASS", "AT3": "PASS", "AT4 + RViz": "PASS", "SPRAY ON": "PASS"
        })

    def test_failed_at2_marks_later_stages_not_reached(self):
        data = {
            "six": {
                "at2_passed": False,
                "at3_samples": 0,
                "stages": {"6-1": True, "6-3": True, "6-4": True,
                           "6-5": False, "6-6": None, "6-7": None,
                           "6-2": None, "6-9": None, "6-8": True},
            },
            "trajectory": {"time_s": np.array([0., 1.]),
                           "spray_on": np.ones(2, dtype=bool)},
        }
        states = {name: state for name, state, _detail in flange_stage_statuses(data)}
        self.assertEqual(states["AT2"], "FAIL")
        self.assertEqual(states["AT3"], "NOT_REACHED")
        self.assertEqual(states["AT4 + RViz"], "NOT_REACHED")
        self.assertEqual(states["SPRAY ON"], "PASS")

    def test_at3_collision_and_spray_gap_are_red_failures(self):
        data = {
            "six": {
                "at2_passed": True,
                "at3_samples": 0,
                "scene": "COLLISION",
                "collision_cause": "wall",
                "stages": {"6-1": True, "6-2": False, "6-3": True, "6-4": True,
                           "6-5": True, "6-6": True, "6-7": True,
                           "6-8": False, "6-9": None},
            },
            "trajectory": {"time_s": np.array([0., 1., 2.]),
                           "spray_on": np.array([True, False, True], dtype=bool)},
        }
        states = {name: state for name, state, _detail in flange_stage_statuses(data)}
        self.assertEqual(states["AT2"], "PASS")
        self.assertEqual(states["AT3"], "FAIL")
        self.assertEqual(states["AT4 + RViz"], "NOT_REACHED")
        self.assertEqual(states["SPRAY ON"], "FAIL")

    def test_at4_replay_validation_failure_is_red(self):
        data = {
            "six": {"at2_passed": True, "at3_samples": 3,
                    "replay_error": "payload import failed",
                    "stages": {"6-1": True, "6-2": True, "6-3": True, "6-4": True,
                               "6-5": True, "6-6": True, "6-7": True,
                               "6-8": True, "6-9": False}},
            "trajectory": {"time_s": np.array([0., 1.]),
                           "spray_on": np.ones(2, dtype=bool)},
        }
        states = {name: state for name, state, _detail in flange_stage_statuses(data)}
        self.assertEqual(states["AT4 + RViz"], "FAIL")

    def test_spray_stage_stays_pending_until_validation_reaches_it(self):
        data = {
            "trajectory": {"time_s": np.array([0., 1.]),
                           "spray_on": np.ones(2, dtype=bool)},
            "six": {"stages": {"6-8": None}},
        }
        states = {name: state for name, state, _detail in flange_stage_statuses(data)}
        self.assertEqual(states["SPRAY ON"], "NOT_REACHED")

    def test_direction_glyph_renderer_is_present(self):
        self.assertTrue(callable(getattr(FlangeResultDashboard, "_add_direction_glyphs", None)))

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
