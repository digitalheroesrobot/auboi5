import unittest
from pathlib import Path

import numpy as np

from ui.flange_result_dashboard import (
    FlangeResultDashboard, TrajectoryResultDashboard,
    _dashboard_coverage, _generation_time_text, _indexed_profile,
    _spray_on_waypoint_count,
)


ROOT = Path(__file__).resolve().parents[1]


class SharedTrajectoryDashboardTests(unittest.TestCase):
    def test_total_generation_time_is_formatted_in_seconds(self):
        self.assertEqual(_generation_time_text(46.511), "46.51 s")
        self.assertEqual(_generation_time_text(0.0), "0.00 s")

    def test_missing_or_invalid_generation_time_is_not_fabricated(self):
        self.assertEqual(_generation_time_text(None), "— s")
        self.assertEqual(_generation_time_text(float("nan")), "— s")
        self.assertEqual(_generation_time_text(-1.0), "— s")

    def test_dashboard_replaces_spray_on_chip_with_generation_time(self):
        source = (ROOT / "ui" / "flange_result_dashboard.py").read_text()
        self.assertIn("flange_stage_statuses(self.data)[:3]", source)
        self.assertIn('QLabel("⏱")', source)
        self.assertIn('QLabel("TOTAL GENERATION TIME")', source)
        self.assertIn("self.generation_time_text", source)

    def test_f6_and_atxx_generation_time_is_passed_to_result_dashboard(self):
        source = (ROOT / "app" / "main_window.py").read_text()
        self.assertGreaterEqual(
            source.count("self._f6_generation_started_at = perf_counter()"), 2
        )
        self.assertIn("def _take_f6_generation_time", source)
        self.assertIn('data["generation_time_s"] = generation_time_s', source)
        self.assertIn('result["generation_time_s"] = generation_time_s', source)

    def test_hole_does_not_claim_unmeasured_coating_coverage(self):
        result = _dashboard_coverage({
            "status": "HOLE_INSPECTION",
            "coverage_evaluated": False,
            "coverage_surface_mm": np.zeros((3, 3)),
            "coverage_owner_index": np.zeros(3, dtype=int),
            "coverage_weights_mm2": np.ones(3),
        })
        self.assertFalse(result[-1])
        self.assertEqual(result[4], "COVERAGE NOT EVALUATED")

    def test_big_hole_coverage_uses_weighted_sample_owners(self):
        result = _dashboard_coverage({
            "status": "CAVITY_INSPECTION",
            "coverage_surface_mm": np.zeros((3, 3)),
            "coverage_owner_index": np.array([0, -1, 0]),
            "coverage_weights_mm2": np.array([2.0, 3.0, 5.0]),
            "visit_count": np.array([1, 0, 2]),
        })
        self.assertTrue(result[-1])
        self.assertAlmostEqual(result[2], 10.0)
        self.assertAlmostEqual(result[3], 7.0)

    def test_side_dashboard_prefers_timed_mask_and_excludes_rear_samples(self):
        points = np.arange(12, dtype=float).reshape(4, 3)
        result = _dashboard_coverage({
            "status": "F_SIDE_SCOPE_ONLY",
            "points_mm": points,
            "weights_mm2": np.array([1.0, 2.0, 3.0, 4.0]),
            "auto": {
                "excluded": np.array([False, False, True, False]),
                "covered": np.array([True, True, False, False]),
            },
            "cycle": {"mask": np.array([True, False, True, True])},
        })
        samples, owners, selected, represented, label, available = result
        self.assertTrue(available)
        self.assertEqual(label, "TIMED SIDE COVERAGE")
        np.testing.assert_array_equal(samples, points[[0, 1, 3]])
        np.testing.assert_array_equal(owners, np.array([0, -1, 0]))
        self.assertAlmostEqual(selected, 7.0)
        self.assertAlmostEqual(represented, 5.0)

    def test_side_dashboard_falls_back_to_same_side_geometry_when_no_timed_mask(self):
        result = _dashboard_coverage({
            "status": "F_SIDE_SCOPE_ONLY",
            "points_mm": np.zeros((3, 3)),
            "weights_mm2": np.array([1.0, 2.0, 3.0]),
            "auto": {
                "excluded": np.array([False, True, False]),
                "covered": np.array([True, True, False]),
            },
            "cycle": {},
        })
        self.assertTrue(result[-1])
        self.assertEqual(result[4], "SIDE GEOMETRIC COVERAGE")
        self.assertAlmostEqual(result[2], 4.0)
        self.assertAlmostEqual(result[3], 1.0)

    def test_existing_flange_area_summary_is_preserved(self):
        result = _dashboard_coverage({
            "status": "FLANGE_INSPECTION",
            "selected_area_mm2": 120.0,
            "represented_area_mm2": 95.0,
            "coverage_surface_mm": np.zeros((2, 3)),
            "coverage_owner_index": np.array([0, -1]),
            "coverage_weights_mm2": np.array([60.0, 60.0]),
        })
        self.assertTrue(result[-1])
        self.assertEqual(result[2], 120.0)
        self.assertEqual(result[3], 95.0)

    def test_atxx_area_summary_without_sample_arrays_is_preserved(self):
        result = _dashboard_coverage({
            "atxx": [{"method": "flange"}],
            "selected_area_mm2": 250.0,
            "represented_area_mm2": 225.0,
        })
        self.assertTrue(result[-1])
        self.assertEqual(result[2], 250.0)
        self.assertEqual(result[3], 225.0)

    def test_paint_path_without_phase_array_still_has_speed_samples(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [10., 0., 0.], [30., 0., 0.]]),
            "time_s": np.array([0., 1., 2.]),
            "origin_x_mm": np.array([0., 10., 20.]),
            "paint": np.array([True, True, True]),
        }
        _, speeds, indices = _indexed_profile(path)
        np.testing.assert_allclose(speeds, np.array([10., 20.]))
        np.testing.assert_array_equal(indices, np.array([0, 1]))

    def test_spray_on_waypoint_count_excludes_spray_off_samples(self):
        count = _spray_on_waypoint_count({
            "time_s": np.array([0.0, 0.1, 0.2, 0.3, 0.4]),
            "spray_on": np.array([False, True, True, False, True], dtype=bool),
        })
        self.assertEqual(count, 3)

    def test_spray_on_waypoint_count_uses_legacy_paint_flag_when_needed(self):
        count = _spray_on_waypoint_count({
            "time_s": np.array([0.0, 0.1, 0.2]),
            "paint": np.array([True, False, True], dtype=bool),
        })
        self.assertEqual(count, 2)

    def test_spray_on_waypoint_count_accepts_binary_numeric_flags(self):
        count = _spray_on_waypoint_count({
            "time_s": np.array([0.0, 0.1, 0.2, 0.3]),
            "spray_on": np.array([1, 0, 1, 1], dtype=np.uint8),
        })
        self.assertEqual(count, 3)

    def test_spray_on_waypoint_count_falls_back_when_at4_display_has_no_spray_state(self):
        display_path = {
            "time_s": np.array([0.0, 0.1]),
            "display_mm": np.zeros((2, 3)),
        }
        source_path = {
            "time_s": np.array([0.0, 0.1, 0.2, 0.3]),
            "spray_on": np.ones(4, dtype=bool),
            "display_mm": np.zeros((4, 3)),
        }
        self.assertEqual(_spray_on_waypoint_count(display_path, source_path), 4)

    def test_spray_on_waypoint_count_rejects_missing_or_misaligned_state(self):
        self.assertIsNone(_spray_on_waypoint_count({
            "time_s": np.array([0.0, 0.1]),
        }))
        self.assertIsNone(_spray_on_waypoint_count({
            "time_s": np.array([0.0, 0.1]),
            "spray_on": np.array([True], dtype=bool),
        }))

    def test_legacy_flange_dashboard_name_remains_compatible(self):
        self.assertIs(FlangeResultDashboard, TrajectoryResultDashboard)

    def test_all_completed_method_dialogs_route_to_the_shared_dashboard(self):
        source = (ROOT / "ui" / "side_scope.py").read_text()
        self.assertIn('if data.get("trajectory") is not None:', source)
        self.assertIn('_init_trajectory_result_dashboard(self, ctx, data, "Side · Final Trajectory Result")', source)
        self.assertIn('method = "Big Hole" if self.cavity else "Hole" if self.hole else "Flange"', source)
        self.assertIn("TrajectoryResultDashboard(ctx, data, dialog)", source)


if __name__ == "__main__":
    unittest.main()
