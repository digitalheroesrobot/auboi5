"""Pure geometry and timing checks for the F6 flange result dashboard."""
import unittest
import numpy as np

from ui.flange_result_dashboard import trajectory_segment_speeds, quaternion_z_axes


class FlangeResultDashboardDataTests(unittest.TestCase):
    def test_product_relative_segment_speeds(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [3., 0., 0.], [3., 4., 0.]]),
            "time_s": np.array([10., 11., 13.]),
        }
        np.testing.assert_allclose(trajectory_segment_speeds(path), [3.0, 2.5])

    def test_invalid_or_zero_duration_intervals_are_ignored(self):
        path = {
            "display_mm": np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]),
            "time_s": np.array([0., 0., 1.]),
        }
        np.testing.assert_allclose(trajectory_segment_speeds(path), [2.0])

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
