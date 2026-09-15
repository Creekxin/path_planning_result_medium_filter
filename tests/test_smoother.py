"""单元测试：路径平滑封装（smoother.py）。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_io import WeldingTrajectory  # noqa: E402
from metrics import roughness_energy  # noqa: E402
from smoother import SmoothConfig, WeldingPathSmoother, smooth_trajectory  # noqa: E402

SPIKE_INDEX = 12


def build_trajectory(n_points=25, spike_index=SPIKE_INDEX):
    """构造一条直线焊缝 + 单个野点，便于验证“野点被剔除、直线被保留”。"""
    positions = []
    for i in range(n_points):
        x, y, z = float(i) * 5.0, 0.0, 0.0
        if i == spike_index:
            x += 8.0
            z += 6.0
        positions.append([x, y, z])
    orientations = [[0.0, 15.0, float(i)] for i in range(n_points)]
    process = {
        "weld_current": [180.0 + i * 0.1 for i in range(n_points)],
        "travel_speed": [8.0] * n_points,
    }
    tags = ["seam_start"] + ["seam_body"] * (n_points - 2) + ["seam_end"]
    return WeldingTrajectory(positions=positions, orientations=orientations,
                             process=process, tags=tags, meta={"task": "unit-test"})


class SmoothConfigTest(unittest.TestCase):
    def test_even_window_is_normalized_to_odd(self):
        self.assertEqual(SmoothConfig(window=6).normalize().window, 7)

    def test_invalid_values(self):
        with self.assertRaises(ValueError):
            SmoothConfig(window=5, boundary="wrap").normalize()
        with self.assertRaises(ValueError):
            SmoothConfig(window=5, passes=0).normalize()
        with self.assertRaises(ValueError):
            SmoothConfig(window=5, preserve_endpoints=-1).normalize()
        with self.assertRaises(ValueError):
            SmoothConfig(window=5, resample_spacing=0.0).normalize()

    def test_to_dict_is_serializable(self):
        data = SmoothConfig(window=5, axes=(0, 1)).to_dict()
        self.assertEqual(data["window"], 5)
        self.assertEqual(data["axes"], [0, 1])


class SmoothPositionsTest(unittest.TestCase):
    def test_isolated_spike_is_removed(self):
        points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0],
                  [100.0, 0.0, 0.0], [5.0, 0.0, 0.0], [6.0, 0.0, 0.0]]
        result = WeldingPathSmoother(window=3).smooth_positions(points)
        self.assertEqual([p[0] for p in result], [0.0, 1.0, 2.0, 3.0, 5.0, 6.0, 6.0])

    def test_linear_path_is_preserved(self):
        points = [[float(i) * 2.0, float(i) * -1.0, 3.0] for i in range(11)]
        for window in (3, 5, 7):
            self.assertEqual(WeldingPathSmoother(window=window).smooth_positions(points), points)

    def test_point_count_is_unchanged(self):
        points = build_trajectory().positions
        result = WeldingPathSmoother(window=5).smooth_positions(points)
        self.assertEqual(len(result), len(points))

    def test_empty_input(self):
        self.assertEqual(WeldingPathSmoother().smooth_positions([]), [])

    def test_endpoints_can_be_protected(self):
        trajectory = build_trajectory()
        trajectory.positions[0] = [1.0, 2.0, 3.0]
        trajectory.positions[-1] = [4.0, 5.0, 6.0]
        for window in (3, 5, 7):
            result = WeldingPathSmoother(window=window, preserve_endpoints=2) \
                .smooth_positions(trajectory.positions)
            self.assertEqual(result[0], trajectory.positions[0])
            self.assertEqual(result[1], trajectory.positions[1])
            self.assertEqual(result[-1], trajectory.positions[-1])
            self.assertEqual(result[-2], trajectory.positions[-2])

    def test_multiple_passes_reduce_roughness(self):
        points = build_trajectory().positions
        one_pass = WeldingPathSmoother(window=5, passes=1).smooth_positions(points)
        two_pass = WeldingPathSmoother(window=5, passes=2).smooth_positions(points)
        self.assertLessEqual(roughness_energy(two_pass), roughness_energy(one_pass))

    def test_resample_spacing_keeps_count_and_pulls_spike_back(self):
        trajectory = build_trajectory()
        result = WeldingPathSmoother(window=5, resample_spacing=1.0) \
            .smooth_positions(trajectory.positions)
        self.assertEqual(len(result), len(trajectory.positions))
        nominal_x = SPIKE_INDEX * 5.0
        self.assertLess(abs(result[SPIKE_INDEX][0] - nominal_x),
                        abs(trajectory.positions[SPIKE_INDEX][0] - nominal_x))

    def test_axes_subset_only_smooths_that_axis(self):
        points = [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [100.0, 0.0],
                  [5.0, 0.0], [6.0, 0.0]]
        result = WeldingPathSmoother(window=3, axes=(1,)).smooth_positions(points)
        self.assertEqual([p[0] for p in result], [p[0] for p in points])
        self.assertEqual([p[1] for p in result], [0.0] * 7)

    def test_invalid_axis_raises(self):
        with self.assertRaises(IndexError):
            WeldingPathSmoother(window=3, axes=(5,)).smooth_positions([[0.0, 0.0], [1.0, 0.0]])

    def test_ragged_points_raise(self):
        with self.assertRaises(ValueError):
            WeldingPathSmoother(window=3).smooth_positions([[0.0, 0.0], [1.0]])


class SmoothTrajectoryTest(unittest.TestCase):
    def test_orientation_and_process_are_untouched(self):
        trajectory = build_trajectory()
        smoothed = WeldingPathSmoother(window=5).smooth(trajectory)
        self.assertIsInstance(smoothed, WeldingTrajectory)
        self.assertEqual(smoothed.n_points, trajectory.n_points)
        self.assertEqual(smoothed.orientations, trajectory.orientations)
        self.assertEqual(smoothed.process, trajectory.process)
        self.assertEqual(smoothed.tags, trajectory.tags)
        self.assertEqual(smoothed.orientation_format, trajectory.orientation_format)
        self.assertNotEqual(smoothed.positions, trajectory.positions)

    def test_input_object_is_not_mutated(self):
        trajectory = build_trajectory()
        snapshot = [list(p) for p in trajectory.positions]
        WeldingPathSmoother(window=5).smooth(trajectory)
        self.assertEqual(trajectory.positions, snapshot)

    def test_meta_records_smoothing_config(self):
        smoothed = WeldingPathSmoother(window=7, passes=2).smooth(build_trajectory())
        info = smoothed.meta["smoothing"]
        self.assertEqual(info["algorithm"], "median_filter")
        self.assertEqual(info["window"], 7)
        self.assertEqual(info["passes"], 2)
        self.assertEqual(smoothed.meta["task"], "unit-test")

    def test_accepts_plain_dict_input(self):
        payload = {"positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [100.0, 0.0, 0.0],
                                 [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]],
                   "welding_current": 200.0}
        smoothed = WeldingPathSmoother(window=3).smooth(payload)
        self.assertEqual(smoothed.process["welding_current"], [200.0] * 5)

    def test_orientation_difference_is_zero(self):
        trajectory = build_trajectory()
        smoothed = smooth_trajectory(trajectory, SmoothConfig(window=5, passes=2))
        differences = [abs(a - b) for row_a, row_b in
                       zip(trajectory.orientations or [], smoothed.orientations or [])
                       for a, b in zip(row_a, row_b)]
        self.assertEqual(max(differences), 0.0)

    def test_summary_contains_key_parameters(self):
        text = WeldingPathSmoother(window=5, resample_spacing=0.5).summary()
        self.assertIn("中值滤波", text)
        self.assertIn("窗口长度: 5", text)
        self.assertIn("弧长重采样间距", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)

