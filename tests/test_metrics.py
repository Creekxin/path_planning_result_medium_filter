"""单元测试：平滑效果评估指标（metrics.py）。"""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_io import WeldingTrajectory  # noqa: E402
from metrics import (  # noqa: E402
    evaluate,
    format_report,
    jitter_reduction_ratio,
    max_abs_deviation,
    max_point_deviation,
    max_value_change,
    mean_abs_deviation,
    path_length,
    point_distances,
    rmse,
    roughness_energy,
)


class BasicMetricsTest(unittest.TestCase):
    def test_point_distances(self):
        distances = point_distances([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                                    [[3.0, 4.0, 0.0], [1.0, 0.0, 0.0]])
        self.assertAlmostEqual(distances[0], 5.0)
        self.assertAlmostEqual(distances[1], 0.0)

    def test_deviation_and_rmse(self):
        before = [[0.0, 0.0], [0.0, 0.0]]
        after = [[1.0, -2.0], [0.0, 0.0]]
        self.assertAlmostEqual(max_abs_deviation(before, after), 2.0)
        self.assertAlmostEqual(max_point_deviation(before, after), math.sqrt(5.0))
        self.assertAlmostEqual(mean_abs_deviation(before, after), 0.75)
        self.assertAlmostEqual(rmse(before, after), math.sqrt(5.0 / 4.0))

    def test_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            point_distances([[0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]])
        with self.assertRaises(ValueError):
            rmse([[0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0]])

    def test_path_length(self):
        self.assertAlmostEqual(path_length([[0.0, 0.0, 0.0], [3.0, 4.0, 0.0]]), 5.0)
        self.assertAlmostEqual(path_length([[1.0, 1.0, 1.0]]), 0.0)

    def test_roughness_of_straight_line_is_zero(self):
        line = [[float(i), 0.0, 0.0] for i in range(10)]
        self.assertAlmostEqual(roughness_energy(line), 0.0)

    def test_roughness_grows_with_jitter(self):
        straight = [[float(i), 0.0] for i in range(10)]
        jagged = [[float(i), 1.0 if i % 2 else -1.0] for i in range(10)]
        self.assertGreater(roughness_energy(jagged), roughness_energy(straight))

    def test_jitter_reduction_ratio_bounds(self):
        straight = [[float(i), 0.0] for i in range(10)]
        jagged = [[float(i), 1.0 if i % 2 else -1.0] for i in range(10)]
        self.assertGreater(jitter_reduction_ratio(jagged, straight), 0.9)
        self.assertEqual(jitter_reduction_ratio(straight, straight), 0.0)

    def test_max_value_change(self):
        self.assertEqual(max_value_change([[1.0, 2.0]], [[1.0, 2.0]]), 0.0)
        self.assertAlmostEqual(max_value_change([[1.0, 2.0]], [[1.0, 5.0]]), 3.0)
        self.assertEqual(max_value_change(None, None), 0.0)
        self.assertEqual(max_value_change(None, [[1.0]]), float("inf"))
        self.assertEqual(max_value_change([[1.0]], [[1.0], [2.0]]), float("inf"))


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        self.before = WeldingTrajectory(
            positions=[[float(i), 0.0, 0.0] for i in range(6)],
            orientations=[[0.0, 15.0, float(i)] for i in range(6)],
            process={"weld_current": [200.0] * 6},
        )
        self.after = self.before.copy(positions=[[float(i), 0.2, 0.0] for i in range(6)])

    def test_expected_keys_and_values(self):
        report = evaluate(self.before, self.after)
        for key in ("n_points", "max_point_deviation", "max_axis_deviation", "mean_axis_deviation",
                    "rmse", "roughness_before", "roughness_after", "jitter_reduction_ratio",
                    "path_length_before", "path_length_after", "path_length_delta",
                    "orientation_max_change", "process_max_change"):
            self.assertIn(key, report)
        self.assertEqual(report["n_points"], 6.0)
        self.assertAlmostEqual(report["max_point_deviation"], 0.2)
        self.assertEqual(report["orientation_max_change"], 0.0)
        self.assertEqual(report["process_max_change"], 0.0)

    def test_identical_trajectories(self):
        report = evaluate(self.before, self.before.copy())
        self.assertEqual(report["jitter_reduction_ratio"], 0.0)
        self.assertAlmostEqual(report["path_length_delta"], 0.0)

    def test_report_text(self):
        text = format_report(evaluate(self.before, self.after))
        self.assertIn("平滑效果评估", text)
        self.assertIn("抖动下降比例", text)
        self.assertIn("姿态最大变化(应为 0)", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
