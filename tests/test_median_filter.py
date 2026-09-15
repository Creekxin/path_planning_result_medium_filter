"""单元测试：中值滤波核心算法（median_filter.py）。"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from median_filter import (  # noqa: E402
    BOUNDARY_MODES,
    mean_filter,
    mean_filter_columns,
    median,
    median_filter,
    median_filter_columns,
    next_odd,
)


class MedianFunctionTest(unittest.TestCase):
    def test_odd_count_takes_middle(self):
        self.assertEqual(median([3.0, 1.0, 2.0]), 2.0)

    def test_even_count_takes_mean_of_middle_two(self):
        self.assertEqual(median([4.0, 1.0, 3.0, 2.0]), 2.5)

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            median([])


class NextOddTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual([next_odd(v) for v in (0, 1, 4, 5, 6)], [1, 1, 5, 5, 7])


class MedianFilter1DTest(unittest.TestCase):
    def test_isolated_spike_is_removed(self):
        signal = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        self.assertEqual(median_filter(signal, 3), [0.0] * 7)

    def test_linear_ramp_is_preserved(self):
        ramp = [0.0, 2.0, 4.0, 6.0, 8.0]
        self.assertEqual(median_filter(ramp, 3), ramp)

    def test_known_result(self):
        self.assertEqual(median_filter([3.0, 1.0, 2.0, 5.0, 4.0], 3),
                         [3.0, 2.0, 2.0, 4.0, 4.0])

    def test_mean_filter_known_result(self):
        result = mean_filter([3.0, 1.0, 2.0, 5.0, 4.0], 3)
        self.assertAlmostEqual(result[0], 7.0 / 3.0)
        self.assertAlmostEqual(result[1], 2.0)
        self.assertAlmostEqual(result[2], 8.0 / 3.0)

    def test_mean_filter_spreads_spike_where_median_does_not(self):
        signal = [0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
        self.assertEqual(median_filter(signal, 3)[2], 0.0)
        self.assertGreater(mean_filter(signal, 3)[2], 0.0)

    def test_boundary_modes(self):
        data = [4.0, 1.0, 9.0, 2.0]
        self.assertEqual(median_filter(data, 3, boundary="nearest"), [4.0, 4.0, 2.0, 2.0])
        self.assertEqual(median_filter(data, 3, boundary="reflect"), [1.0, 4.0, 2.0, 2.0])
        self.assertEqual(median_filter(data, 3, boundary="constant", pad_value=0.0),
                         [1.0, 4.0, 2.0, 2.0])
        self.assertEqual(median_filter(data, 3, boundary="truncate"), [2.5, 4.0, 2.0, 5.5])

    def test_single_point_and_empty(self):
        self.assertEqual(median_filter([], 3), [])
        self.assertEqual(median_filter([1.0, 2.0], 3), [1.0, 2.0])
        self.assertEqual(median_filter([1.0], 5), [1.0])

    def test_window_one_returns_copy(self):
        data = [3.0, 1.0, 2.0]
        result = median_filter(data, 1)
        self.assertEqual(result, data)
        self.assertIsNot(result, data)

    def test_input_is_not_modified(self):
        data = [3.0, 1.0, 2.0, 5.0, 4.0]
        snapshot = list(data)
        median_filter(data, 3)
        self.assertEqual(data, snapshot)

    def test_invalid_window(self):
        with self.assertRaises(ValueError):
            median_filter([1.0, 2.0, 3.0], 4)  # 偶数窗口
        with self.assertRaises(ValueError):
            median_filter([1.0, 2.0, 3.0], 0)
        with self.assertRaises(TypeError):
            median_filter([1.0, 2.0, 3.0], 3.0)  # type: ignore[arg-type]

    def test_invalid_boundary(self):
        with self.assertRaises(ValueError):
            median_filter([1.0, 2.0, 3.0], 3, boundary="wrap")
        self.assertIn("nearest", BOUNDARY_MODES)


class MedianFilterColumnsTest(unittest.TestCase):
    def setUp(self):
        self.points = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [9.0, 0.0, 0.0],
                       [3.0, 0.0, 0.0], [4.0, 0.0, 0.0]]

    def test_spike_removed_per_axis(self):
        result = median_filter_columns(self.points, window=3)
        self.assertEqual([p[0] for p in result], [0.0, 1.0, 3.0, 4.0, 4.0])
        self.assertEqual([p[1] for p in result], [0.0] * 5)
        self.assertNotIn(9.0, [p[0] for p in result])  # 野点 9.0 已被完全剔除

    def test_shape_is_kept(self):
        result = median_filter_columns(self.points, window=3)
        self.assertEqual(len(result), len(self.points))
        self.assertTrue(all(len(p) == 3 for p in result))

    def test_columns_subset_keeps_others(self):
        result = median_filter_columns(self.points, window=3, columns=[0])
        self.assertEqual([p[0] for p in result], [0.0, 1.0, 3.0, 4.0, 4.0])
        self.assertEqual([p[1] for p in result], [0.0] * 5)

    def test_ragged_input_raises(self):
        with self.assertRaises(ValueError):
            median_filter_columns([[0.0, 0.0, 0.0], [1.0, 1.0]], window=3)

    def test_column_index_out_of_range(self):
        with self.assertRaises(IndexError):
            median_filter_columns(self.points, window=3, columns=[5])

    def test_empty_input(self):
        self.assertEqual(median_filter_columns([], window=3), [])

    def test_mean_filter_columns_smooths(self):
        result = mean_filter_columns(self.points, window=3)
        self.assertEqual(len(result), len(self.points))


if __name__ == "__main__":
    unittest.main(verbosity=2)
