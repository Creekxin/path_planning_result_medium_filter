"""单元测试：对比图生成（visualize.py）。"""

import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_io import WeldingTrajectory  # noqa: E402
from visualize import (  # noqa: E402
    build_panels,
    matplotlib_available,
    plot_comparison,
    svg_available,
)


def build_pair(n_points=20):
    before = WeldingTrajectory(
        positions=[[float(i), 0.5 * (i % 3), 0.0] for i in range(n_points)],
        orientations=[[0.0, 15.0, float(i)] for i in range(n_points)],
    )
    after = before.copy(positions=[[float(i), 0.0, 0.0] for i in range(n_points)])
    return before, after


class BuildPanelsTest(unittest.TestCase):
    def test_panels_are_built(self):
        before, after = build_pair()
        panels = build_panels(before, after)
        titles = [panel["title"] for panel in panels]
        self.assertIn("XY 俯视轨迹对比", titles)
        self.assertTrue(any("X 轴坐标曲线" in title for title in titles))
        self.assertTrue(any("逐点位置偏差" in title for title in titles))
        self.assertTrue(any("姿态角对比" in title for title in titles))
        self.assertTrue(any("抖动" in title for title in titles))
        self.assertTrue(any("累计弧长" in title for title in titles))

    def test_every_series_is_well_formed(self):
        before, after = build_pair()
        for panel in build_panels(before, after):
            self.assertTrue(panel["series"])
            for label, xs, ys, color, dashed in panel["series"]:
                self.assertIsInstance(label, str)
                self.assertEqual(len(xs), len(ys))
                self.assertTrue(color.startswith("#"))
                self.assertIsInstance(dashed, bool)

    def test_orientation_panel_can_be_skipped(self):
        before, after = build_pair()
        before.orientations = None
        after.orientations = None
        titles = [panel["title"] for panel in build_panels(before, after)]
        self.assertFalse(any("姿态角对比" in title for title in titles))

    def test_point_count_mismatch_raises(self):
        before, _ = build_pair(10)
        _, after = build_pair(12)
        with self.assertRaises(ValueError):
            build_panels(before, after)


class SvgBackendTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def test_svg_file_is_written(self):
        before, after = build_pair()
        paths = plot_comparison(before, after, out_dir=self.tempdir.name, prefix="unit",
                                backend="svg")
        self.assertEqual(len(paths), 1)
        self.assertTrue(paths[0].endswith(".svg"))
        self.assertTrue(os.path.exists(paths[0]))
        with open(paths[0], "r", encoding="utf-8") as fp:
            content = fp.read()
        self.assertIn("<svg", content)
        self.assertIn("</svg>", content)
        self.assertGreaterEqual(content.count("<polyline"), 2)
        self.assertIn("中值滤波平滑后", content)

    def test_svg_backend_is_always_available(self):
        self.assertTrue(svg_available())

    def test_invalid_backend_raises(self):
        before, after = build_pair()
        with self.assertRaises(ValueError):
            plot_comparison(before, after, out_dir=self.tempdir.name, backend="bmp")

    def test_output_directory_is_created(self):
        before, after = build_pair()
        nested = os.path.join(self.tempdir.name, "figures", "deep")
        paths = plot_comparison(before, after, out_dir=nested, backend="svg")
        self.assertTrue(os.path.exists(paths[0]))


@unittest.skipUnless(matplotlib_available(), "当前环境未安装 matplotlib")
class MatplotlibBackendTest(unittest.TestCase):
    def test_png_file_is_written(self):
        with tempfile.TemporaryDirectory() as tempdir:
            before, after = build_pair()
            paths = plot_comparison(before, after, out_dir=tempdir, prefix="unit",
                                    backend="matplotlib")
            self.assertTrue(paths[0].endswith(".png"))
            self.assertGreater(os.path.getsize(paths[0]), 1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
