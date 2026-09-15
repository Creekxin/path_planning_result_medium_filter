"""集成测试：命令行入口（main.py）与示例脚本（run_demo.py）的端到端流程。"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main as main_module  # noqa: E402
import run_demo  # noqa: E402
from data_io import load_json, save_csv  # noqa: E402
from metrics import evaluate  # noqa: E402

CLI_ARGS = ["-i", "{input}", "-o", "{output}", "--no-plot", "-q"]


def write_input(path):
    """在指定路径写一份“外部给出的路径规划结果”（JSON）。"""
    payload = {
        "meta": {"task": "integration-test", "unit": "mm"},
        "positions": [],
        "orientations": {"format": "euler_xyz_deg", "values": []},
        "process": {"weld_current": [], "travel_speed": []},
        "tags": [],
    }
    for i in range(40):
        x = float(i) * 5.0
        z = 3.0 if i == 20 else 0.0          # 单个野点
        payload["positions"].append([x, 0.0, z])
        payload["orientations"]["values"].append([0.0, 15.0, float(i)])
        payload["process"]["weld_current"].append(180.0 + i * 0.1)
        payload["process"]["travel_speed"].append(8.0)
        payload["tags"].append("seam_body")
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)
    return path


class MainCliTest(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.input_path = write_input(os.path.join(self.tempdir.name, "plan.json"))
        self.output_dir = os.path.join(self.tempdir.name, "out")

    def _args(self, extra=None):
        args = [item.format(input=self.input_path, output=self.output_dir) for item in CLI_ARGS]
        return args + (extra or [])

    def test_run_writes_all_outputs(self):
        args = main_module.build_parser().parse_args(self._args())
        result = main_module.run(args)

        for name in ("smoothing_path.json", "smoothing_path.csv", "smoothing_metrics.json"):
            self.assertTrue(os.path.exists(os.path.join(self.output_dir, name)), name)

        smoothed = load_json(os.path.join(self.output_dir, "smoothing_path.json"))
        self.assertEqual(smoothed.n_points, 40)
        self.assertEqual(smoothed.orientations[3], [0.0, 15.0, 3.0])
        self.assertAlmostEqual(smoothed.positions[20][2], 0.0)  # 野点被剔除

        report = result["metrics"]
        self.assertEqual(report["orientation_max_change"], 0.0)
        self.assertEqual(report["process_max_change"], 0.0)
        self.assertGreater(report["jitter_reduction_ratio"], 0.5)
        self.assertEqual(report["config"]["window"], 5)

    def test_main_returns_zero_and_writes_svg(self):
        args = ["-i", self.input_path, "-o", self.output_dir, "--backend", "svg", "-q"]
        code = main_module.main(args)
        self.assertEqual(code, 0)
        svg = os.path.join(self.output_dir, "smoothing_comparison.svg")
        self.assertTrue(os.path.exists(svg))
        self.assertGreater(os.path.getsize(svg), 1000)

    def test_quiet_mode_prints_nothing(self):
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = main_module.main(self._args())
        self.assertEqual(code, 0)
        self.assertEqual(buffer.getvalue().strip(), "")

    def test_missing_input_returns_two(self):
        missing = os.path.join(self.tempdir.name, "not_exist.json")
        with contextlib.redirect_stderr(io.StringIO()):
            code = main_module.main(["-i", missing, "-o", self.output_dir, "--no-plot"])
        self.assertEqual(code, 2)

    def test_invalid_input_returns_one(self):
        bad_path = os.path.join(self.tempdir.name, "bad.json")
        with open(bad_path, "w", encoding="utf-8") as fp:
            json.dump({"meta": {}}, fp)
        with contextlib.redirect_stderr(io.StringIO()):
            code = main_module.main(["-i", bad_path, "-o", self.output_dir, "--no-plot"])
        self.assertEqual(code, 1)

    def test_csv_input_is_supported(self):
        csv_path = os.path.join(self.tempdir.name, "plan.csv")
        save_csv(load_json(self.input_path), csv_path)
        code = main_module.main(["-i", csv_path, "-o", self.output_dir, "--no-plot", "-q"])
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(self.output_dir, "smoothing_path.json")))

    def test_resample_spacing_option(self):
        args = main_module.build_parser().parse_args(
            self._args(["--resample-spacing", "1.0", "--preserve-endpoints", "2"])
        )
        result = main_module.run(args)
        report = result["metrics"]
        self.assertEqual(report["config"]["resample_spacing"], 1.0)
        self.assertEqual(report["config"]["preserve_endpoints"], 2)
        original = load_json(self.input_path)
        self.assertEqual(result["smoothed"].positions[0], original.positions[0])
        self.assertEqual(result["smoothed"].positions[-1], original.positions[-1])


class RunDemoTest(unittest.TestCase):
    def test_demo_trajectory_structure(self):
        trajectory = run_demo.make_demo_trajectory(n_points=30, seed=7)
        self.assertEqual(trajectory.n_points, 30)
        self.assertEqual(len(trajectory.orientations), 30)
        self.assertEqual(len(trajectory.process["weld_current"]), 30)
        self.assertEqual(trajectory.tags[0], "seam_start")
        self.assertEqual(trajectory.tags[-1], "seam_end")

    def test_demo_trajectory_contains_outliers(self):
        trajectory = run_demo.make_demo_trajectory(n_points=120, seed=20240501)
        straight = [[float(i) * 300.0 / 119.0, 25.0, 0.0] for i in range(120)]
        before = type("Trajectory", (), {"positions": trajectory.positions})()
        after = type("Trajectory", (), {"positions": straight})()
        self.assertGreater(evaluate(before, after)["max_point_deviation"], 3.0)

    def test_demo_main_end_to_end_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as tempdir:
            cwd = os.getcwd()
            os.chdir(tempdir)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = run_demo.main(["--no-plot", "--windows", "3", "5", "--points", "40",
                                          "--backend", "svg", "--regenerate"])
            finally:
                os.chdir(cwd)
            self.assertEqual(code, 0)
            for name in ("data/sample_welding_path.json", "data/sample_welding_path.csv",
                         "results/demo_smoothed.json", "results/demo_metrics.json"):
                self.assertTrue(os.path.exists(os.path.join(tempdir, name)), name)
            with open(os.path.join(tempdir, "results", "demo_metrics.json"),
                      "r", encoding="utf-8") as fp:
                payload = json.load(fp)
            self.assertIn("median_w5", payload["results"])
            self.assertIn("mean_w5", payload["results"])
            self.assertEqual(payload["results"]["median_w5"]["orientation_max_change"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

