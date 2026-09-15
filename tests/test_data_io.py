"""单元测试：外部参数的解析与读写（data_io.py）。"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data_io import (  # noqa: E402
    WeldingTrajectory,
    load_csv,
    load_json,
    load_trajectory,
    parse_trajectory,
    save_csv,
    save_json,
)


class FakeArray:
    """模拟 numpy.ndarray 的 ``tolist()`` 行为。"""

    def __init__(self, data):
        self._data = data

    def tolist(self):
        return self._data


class ParseTrajectoryTest(unittest.TestCase):
    def test_plain_nested_list(self):
        trajectory = parse_trajectory([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
        self.assertEqual(trajectory.n_points, 2)
        self.assertEqual(trajectory.dim, 3)
        self.assertIsNone(trajectory.orientations)

    def test_array_like_object(self):
        trajectory = parse_trajectory(FakeArray([[0, 0, 0], [1, 1, 1]]))
        self.assertEqual(trajectory.positions, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])

    def test_position_key_aliases(self):
        for key in ("positions", "points", "path", "xyz", "seam_points"):
            trajectory = parse_trajectory({key: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]})
            self.assertEqual(trajectory.n_points, 2, key)

    def test_orientations_wrapped_in_dict(self):
        data = {
            "positions": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            "orientations": {"format": "euler_zyx_deg",
                             "values": [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]},
        }
        trajectory = parse_trajectory(data)
        self.assertEqual(trajectory.orientation_format, "euler_zyx_deg")
        self.assertEqual(trajectory.orientations, [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]])

    def test_poses_are_split_into_position_and_orientation(self):
        data = {"poses": [[0.0, 0.0, 0.0, 10.0, 20.0, 30.0], [1.0, 1.0, 1.0, 11.0, 21.0, 31.0]]}
        trajectory = parse_trajectory(data)
        self.assertEqual(trajectory.positions[1], [1.0, 1.0, 1.0])
        self.assertEqual(trajectory.orientations[1], [11.0, 21.0, 31.0])

    def test_process_scalar_is_broadcast(self):
        data = {"positions": [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0]],
                "process": {"weld_current": 200.0}}
        self.assertEqual(parse_trajectory(data).process["weld_current"], [200.0] * 3)

    def test_top_level_process_key(self):
        data = {"positions": [[0.0, 0.0], [1.0, 0.0]], "travel_speed": [8.0, 9.0]}
        self.assertEqual(parse_trajectory(data).process["travel_speed"], [8.0, 9.0])

    def test_tags_are_parsed(self):
        data = {"positions": [[0.0, 0.0], [1.0, 0.0]], "tags": ["start", "end"]}
        self.assertEqual(parse_trajectory(data).tags, ["start", "end"])

    def test_missing_positions_raises(self):
        with self.assertRaises(ValueError):
            parse_trajectory({"orientations": [[0.0, 0.0, 0.0]]})

    def test_process_length_mismatch_raises(self):
        with self.assertRaises(ValueError):
            parse_trajectory({"positions": [[0.0, 0.0], [1.0, 0.0]], "current": [1.0, 2.0, 3.0]})

    def test_unsupported_type_raises(self):
        with self.assertRaises(TypeError):
            parse_trajectory(42)

    def test_validate_detects_orientation_mismatch(self):
        trajectory = WeldingTrajectory(positions=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                                       orientations=[[0.0, 0.0, 0.0]])
        with self.assertRaises(ValueError):
            trajectory.validate()

    def test_empty_positions_raises(self):
        with self.assertRaises(ValueError):
            WeldingTrajectory(positions=[]).validate()



class JsonRoundTripTest(unittest.TestCase):
    def setUp(self):
        self.trajectory = WeldingTrajectory(
            positions=[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]],
            orientations=[[0.0, 15.0, 1.0], [0.0, 15.0, 2.0]],
            process={"weld_current": [180.0, 181.0], "travel_speed": [8.0, 8.0]},
            tags=["seam_start", "seam_end"],
            meta={"task": "round-trip", "unit": "mm"},
        )
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)

    def test_json_round_trip(self):
        path = os.path.join(self.tempdir.name, "path.json")
        save_json(self.trajectory, path)
        loaded = load_json(path)
        self.assertEqual(loaded.positions, self.trajectory.positions)
        self.assertEqual(loaded.orientations, self.trajectory.orientations)
        self.assertEqual(loaded.process, self.trajectory.process)
        self.assertEqual(loaded.tags, self.trajectory.tags)
        self.assertEqual(loaded.meta["task"], "round-trip")

    def test_csv_round_trip(self):
        path = os.path.join(self.tempdir.name, "path.csv")
        save_csv(self.trajectory, path)
        with open(path, "r", encoding="utf-8") as fp:
            header = fp.readline().strip()
        self.assertEqual(header, "x,y,z,rx,ry,rz,weld_current,travel_speed,tag")
        loaded = load_csv(path)
        self.assertEqual(len(loaded.positions), 2)
        for expected, actual in zip(self.trajectory.positions, loaded.positions):
            for left, right in zip(expected, actual):
                self.assertAlmostEqual(left, right, places=6)
        self.assertEqual(loaded.process["weld_current"], [180.0, 181.0])
        self.assertEqual(loaded.tags, ["seam_start", "seam_end"])

    def test_csv_without_header(self):
        path = os.path.join(self.tempdir.name, "raw.csv")
        with open(path, "w", encoding="utf-8", newline="") as fp:
            fp.write("0,0,0\n1,1,1\n")
        loaded = load_csv(path)
        self.assertEqual(loaded.n_points, 2)
        self.assertIsNone(loaded.orientations)

    def test_csv_missing_xyz_raises(self):
        path = os.path.join(self.tempdir.name, "bad.csv")
        with open(path, "w", encoding="utf-8", newline="") as fp:
            fp.write("a,b\n1,2\n")
        with self.assertRaises(ValueError):
            load_csv(path)

    def test_empty_csv_raises(self):
        path = os.path.join(self.tempdir.name, "empty.csv")
        open(path, "w", encoding="utf-8").close()
        with self.assertRaises(ValueError):
            load_csv(path)

    def test_load_trajectory_dispatches_by_extension(self):
        json_path = os.path.join(self.tempdir.name, "a.json")
        csv_path = os.path.join(self.tempdir.name, "a.csv")
        save_json(self.trajectory, json_path)
        save_csv(self.trajectory, csv_path)
        self.assertEqual(load_trajectory(json_path).n_points, 2)
        self.assertEqual(load_trajectory(csv_path).n_points, 2)
        with self.assertRaises(ValueError):
            load_trajectory(os.path.join(self.tempdir.name, "a.xlsx"))

    def test_save_creates_missing_directories(self):
        nested = os.path.join(self.tempdir.name, "nested", "deep", "path.json")
        save_json(self.trajectory, nested)
        self.assertTrue(os.path.exists(nested))
        with open(nested, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        self.assertIn("positions", payload)
        self.assertEqual(payload["orientations"]["format"], "euler_xyz_deg")

    def test_copy_is_independent(self):
        duplicate = self.trajectory.copy()
        duplicate.positions[0][0] = 99.0
        duplicate.process["weld_current"][0] = 0.0
        self.assertEqual(self.trajectory.positions[0][0], 0.0)
        self.assertEqual(self.trajectory.process["weld_current"][0], 180.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
