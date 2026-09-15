"""焊接路径规划结果的读写与规范化（纯标准库实现）。

真实项目中，"焊接路径规划结果"往往由上游规划模块/算法以不同形式给出：

* JSON（推荐）：``{"positions": [[x,y,z], ...], "orientations": [...], "process": {...}}``
* CSV：带表头的 ``x,y,z,rx,ry,rz,current,voltage,speed``
* 纯数组：``[[x,y,z], ...]``（等价于只有位置）

本模块用 :class:`WeldingTrajectory` 把它们统一成同一份内存结构，使后续的
中值滤波平滑只依赖一种数据格式。

关键约定
--------
* ``positions``  : 末端（焊枪 TCP）位置序列，单位与上游一致（默认 mm）
* ``orientations``: 姿态序列，默认欧拉角（deg），**平滑过程不修改**
* ``process``    : 焊接工艺参数字典（焊接电流/电压/行走速度/摆动参数等），
                   **平滑过程不修改**
* 三者的第 ``i`` 项一一对应同一条焊缝的第 ``i`` 个采样点
"""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "WeldingTrajectory",
    "parse_trajectory",
    "load_trajectory",
    "load_json",
    "load_csv",
    "save_trajectory",
    "save_json",
    "save_csv",
    "POSITION_KEYS",
    "ORIENTATION_KEYS",
    "PROCESS_KEYS",
]

#: 位置字段在外部输入中可能出现的键名
POSITION_KEYS = (
    "positions", "position", "points", "path", "trajectory", "traj", "xyz",
    "xyz_points", "seam_points", "weld_points", "pos", "p",
)
#: 姿态字段可能出现的键名
ORIENTATION_KEYS = (
    "orientations", "orientation", "euler", "euler_angles", "rotations",
    "rotation", "rpy", "rpys", "abc", "angles", "pose_rpy",
)
#: 工艺参数字段可能出现的键名（值可以是标量序列，也可以是单值）
PROCESS_KEYS = (
    "process", "process_params", "welding_params", "params",
    "weld_current", "welding_current", "current",
    "voltage", "weld_voltage", "welding_voltage",
    "travel_speed", "speed", "welding_speed", "weld_speed", "feed",
    "weave_amplitude", "weave_frequency", "layer", "pass",
)
#: CSV 中的姿态列名
_CSV_ORIENTATION_NAMES = ("rx", "ry", "rz", "roll", "pitch", "yaw")
#: CSV 中的位置列名
_CSV_POSITION_NAMES = ("x", "y", "z")


def _to_float_list(row: Iterable[Any], context: str = "位置") -> List[float]:
    values: List[float] = []
    for item in row:
        try:
            values.append(float(item))
        except (TypeError, ValueError) as exc:  # pragma: no cover - 防御性分支
            raise ValueError(f"{context}数据包含非数值元素：{item!r}") from exc
    return values


@dataclass
class WeldingTrajectory:
    """规范化的焊接路径规划结果。

    :param positions:        位置点序列 ``[[x, y, z, ...], ...]``
    :param orientations:     姿态序列（默认欧拉角 deg）；``None`` 表示上游未给出
    :param process:          工艺参数字典 ``{名称: [值, ...]}``
    :param tags:             每点的语义标签（如 ``seam_start`` / ``seam_end``）
    :param meta:             元信息（坐标系、机器人型号、上游来源等）
    :param orientation_format: 姿态表示法说明，默认 ``"euler_xyz_deg"``
    """

    positions: List[List[float]]
    orientations: Optional[List[List[float]]] = None
    orientation_format: str = "euler_xyz_deg"
    process: Dict[str, List[float]] = field(default_factory=dict)
    tags: Optional[List[str]] = None
    meta: Dict[str, Any] = field(default_factory=dict)
    process_unit: Dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------ 基本属性
    @property
    def n_points(self) -> int:
        """采样点数量。"""
        return len(self.positions)

    @property
    def dim(self) -> int:
        """位置维度（一般为 3）。"""
        return len(self.positions[0]) if self.positions else 0

    def copy(self, **updates: Any) -> "WeldingTrajectory":
        """浅拷贝并按需覆盖字段（``positions`` 会做深拷贝）。"""
        data = {
            "positions": [list(p) for p in self.positions],
            "orientations": None if self.orientations is None else [list(o) for o in self.orientations],
            "orientation_format": self.orientation_format,
            "process": {k: list(v) for k, v in self.process.items()},
            "tags": None if self.tags is None else list(self.tags),
            "meta": dict(self.meta),
            "process_unit": dict(self.process_unit),
        }
        data.update(updates)
        return WeldingTrajectory(**data)

    def validate(self) -> None:
        """校验内部一致性，不一致时抛出 ``ValueError``。"""
        if not self.positions:
            raise ValueError("positions 不能为空")
        dim = self.dim
        for i, point in enumerate(self.positions):
            if len(point) != dim:
                raise ValueError(f"第 {i} 个位置点维度为 {len(point)}，期望 {dim}")
            _to_float_list(point, "位置")
        if self.orientations is not None and len(self.orientations) != len(self.positions):
            raise ValueError(
                f"姿态数量 {len(self.orientations)} 与位置点数 {len(self.positions)} 不一致"
            )
        for name, values in self.process.items():
            if len(values) != len(self.positions):
                raise ValueError(
                    f"工艺参数 '{name}' 数量 {len(values)} 与位置点数 {len(self.positions)} 不一致"
                )
        if self.tags is not None and len(self.tags) != len(self.positions):
            raise ValueError(
                f"标签数量 {len(self.tags)} 与位置点数 {len(self.positions)} 不一致"
            )

    # ------------------------------------------------------------------ 序列化
    def to_dict(self) -> Dict[str, Any]:
        """转换为可 JSON 序列化的字典（保留字段名，便于回写上游）。"""
        data: Dict[str, Any] = {
            "meta": dict(self.meta),
            "positions": [[float(v) for v in p] for p in self.positions],
        }
        if self.orientations is not None:
            data["orientations"] = {
                "format": self.orientation_format,
                "values": [[float(v) for v in o] for o in self.orientations],
            }
        if self.process:
            data["process"] = {k: [float(v) for v in vals] for k, vals in self.process.items()}
        if self.process_unit:
            data["process_unit"] = dict(self.process_unit)
        if self.tags is not None:
            data["tags"] = list(self.tags)
        return data


# ---------------------------------------------------------------------- 解析
def _lookup(data: Dict[str, Any], keys: Sequence[str]) -> Tuple[Any, Optional[str]]:
    """按候选键名查找，返回（值, 命中的键名）。"""
    for key in keys:
        if key in data and data[key] is not None:
            return data[key], key
    return None, None


def _unwrap(value: Any) -> Any:
    """兼容 ``{"format": ..., "values": [...]}`` 这类带描述的结构。"""
    if isinstance(value, dict):
        for key in ("values", "data", "list", "array", "points"):
            if key in value:
                return value[key]
    return value


def _normalize_process(raw: Any, n_points: int) -> Dict[str, List[float]]:
    """把工艺参数字段规范化为 ``{名称: [长度 n_points 的序列]}``。"""
    process: Dict[str, List[float]] = {}
    if raw is None:
        return process
    if not isinstance(raw, dict):
        raise ValueError(f"工艺参数必须是字典结构，当前为 {type(raw).__name__}")

    for name, value in raw.items():
        value = _unwrap(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            process[str(name)] = [float(value)] * n_points
        elif isinstance(value, (list, tuple)):
            values = _to_float_list(value, f"工艺参数 '{name}'")
            if len(values) == 1:
                values = values * n_points
            elif len(values) != n_points:
                raise ValueError(
                    f"工艺参数 '{name}' 数量 {len(values)} 与位置点数 {n_points} 不一致"
                )
            process[str(name)] = values
        else:
            raise ValueError(f"工艺参数 '{name}' 的取值类型不支持：{type(value).__name__}")
    return process

def parse_trajectory(data: Any) -> WeldingTrajectory:
    """把外部给出的路径规划结果解析为 :class:`WeldingTrajectory`。

    支持三种输入形式：

    1. 已经是 :class:`WeldingTrajectory`（返回其拷贝）；
    2. ``dict``：位置/姿态/工艺参数可用多种键名（见 :data:`POSITION_KEYS` 等），
       也支持 ``poses`` 这种“位置+姿态拼接”的行向量；
    3. 纯数组（``list`` / ``tuple`` / 支持 ``tolist()`` 的对象，例如 ``numpy.ndarray``）：
       视为 ``N x D`` 位置点集。
    """
    if isinstance(data, WeldingTrajectory):
        return data.copy()

    if isinstance(data, dict):
        meta = dict(data["meta"]) if isinstance(data.get("meta"), dict) else {}
        raw_positions, pos_key = _lookup(data, POSITION_KEYS)
        raw_orientations, _ = _lookup(data, ORIENTATION_KEYS)
        orientation_format = str(
            data.get("orientation_format")
            or (data["orientations"].get("format")
                if isinstance(data.get("orientations"), dict) else None)
            or "euler_xyz_deg"
        )

        raw_poses, poses_key = _lookup(data, ("poses", "pose", "tcp_poses", "pose_list"))
        if raw_positions is None and raw_poses is not None:
            rows = [list(map(float, row)) for row in _unwrap(raw_poses)]
            if not rows:
                raise ValueError("poses 为空")
            if len(rows[0]) < 3:
                raise ValueError(f"poses 每行至少需要 3 个分量，当前为 {len(rows[0])}")
            raw_positions = [row[:3] for row in rows]
            if raw_orientations is None and len(rows[0]) >= 6:
                raw_orientations = [row[3:6] for row in rows]
            pos_key = poses_key

        if raw_positions is None:
            raise ValueError(
                f"输入中找不到位置数据，支持的位置键名：{POSITION_KEYS}；实际键名：{sorted(data)}"
            )
        positions = [[float(v) for v in row] for row in _unwrap(raw_positions)]

        orientations = None
        if raw_orientations is not None:
            orientations = [[float(v) for v in row] for row in _unwrap(raw_orientations)]

        raw_process = data.get("process")
        if raw_process is None:
            raw_process = data.get("process_params")
        process = _normalize_process(raw_process, len(positions))
        for key in PROCESS_KEYS:
            if key in ("process", "process_params", "welding_params", "params"):
                continue
            if data.get(key) is not None:
                process.update(_normalize_process({key: data[key]}, len(positions)))

        tags, _ = _lookup(data, ("tags", "labels", "segments"))
        trajectory = WeldingTrajectory(
            positions=positions,
            orientations=orientations,
            orientation_format=orientation_format,
            process=process,
            tags=None if tags is None else [str(t) for t in tags],
            meta=meta,
            process_unit=dict(data.get("process_unit") or {}),
        )
        trajectory.validate()
        return trajectory

    if hasattr(data, "tolist"):
        data = data.tolist()
    if isinstance(data, (list, tuple)):
        trajectory = WeldingTrajectory(positions=[[float(v) for v in row] for row in data])
        trajectory.validate()
        return trajectory

    raise TypeError(f"不支持的输入类型：{type(data).__name__}")


# ---------------------------------------------------------------------- 读取
def load_json(path: str) -> WeldingTrajectory:
    """从 JSON 文件读取路径规划结果。"""
    with open(path, "r", encoding="utf-8") as fp:
        data = json.load(fp)
    return parse_trajectory(data)


def _is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except (TypeError, ValueError):
        return False


def load_csv(path: str) -> WeldingTrajectory:
    """从 CSV 文件读取路径规划结果。

    带表头时按列名识别：位置 ``x,y,z``；姿态 ``rx,ry,rz``（或 ``roll,pitch,yaw``）；
    其余数值列（``current`` / ``voltage`` / ``speed`` 等）自动归入工艺参数；
    ``tag`` / ``type`` / ``label`` 列作为标签。无表头时只解析前 3 列作为位置。
    """
    with open(path, "r", encoding="utf-8-sig", newline="") as fp:
        rows = [row for row in csv.reader(fp) if row and any(cell.strip() for cell in row)]
    if not rows:
        raise ValueError(f"CSV 文件为空：{path}")

    header = rows[0]
    if _is_number(header[0].strip()):
        # 无表头：只取前 3 列作为位置
        trajectory = WeldingTrajectory(
            positions=[[float(cell) for cell in row[:3]] for row in rows],
            meta={"source": os.path.basename(path)},
        )
        trajectory.validate()
        return trajectory

    names = [cell.strip().lower() for cell in header]
    index_of = {name: i for i, name in enumerate(names)}
    if not all(name in index_of for name in _CSV_POSITION_NAMES):
        raise ValueError(f"CSV 表头必须包含 x,y,z 三列，实际表头：{names}")

    positions: List[List[float]] = []
    orientations: Optional[List[List[float]]] = []
    if {"rx", "ry", "rz"} <= set(names):
        orientation_names = ["rx", "ry", "rz"]
    elif {"roll", "pitch", "yaw"} <= set(names):
        orientation_names = ["roll", "pitch", "yaw"]
    else:
        orientation_names = []
        orientations = None

    tag_index = next(
        (index_of[k] for k in ("tag", "type", "label", "segment") if k in index_of), None
    )
    tags: List[str] = []
    process: Dict[str, List[float]] = {}

    for row in rows[1:]:
        if len(row) < len(names):
            row = list(row) + [""] * (len(names) - len(row))
        positions.append(
            [float(row[index_of[name]].strip() or 0.0) for name in _CSV_POSITION_NAMES]
        )
        if orientations is not None:
            orientations.append(
                [float(row[index_of[name]].strip() or 0.0) for name in orientation_names]
            )
        if tag_index is not None:
            tags.append(row[tag_index].strip())
        for name, index in index_of.items():
            if name in _CSV_POSITION_NAMES or name in _CSV_ORIENTATION_NAMES:
                continue
            if name in ("tag", "type", "label", "segment", "index", "id"):
                continue
            cell = row[index].strip()
            if _is_number(cell):
                process.setdefault(name, []).append(float(cell))

    trajectory = WeldingTrajectory(
        positions=positions,
        orientations=orientations,
        process=process,
        tags=tags if tags and any(tags) else None,
        meta={"source": os.path.basename(path)},
    )
    trajectory.validate()
    return trajectory


def load_trajectory(path: str) -> WeldingTrajectory:
    """按扩展名自动选择解析器读取路径规划结果（``.json`` / ``.csv`` / ``.txt``）。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return load_json(path)
    if ext in (".csv", ".txt", ".tsv"):
        return load_csv(path)
    raise ValueError(f"不支持的文件扩展名：{ext}（支持 .json / .csv / .txt / .tsv）")


# ---------------------------------------------------------------------- 写出
def save_json(trajectory: Any, path: str, indent: int = 2) -> str:
    """把轨迹写成 JSON 文件，返回文件路径。"""
    traj = trajectory if isinstance(trajectory, WeldingTrajectory) else parse_trajectory(trajectory)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(traj.to_dict(), fp, ensure_ascii=False, indent=indent)
    return path


def save_csv(trajectory: Any, path: str, float_format: str = "{:.6f}") -> str:
    """把轨迹写成 CSV 文件（表头：``x,y,z[,rx,ry,rz][,工艺参数...][,tag]``）。"""
    traj = trajectory if isinstance(trajectory, WeldingTrajectory) else parse_trajectory(trajectory)
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)

    process_names = list(traj.process)
    header: List[str] = list(_CSV_POSITION_NAMES)
    if traj.orientations is not None:
        header += ["rx", "ry", "rz"]
    header += process_names
    if traj.tags is not None:
        header += ["tag"]

    with open(path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        for i in range(traj.n_points):
            row: List[Any] = [float_format.format(float(v)) for v in traj.positions[i]]
            if traj.orientations is not None:
                row += [float_format.format(float(v)) for v in traj.orientations[i]]
            row += [float_format.format(float(v)) for v in (traj.process[k][i] for k in process_names)]
            if traj.tags is not None:
                row.append(traj.tags[i])
            writer.writerow(row)
    return path


def save_trajectory(trajectory: Any, path: str) -> str:
    """按扩展名自动选择写出格式（``.json`` / ``.csv`` / ``.txt``）。"""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return save_json(trajectory, path)
    if ext in (".csv", ".txt", ".tsv"):
        return save_csv(trajectory, path)
    raise ValueError(f"不支持的文件扩展名：{ext}（支持 .json / .csv / .txt / .tsv）")

