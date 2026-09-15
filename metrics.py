"""平滑效果评估指标（纯标准库实现）。

用于回答“中值滤波到底改进了什么、代价是什么”这两个工程问题：

* **改进**：抖动（二阶差分能量）下降、路径总长缩短、脉冲野点被剔除；
* **代价**：平滑后位置相对规划结果的偏移量（焊缝不能偏离坡口）。

所有函数都只依赖标准库，并且只读取对象的 ``positions`` / ``orientations`` /
``process`` 属性（鸭子类型），因此既接受 :class:`data_io.WeldingTrajectory`，
也接受任何具备同名属性的对象。
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

__all__ = [
    "point_distances",
    "max_abs_deviation",
    "mean_abs_deviation",
    "rmse",
    "max_point_deviation",
    "path_length",
    "roughness_energy",
    "jitter_reduction_ratio",
    "max_value_change",
    "evaluate",
    "format_report",
]


def _as_points(points: Iterable[Sequence[float]]) -> List[List[float]]:
    return [list(map(float, p)) for p in points]


def _as_vectors(vectors) -> List[List[float]]:
    return [list(map(float, v)) for v in vectors]


def point_distances(before, after) -> List[float]:
    """逐点欧氏距离 ``||after_i - before_i||``。"""
    a = _as_points(before)
    b = _as_points(after)
    if len(a) != len(b):
        raise ValueError(f"点数不一致：before={len(a)}，after={len(b)}")
    return [math.dist(p, q) for p, q in zip(a, b)]


def max_abs_deviation(before, after) -> float:
    """逐轴最大绝对偏差 ``max |after - before|``。"""
    a = _as_points(before)
    b = _as_points(after)
    if len(a) != len(b):
        raise ValueError(f"点数不一致：before={len(a)}，after={len(b)}")
    return max((abs(y - x) for p, q in zip(a, b) for x, y in zip(p, q)), default=0.0)


def mean_abs_deviation(before, after) -> float:
    """逐轴平均绝对偏差。"""
    a = _as_points(before)
    b = _as_points(after)
    if len(a) != len(b):
        raise ValueError(f"点数不一致：before={len(a)}，after={len(b)}")
    values = [abs(y - x) for p, q in zip(a, b) for x, y in zip(p, q)]
    return sum(values) / len(values) if values else 0.0


def rmse(before, after) -> float:
    """逐轴均方根误差（RMSE）。"""
    a = _as_points(before)
    b = _as_points(after)
    if len(a) != len(b):
        raise ValueError(f"点数不一致：before={len(a)}，after={len(b)}")
    values = [(y - x) ** 2 for p, q in zip(a, b) for x, y in zip(p, q)]
    return math.sqrt(sum(values) / len(values)) if values else 0.0


def max_point_deviation(before, after) -> float:
    """逐点最大空间偏差 ``max ||after_i - before_i||``（焊缝偏离坡口量的上界）。"""
    distances = point_distances(before, after)
    return max(distances) if distances else 0.0


def path_length(points: Iterable[Sequence[float]]) -> float:
    """折线路径总长度（mm）。"""
    pts = _as_points(points)
    return sum(math.dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def roughness_energy(points: Iterable[Sequence[float]]) -> float:
    """抖动能量：所有内点的二阶差分向量模平方之和。

    定义为 ``sum_i ||p[i+1] - 2*p[i] + p[i-1]||^2``，物理意义接近“折线路径的
    弯曲/抖动程度”。该值越小，路径越平顺。
    """
    pts = _as_points(points)
    total = 0.0
    for i in range(1, len(pts) - 1):
        for prev, cur, nxt in zip(pts[i - 1], pts[i], pts[i + 1]):
            total += (nxt - 2.0 * cur + prev) ** 2
    return total


def jitter_reduction_ratio(before, after) -> float:
    """抖动能量下降比例，``1 - E_after / E_before``（越接近 1 说明平滑越充分）。"""
    e0 = roughness_energy(before)
    e1 = roughness_energy(after)
    if e0 <= 0.0:
        return 0.0
    return 1.0 - e1 / e0


def max_value_change(before, after) -> float:
    """两组向量的最大分量差绝对值（用于校验姿态/工艺参数是否被改动）。"""
    if before is None and after is None:
        return 0.0
    if before is None or after is None:
        return float("inf")
    a = _as_vectors(before)
    b = _as_vectors(after)
    if len(a) != len(b):
        return float("inf")
    return max((abs(y - x) for p, q in zip(a, b) for x, y in zip(p, q)), default=0.0)



def evaluate(before, after) -> Dict[str, float]:
    """对比平滑前后的轨迹对象，输出完整指标字典。

    :param before: 原始路径规划结果（需具备 ``positions`` 属性）
    :param after:  平滑后结果
    """
    before_positions = _as_points(getattr(before, "positions"))
    after_positions = _as_points(getattr(after, "positions"))
    length_before = path_length(before_positions)
    length_after = path_length(after_positions)

    result: Dict[str, float] = {
        "n_points": float(len(before_positions)),
        "max_point_deviation": max_point_deviation(before_positions, after_positions),
        "max_axis_deviation": max_abs_deviation(before_positions, after_positions),
        "mean_axis_deviation": mean_abs_deviation(before_positions, after_positions),
        "rmse": rmse(before_positions, after_positions),
        "roughness_before": roughness_energy(before_positions),
        "roughness_after": roughness_energy(after_positions),
        "jitter_reduction_ratio": jitter_reduction_ratio(before_positions, after_positions),
        "path_length_before": length_before,
        "path_length_after": length_after,
        "path_length_delta": length_after - length_before,
    }

    # 姿态 / 工艺参数必须保持不变，这里给出可核查的数值证据
    result["orientation_max_change"] = max_value_change(
        getattr(before, "orientations", None), getattr(after, "orientations", None)
    )

    process_before = getattr(before, "process", None)
    process_after = getattr(after, "process", None)
    process_change = 0.0
    if process_before is not None and process_after is not None:
        for key in sorted(set(process_before) | set(process_after)):
            left = process_before.get(key)
            right = process_after.get(key)
            if left is None or right is None:
                process_change = float("inf")
                break
            process_change = max(
                process_change,
                max((abs(float(b) - float(a)) for a, b in zip(left, right)), default=0.0),
            )
    result["process_max_change"] = process_change
    return result


def format_report(metrics: Dict[str, float]) -> str:
    """把 :func:`evaluate` 的结果格式化为可读文本报告。"""
    lines = [
        "======================= 平滑效果评估 =======================",
        f"  点数                      : {int(metrics.get('n_points', 0))}",
        f"  逐点最大偏差 max||dp||    : {metrics.get('max_point_deviation', 0.0):.6f}",
        f"  逐轴最大偏差 max|dp|      : {metrics.get('max_axis_deviation', 0.0):.6f}",
        f"  逐轴平均偏差 mean|dp|     : {metrics.get('mean_axis_deviation', 0.0):.6f}",
        f"  均方根误差 RMSE           : {metrics.get('rmse', 0.0):.6f}",
        f"  抖动能量(原始)            : {metrics.get('roughness_before', 0.0):.6f}",
        f"  抖动能量(平滑后)          : {metrics.get('roughness_after', 0.0):.6f}",
        f"  抖动下降比例              : {metrics.get('jitter_reduction_ratio', 0.0) * 100:.2f} %",
        f"  路径长度(原始)            : {metrics.get('path_length_before', 0.0):.6f}",
        f"  路径长度(平滑后)          : {metrics.get('path_length_after', 0.0):.6f}",
        f"  路径长度变化              : {metrics.get('path_length_delta', 0.0):+.6f}",
        f"  姿态最大变化(应为 0)      : {metrics.get('orientation_max_change', 0.0):.6f}",
        f"  工艺参数最大变化(应为 0)  : {metrics.get('process_max_change', 0.0):.6f}",
        "===========================================================",
    ]
    return "\n".join(lines)
