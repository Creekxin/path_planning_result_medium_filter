"""中值滤波核心算法（自实现，仅依赖 Python 标准库）。

本模块提供焊接路径规划结果平滑所需的底层滤波算子：

* :func:`median_filter`         —— 一维中值滤波，支持多种边界处理方式；
* :func:`median_filter_columns` —— 对“点序列 (N x D)”逐轴（逐列）中值滤波；
* :func:`mean_filter`           —— 均值滤波，仅用于与中值滤波做对比实验。

中值滤波是**非线性、基于排序**的滤波算子：对每个采样点，取以其为中心的
邻域窗口内所有样本的**中值**作为输出。它具备两个对本任务非常重要的性质：

1. **脉冲噪声抑制能力强**：单个（或少数几个）远偏离真实轨迹的野点，只要其
   数量不超过窗口的一半，就会被完全剔除，而不会被“平均”成一个虚假的中间位置；
2. **台阶/棱边保护**：中值滤波不会像均值滤波那样把折角与台阶过度模糊，因此
   焊缝拐点、坡口台阶等有效几何特征能够较大程度保留。

窗口长度建议取奇数，这样输出点与输入点一一对齐（第 i 个输出对应第 i 个输入），
便于与姿态、焊接工艺参数一一对应。
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence

__all__ = [
    "BOUNDARY_MODES",
    "next_odd",
    "median",
    "median_filter",
    "median_filter_columns",
    "mean_filter",
    "mean_filter_columns",
]

#: 支持的边界处理方式
#:
#: * ``"nearest"``  —— 边界外样本用最近的边界点复制填充（默认）
#: * ``"reflect"``  —— 边界外样本沿端点做镜像（不重复端点本身）
#: * ``"constant"`` —— 边界外样本用 ``pad_value`` 常量填充
#: * ``"truncate"`` —— 越界样本直接丢弃，边界处窗口自动收缩
BOUNDARY_MODES = ("nearest", "reflect", "constant", "truncate")


def next_odd(value: int) -> int:
    """返回不小于 ``value`` 的最小奇数（最小为 1）。

    >>> [next_odd(v) for v in (0, 1, 4, 5, 6)]
    [1, 1, 5, 5, 7]
    """
    v = int(value)
    if v <= 1:
        return 1
    return v if v % 2 == 1 else v + 1


def _validate_window(window: int) -> int:
    if isinstance(window, bool) or not isinstance(window, int):
        raise TypeError(f"window 必须是整数，当前为 {type(window).__name__}")
    if window < 1:
        raise ValueError(f"window 必须 >= 1，当前为 {window}")
    if window % 2 == 0:
        raise ValueError(
            f"window 必须为奇数以保证输出与输入点一一对齐，当前为 {window}；"
            "可先调用 next_odd(window) 规范化。"
        )
    return window


def _validate_boundary(boundary: str) -> str:
    if boundary not in BOUNDARY_MODES:
        raise ValueError(f"boundary 必须是 {BOUNDARY_MODES} 之一，当前为 {boundary!r}")
    return boundary


def _window_values(
    data: Sequence[float],
    index: int,
    half: int,
    boundary: str,
    pad_value: float,
) -> List[float]:
    """取以 ``index`` 为中心、半径为 ``half`` 的窗口样本（按 ``boundary`` 规则处理越界）。"""
    n = len(data)
    window: List[float] = []
    for j in range(index - half, index + half + 1):
        if 0 <= j < n:
            window.append(float(data[j]))
            continue
        if boundary == "truncate":
            continue
        if boundary == "nearest":
            window.append(float(data[0] if j < 0 else data[n - 1]))
        elif boundary == "reflect":
            if n == 1:
                window.append(float(data[0]))
            else:
                period = 2 * n - 2
                k = j % period
                window.append(float(data[k] if k < n else period - k))
        else:  # constant
            window.append(float(pad_value))
    return window


def median(values: Sequence[float]) -> float:
    """计算序列的中值：奇数个样本取正中间元素，偶数个样本取中间两个元素的算术平均。

    >>> median([3.0, 1.0, 2.0])
    2.0
    >>> median([4.0, 1.0, 3.0, 2.0])
    2.5
    """
    samples = sorted(float(v) for v in values)
    if not samples:
        raise ValueError("median() 至少需要 1 个样本")
    mid = len(samples) // 2
    if len(samples) % 2 == 1:
        return samples[mid]
    return (samples[mid - 1] + samples[mid]) / 2.0


def median_filter(
    values: Iterable[float],
    window: int = 3,
    boundary: str = "nearest",
    pad_value: float = 0.0,
) -> List[float]:
    """对一维序列做中值滤波。

    :param values:    输入序列（可迭代对象，元素需可转为 ``float``）
    :param window:    窗口长度，必须为正奇数（例如 3/5/7）
    :param boundary:  边界处理方式，见 :data:`BOUNDARY_MODES`
    :param pad_value: ``boundary="constant"`` 时使用的填充值
    :returns:         与输入等长的滤波结果（新列表，不修改输入）

    >>> median_filter([1.0, 1.0, 100.0, 1.0, 1.0], window=3)
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    _validate_window(window)
    _validate_boundary(boundary)
    data = [float(v) for v in values]
    if not data or window == 1:
        return data.copy()

    half = window // 2
    return [
        median(_window_values(data, i, half, boundary, pad_value)) for i in range(len(data))
    ]


def mean_filter(
    values: Iterable[float],
    window: int = 3,
    boundary: str = "nearest",
    pad_value: float = 0.0,
) -> List[float]:
    """对一维序列做均值滤波（**仅用于与中值滤波对比**，工程上一般不直接用于焊接路径）。

    >>> mean_filter([1.0, 1.0, 100.0, 1.0, 1.0], window=3)
    [1.0, 34.0, 34.0, 34.0, 1.0]
    """
    _validate_window(window)
    _validate_boundary(boundary)
    data = [float(v) for v in values]
    if not data or window == 1:
        return data.copy()

    half = window // 2
    out: List[float] = []
    for i in range(len(data)):
        samples = _window_values(data, i, half, boundary, pad_value)
        out.append(sum(samples) / len(samples))
    return out


def _filter_columns(
    rows: Iterable[Sequence[float]],
    filter_func,
    window: int,
    boundary: str,
    pad_value: float,
    columns: Optional[Sequence[int]] = None,
) -> List[List[float]]:
    """把一维滤波器按列（按轴）作用到 (N x D) 数组上。"""
    data = [list(map(float, row)) for row in rows]
    if not data:
        return []
    dim = len(data[0])
    for idx, row in enumerate(data):
        if len(row) != dim:
            raise ValueError(
                f"输入点集必须是规整的 (N x D) 数组，第 0 行维度 {dim}，第 {idx} 行维度 {len(row)}"
            )
    if columns is None:
        cols = list(range(dim))
    else:
        cols = [int(c) for c in columns]
        for c in cols:
            if not 0 <= c < dim:
                raise IndexError(f"列索引 {c} 超出范围 [0, {dim})")

    out = [row.copy() for row in data]
    for c in cols:
        filtered = filter_func(
            [row[c] for row in data], window=window, boundary=boundary, pad_value=pad_value
        )
        for i, value in enumerate(filtered):
            out[i][c] = value
    return out


def median_filter_columns(
    rows: Iterable[Sequence[float]],
    window: int = 3,
    boundary: str = "nearest",
    pad_value: float = 0.0,
    columns: Optional[Sequence[int]] = None,
) -> List[List[float]]:
    """对 (N x D) 点序列逐轴（逐列）做中值滤波。

    焊接路径的位置点通常是 ``[[x, y, z], ...]``，本函数对 x / y / z 三个坐标
    分别独立滤波，把 1D 中值滤波自然推广到空间曲线。

    :param rows:    ``N x D`` 的规整数组，例如 ``[[x, y, z], ...]``
    :param window:  窗口长度（正奇数）
    :param columns: 需要滤波的列；``None`` 表示全部列
    :returns:       与输入同形状的新数组

    >>> median_filter_columns([[0.0, 0.0], [1.0, 0.0], [9.0, 0.0]], window=3,
    ...                        boundary="nearest")[1]
    [1.0, 0.0]
    """
    return _filter_columns(rows, median_filter, window, boundary, pad_value, columns)


def mean_filter_columns(
    rows: Iterable[Sequence[float]],
    window: int = 3,
    boundary: str = "nearest",
    pad_value: float = 0.0,
    columns: Optional[Sequence[int]] = None,
) -> List[List[float]]:
    """对 (N x D) 点序列逐轴做均值滤波（仅用于对比实验）。"""
    return _filter_columns(rows, mean_filter, window, boundary, pad_value, columns)
