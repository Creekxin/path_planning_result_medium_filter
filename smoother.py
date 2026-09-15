"""路径平滑封装（中值滤波为核心）。

对外只暴露两件事：

* :class:`SmoothConfig`       —— 一次平滑任务的参数（窗口、边界、迭代次数等）
* :class:`WeldingPathSmoother` —— 平滑器，输入/输出都是
  :class:`data_io.WeldingTrajectory`，**只改位置，姿态与工艺参数原样透传**。

中值滤波用于焊接路径的工程理由
------------------------------
1. 规划结果里的坏点多为**脉冲型野点**（外参标定抖动、点云单帧缺失、碰撞退避
   产生的瞬时跳变），中值滤波在窗口内排序取中值，只要野点不超过窗口一半就会
   被完全剔除，不会像均值/高斯滤波那样把野点"涂抹"成一片虚假的漂移；
2. 中值滤波保留折线拐点，不会把直角拐弯磨成圆弧；
3. 只做位置通道滤波，姿态/工艺通道零改动，可安全嵌入现有焊接工艺链路。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from data_io import WeldingTrajectory, parse_trajectory
from median_filter import BOUNDARY_MODES, median_filter_columns, next_odd

__all__ = ["SmoothConfig", "WeldingPathSmoother", "smooth_trajectory"]


@dataclass(frozen=True)
class SmoothConfig:
    """平滑参数。

    :param window:              中值滤波窗口长度（正奇数）。窗口越大越平滑，
                                但过度增大会磨掉真实拐角；经验值：3~9。
    :param boundary:            边界处理方式，见 :data:`median_filter.BOUNDARY_MODES`。
    :param passes:              中值滤波迭代次数（>=1）。重复滤波可进一步压噪，
                                但会加剧拐角钝化。
    :param preserve_endpoints:  首尾各保留多少个原始点不做平滑（起弧/收弧点不动）。
    :param resample_spacing:    弧长重采样间距（单位与位置一致，默认 mm）。
                                ``None`` 表示不重采样，窗口以"点数"为单位；
                                给定后先在等弧长采样上滤波，再插值回原始采样位置，
                                此时窗口对应**固定弧长**，便于跨不同点距的规划结果复用参数。
    :param axes:                参与滤波的位置轴索引（默认全部轴）。
    """

    window: int = 5
    boundary: str = "nearest"
    passes: int = 1
    preserve_endpoints: int = 0
    resample_spacing: Optional[float] = None
    axes: Optional[Tuple[int, ...]] = None

    def normalize(self) -> "SmoothConfig":
        """把参数规范化（窗口取奇数、校验边界、迭代次数至少为 1）。"""
        window = next_odd(self.window)
        if self.boundary not in BOUNDARY_MODES:
            raise ValueError(f"boundary 必须是 {BOUNDARY_MODES} 之一，当前为 {self.boundary!r}")
        passes = int(self.passes)
        if passes < 1:
            raise ValueError(f"passes 必须 >= 1，当前为 {passes}")
        preserve = int(self.preserve_endpoints)
        if preserve < 0:
            raise ValueError(f"preserve_endpoints 必须 >= 0，当前为 {preserve}")
        spacing = self.resample_spacing
        if spacing is not None and float(spacing) <= 0.0:
            raise ValueError(f"resample_spacing 必须 > 0，当前为 {spacing}")
        axes = None if self.axes is None else tuple(int(a) for a in self.axes)
        return SmoothConfig(
            window=window,
            boundary=self.boundary,
            passes=passes,
            preserve_endpoints=preserve,
            resample_spacing=None if spacing is None else float(spacing),
            axes=axes,
        )

    def to_dict(self) -> Dict[str, Any]:
        """转换为可 JSON 序列化的字典（窗口等参数以规范化后的值为准）。"""
        data = asdict(self.normalize())
        if data["axes"] is not None:
            data["axes"] = list(data["axes"])
        return data


def _cumulative_lengths(points: Sequence[Sequence[float]]) -> List[float]:
    """累计弧长 ``s[0]=0, s[i]=s[i-1]+||p[i]-p[i-1]||``。"""
    lengths = [0.0]
    for prev, cur in zip(points, points[1:]):
        lengths.append(lengths[-1] + math.dist(list(prev), list(cur)))
    return lengths


def _interpolate_at(points: Sequence[Sequence[float]], lengths: Sequence[float],
                    query: Sequence[float]) -> List[List[float]]:
    """在折线 ``points``（按累计弧长 ``lengths`` 参数化）上按 ``query`` 弧长做线性插值。"""
    dim = len(points[0])
    out: List[List[float]] = []
    cursor = 0
    for s in query:
        if s <= lengths[0]:
            out.append([float(v) for v in points[0]])
            continue
        if s >= lengths[-1]:
            out.append([float(v) for v in points[-1]])
            continue
        while cursor < len(lengths) - 2 and lengths[cursor + 1] < s:
            cursor += 1
        s0, s1 = lengths[cursor], lengths[cursor + 1]
        ratio = 0.0 if s1 <= s0 else (s - s0) / (s1 - s0)
        out.append([
            float(points[cursor][d]) + ratio * (float(points[cursor + 1][d]) - float(points[cursor][d]))
            for d in range(dim)
        ])
    return out


def _interpolate_by_index(points: Sequence[Sequence[float]],
                          fractional_indices: Sequence[float]) -> List[List[float]]:
    """按**分数索引**在点序列上线性插值（用于弧长重采样后回插原始采样位置）。

    重采样点以固定弧长排列，因此原始点 i 在重采样序列中的位置就是
    ``u = s_i / spacing``；按索引插值可保持"原始弧长参数化"的对应关系，
    不会因为平滑后弧长缩短而产生末端挤压。
    """
    dim = len(points[0])
    last = len(points) - 1
    out: List[List[float]] = []
    for u in fractional_indices:
        if u <= 0.0:
            out.append([float(v) for v in points[0]])
            continue
        if u >= last:
            out.append([float(v) for v in points[last]])
            continue
        index = int(math.floor(u))
        ratio = u - index
        out.append([
            float(points[index][d]) + ratio * (float(points[index + 1][d]) - float(points[index][d]))
            for d in range(dim)
        ])
    return out


def _resample_uniform(points: Sequence[Sequence[float]], spacing: float
                      ) -> Tuple[List[List[float]], List[float]]:
    """按固定弧长 ``spacing`` 对折线重采样，返回（重采样点, 采样弧长序列）。"""
    lengths = _cumulative_lengths(points)
    total = lengths[-1]
    count = max(2, int(math.ceil(total / spacing)) + 1)
    query = [min(total, i * spacing) for i in range(count)]
    if query[-1] < total:  # pragma: no cover - 数值保护
        query[-1] = total
    return _interpolate_at(points, lengths, query), query


class WeldingPathSmoother:
    """焊接路径平滑器：以中值滤波为核心，只平滑位置，姿态与工艺参数透传。

    用法::

        smoother = WeldingPathSmoother(window=5, passes=1, preserve_endpoints=2)
        smoothed = smoother.smooth(trajectory)          # WeldingTrajectory 入 / 出
        points = smoother.smooth_positions(xyz_list)    # 纯数组入 / 出
    """

    def __init__(
        self,
        window: int = 5,
        boundary: str = "nearest",
        passes: int = 1,
        preserve_endpoints: int = 0,
        resample_spacing: Optional[float] = None,
        axes: Optional[Sequence[int]] = None,
        config: Optional[SmoothConfig] = None,
    ) -> None:
        if config is not None:
            self.config = config.normalize()
        else:
            self.config = SmoothConfig(
                window=window,
                boundary=boundary,
                passes=passes,
                preserve_endpoints=preserve_endpoints,
                resample_spacing=resample_spacing,
                axes=None if axes is None else tuple(axes),
            ).normalize()

    # ------------------------------------------------------------------ 参数说明
    def summary(self) -> str:
        """返回人类可读的参数摘要（用于日志与报告）。"""
        cfg = self.config
        parts = [
            "算法: 中值滤波 (median filter)",
            f"窗口长度: {cfg.window} 点",
            f"边界处理: {cfg.boundary}",
            f"迭代次数: {cfg.passes}",
            f"端点保护: {cfg.preserve_endpoints} 点",
        ]
        if cfg.resample_spacing is not None:
            parts.append(f"弧长重采样间距: {cfg.resample_spacing} 单位(窗口对应弧长 "
                         f"{cfg.window * cfg.resample_spacing:.4f})")
        if cfg.axes is not None:
            parts.append(f"参与滤波的轴: {list(cfg.axes)}")
        return " | ".join(parts)

    # ------------------------------------------------------------------ 核心
    def smooth_positions(self, positions: Iterable[Sequence[float]]) -> List[List[float]]:
        """对位置点集做中值滤波平滑，返回与输入点数相同的点集。

        处理流程：``弧长重采样(可选) -> 逐轴中值滤波(可迭代) -> 插值回原采样位置
        -> 端点保护``。
        """
        points = [[float(v) for v in p] for p in positions]
        if not points:
            return []
        cfg = self.config
        dim = len(points[0])
        for idx, point in enumerate(points):
            if len(point) != dim:
                raise ValueError(f"位置点必须是规整的 N x D 数组：第 0 点维度 {dim}，"
                                 f"第 {idx} 点维度 {len(point)}")
        if cfg.axes is not None:
            for axis in cfg.axes:
                if not 0 <= axis < dim:
                    raise IndexError(f"轴索引 {axis} 超出范围 [0, {dim})")

        # 1) 可选：按固定弧长重采样，使窗口参数与点距解耦
        restore_indices: Optional[List[float]] = None
        working = points
        if cfg.resample_spacing is not None:
            spacing = float(cfg.resample_spacing)
            working, _ = _resample_uniform(points, spacing)
            # 原始点 i 在重采样序列中的位置 = 原始弧长 s_i / 重采样间距
            restore_indices = [s / spacing for s in _cumulative_lengths(points)]

        # 2) 逐轴中值滤波（可迭代）
        filtered = working
        for _ in range(cfg.passes):
            filtered = median_filter_columns(
                filtered, window=cfg.window, boundary=cfg.boundary, columns=cfg.axes
            )

        # 3) 回到原始采样位置（点数、点序与上游一一对应）
        if restore_indices is not None:
            filtered = _interpolate_by_index(filtered, restore_indices)

        # 4) 端点保护：起弧/收弧点保持原始规划位置
        keep = cfg.preserve_endpoints
        if keep > 0:
            indices = set(range(min(keep, len(points)))) | set(
                range(max(0, len(points) - keep), len(points))
            )
            for i in sorted(indices):
                filtered[i] = list(points[i])
        return filtered

    def smooth(self, trajectory: Any) -> WeldingTrajectory:
        """对路径规划结果做平滑，返回新的 :class:`WeldingTrajectory`。

        :param trajectory: :class:`WeldingTrajectory` 或任意可被
                           :func:`data_io.parse_trajectory` 解析的外部结构
        :returns: 平滑后的轨迹对象；``orientations`` / ``process`` / ``tags``
                  与输入完全一致（数值逐一相等），仅 ``positions`` 被滤波。
        """
        source = trajectory if isinstance(trajectory, WeldingTrajectory) else parse_trajectory(trajectory)
        smoothed_positions = self.smooth_positions(source.positions)
        meta = dict(source.meta)
        meta["smoothing"] = {
            "algorithm": "median_filter",
            "n_points": source.n_points,
            **self.config.to_dict(),
        }
        return source.copy(positions=smoothed_positions, meta=meta)


def smooth_trajectory(trajectory: Any, config: Optional[SmoothConfig] = None,
                      **kwargs: Any) -> WeldingTrajectory:
    """便捷函数：``smooth_trajectory(traj, SmoothConfig(window=7))``。"""
    return WeldingPathSmoother(config=config, **kwargs).smooth(trajectory)
