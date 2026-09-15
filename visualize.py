"""平滑前后对比图（matplotlib 可选；缺失时自动降级为纯标准库 SVG 输出）。

图形内容（同一套子图定义同时供两种后端使用）：

1. XY 俯视轨迹对比 —— 直观展示路径整体形状是否被改变；
2. 3D 轨迹对比（仅 matplotlib 后端）；
3. X / Y / Z 各轴坐标曲线 —— 观察逐点位置的抖动是否被抑制；
4. 逐点位置偏差 ``||Δp||`` —— 量化"平滑代价"，即焊缝偏离规划结果的量；
5. 姿态角曲线对比 —— 原始与平滑曲线应完全重合，用于证明姿态未被改动；
6. 二阶差分幅值（抖动）对比 —— 展示几何平顺性改善程度；
7. 累计弧长对比 —— 展示路径总长变化。

matplotlib 后端输出 PNG，纯标准库后端输出 SVG（矢量图，可直接插入报告）。
"""

from __future__ import annotations

import html
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import metrics

__all__ = ["plot_comparison", "matplotlib_available", "build_panels", "svg_available"]

COLOR_RAW = "#1f77b4"
COLOR_SMOOTHED = "#d62728"
COLOR_AUX = "#2ca02c"
COLOR_AUX2 = "#9467bd"
COLOR_GREY = "#7f7f7f"

_SERIES_FONT = "Microsoft YaHei, SimHei, Noto Sans CJK SC, DejaVu Sans, sans-serif"

#: 单个子图的数据结构：``{"title", "xlabel", "ylabel", "series": [(label, xs, ys, color, dashed)]}``
Panel = Dict[str, Any]
Series = Tuple[str, List[float], List[float], str, bool]

_DEFAULT_MAX_POINTS = 2000


def matplotlib_available() -> bool:
    """检测当前环境是否可导入 matplotlib。"""
    try:  # pragma: no cover - 取决于运行环境
        import matplotlib  # noqa: F401
    except Exception:
        return False
    return True


def svg_available() -> bool:
    """纯标准库 SVG 后端始终可用。"""
    return True


def _positions(obj: Any) -> List[List[float]]:
    return [list(map(float, p)) for p in getattr(obj, "positions")]


def _column(points: Sequence[Sequence[float]], axis: int) -> List[float]:
    return [float(p[axis]) for p in points]


def _second_difference(values: Sequence[float]) -> List[float]:
    out = [0.0] * len(values)
    for i in range(1, len(values) - 1):
        out[i] = values[i + 1] - 2.0 * values[i] + values[i - 1]
    return out


def _second_difference_norm(points: Sequence[Sequence[float]]) -> List[float]:
    norms: List[float] = []
    for i in range(len(points)):
        if i == 0 or i == len(points) - 1:
            norms.append(0.0)
            continue
        total = 0.0
        for axis in range(len(points[i])):
            diff = points[i + 1][axis] - 2.0 * points[i][axis] + points[i - 1][axis]
            total += diff * diff
        norms.append(math.sqrt(total))
    return norms


def _cumulative_length(points: Sequence[Sequence[float]]) -> List[float]:
    out = [0.0]
    for prev, cur in zip(points, points[1:]):
        out.append(out[-1] + math.dist(list(prev), list(cur)))
    return out


def _spatial_deviation(before: Sequence[Sequence[float]],
                      after: Sequence[Sequence[float]]) -> List[float]:
    return [math.dist(list(p), list(q)) for p, q in zip(before, after)]


def build_panels(before: Any, after: Any) -> List[Panel]:
    """构造对比图的子图数据结构（两种绘图后端共用，便于保证图表内容一致）。"""
    pos_before = _positions(before)
    pos_after = _positions(after)
    if len(pos_before) != len(pos_after):
        raise ValueError(f"点数不一致：before={len(pos_before)}，after={len(pos_after)}")
    if not pos_before:
        raise ValueError("轨迹为空，无法绘图")

    index = [float(i) for i in range(len(pos_before))]
    axis_names = ("X", "Y", "Z", "W", "V")
    panels: List[Panel] = [{
        "title": "XY 俯视轨迹对比",
        "xlabel": "X (mm)",
        "ylabel": "Y (mm)",
        "series": [
            ("规划结果(原始)", _column(pos_before, 0), _column(pos_before, 1), COLOR_RAW, True),
            ("中值滤波平滑后", _column(pos_after, 0), _column(pos_after, 1), COLOR_SMOOTHED, False),
        ],
    }]

    for axis in range(len(pos_before[0])):
        axis_name = axis_names[axis] if axis < len(axis_names) else f"A{axis}"
        panels.append({
            "title": f"{axis_name} 轴坐标曲线（按点序号）",
            "xlabel": "点序号",
            "ylabel": f"{axis_name} (mm)",
            "series": [
                ("规划结果(原始)", index, _column(pos_before, axis), COLOR_RAW, True),
                ("中值滤波平滑后", index, _column(pos_after, axis), COLOR_SMOOTHED, False),
            ],
        })

    panels.append({
        "title": "逐点位置偏差 ||dp||（平滑代价）",
        "xlabel": "点序号",
        "ylabel": "偏差 (mm)",
        "series": [
            ("||平滑 - 规划||", index, _spatial_deviation(pos_before, pos_after), COLOR_AUX, False),
        ],
    })

    orientations_before = getattr(before, "orientations", None)
    orientations_after = getattr(after, "orientations", None)
    if orientations_before and orientations_after:
        ori_names = ("rx", "ry", "rz", "r4", "r5", "r6")
        series: List[Series] = []
        for axis in range(len(orientations_before[0])):
            ori_name = ori_names[axis] if axis < len(ori_names) else f"r{axis}"
            series.append((f"原始 {ori_name}", index, _column(orientations_before, axis), COLOR_RAW, True))
            series.append((f"平滑 {ori_name}", index, _column(orientations_after, axis), COLOR_SMOOTHED, False))
        panels.append({
            "title": "姿态角对比（原始/平滑应完全重合）",
            "xlabel": "点序号",
            "ylabel": "姿态角",
            "series": series,
        })

    panels.append({
        "title": "二阶差分幅值（抖动）对比",
        "xlabel": "点序号",
        "ylabel": "||二阶差分||",
        "series": [
            ("规划结果(原始)", index, _second_difference_norm(pos_before), COLOR_AUX2, True),
            ("中值滤波平滑后", index, _second_difference_norm(pos_after), COLOR_AUX, False),
        ],
    })

    panels.append({
        "title": "累计弧长对比",
        "xlabel": "点序号",
        "ylabel": "累计弧长 (mm)",
        "series": [
            ("规划结果(原始)", index, _cumulative_length(pos_before), COLOR_RAW, True),
            ("中值滤波平滑后", index, _cumulative_length(pos_after), COLOR_SMOOTHED, False),
        ],
    })
    return panels


# ---------------------------------------------------------------------- SVG 后端
def _nice_range(lo: float, hi: float, pad_ratio: float = 0.06) -> Tuple[float, float]:
    if not math.isfinite(lo) or not math.isfinite(hi):
        return 0.0, 1.0
    if hi - lo < 1e-12:
        hi = lo + 1.0
        lo -= 0.5
    pad = (hi - lo) * pad_ratio
    return lo - pad, hi + pad


def _ticks(lo: float, hi: float, count: int = 5) -> List[float]:
    if hi <= lo:
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + step * i for i in range(count)]


def _fmt_tick(value: float) -> str:
    if value == 0:
        return "0"
    if abs(value) >= 10000 or abs(value) < 0.01:
        return f"{value:.3g}"
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _downsample(xs: Sequence[float], ys: Sequence[float], limit: int) -> Tuple[List[float], List[float]]:
    """当点数过多时按步长抽稀，避免 SVG 体积过大。"""
    if len(xs) <= limit:
        return list(xs), list(ys)
    stride = int(math.ceil(len(xs) / limit))
    xs_out = [xs[i] for i in range(0, len(xs), stride)]
    ys_out = [ys[i] for i in range(0, len(ys), stride)]
    if xs_out[-1] != xs[-1]:
        xs_out.append(xs[-1])
        ys_out.append(ys[-1])
    return xs_out, ys_out

def _render_panel_svg(panel: Panel, ox: float, oy: float, width: float, height: float) -> str:
    """渲染单个子图（含坐标轴、网格、刻度、曲线与图例）为 SVG 片段。"""
    margin_left, margin_right, margin_top, margin_bottom = 70.0, 16.0, 34.0, 40.0
    px0 = ox + margin_left
    py0 = oy + margin_top
    pw = width - margin_left - margin_right
    ph = height - margin_top - margin_bottom
    series: List[Series] = panel["series"]

    xs_all = [v for s in series for v in s[1]]
    ys_all = [v for s in series for v in s[2]]
    if not xs_all or not ys_all:
        return ""
    x0, x1 = _nice_range(min(xs_all), max(xs_all))
    y0, y1 = _nice_range(min(ys_all), max(ys_all))

    def sx(value: float) -> float:
        return px0 + (value - x0) / (x1 - x0) * pw

    def sy(value: float) -> float:
        return py0 + ph - (value - y0) / (y1 - y0) * ph

    parts: List[str] = [
        f'<rect x="{ox:.1f}" y="{oy:.1f}" width="{width:.1f}" height="{height:.1f}" '
        f'fill="#ffffff" stroke="#cccccc" stroke-width="1"/>',
        f'<text x="{ox + width / 2:.1f}" y="{oy + 21:.1f}" text-anchor="middle" font-size="13" '
        f'font-weight="bold" fill="#222222" font-family="{_SERIES_FONT}">{html.escape(panel["title"])}</text>',
    ]

    for tick in _ticks(x0, x1):
        x = sx(tick)
        parts.append(f'<line x1="{x:.2f}" y1="{py0:.2f}" x2="{x:.2f}" y2="{py0 + ph:.2f}" '
                     f'stroke="#eeeeee" stroke-width="1"/>')
        parts.append(f'<text x="{x:.2f}" y="{py0 + ph + 15:.2f}" text-anchor="middle" font-size="10" '
                     f'fill="#444444" font-family="{_SERIES_FONT}">{_fmt_tick(tick)}</text>')
    for tick in _ticks(y0, y1):
        y = sy(tick)
        parts.append(f'<line x1="{px0:.2f}" y1="{y:.2f}" x2="{px0 + pw:.2f}" y2="{y:.2f}" '
                     f'stroke="#eeeeee" stroke-width="1"/>')
        parts.append(f'<text x="{px0 - 6:.2f}" y="{y + 3.5:.2f}" text-anchor="end" font-size="10" '
                     f'fill="#444444" font-family="{_SERIES_FONT}">{_fmt_tick(tick)}</text>')

    parts.append(f'<rect x="{px0:.2f}" y="{py0:.2f}" width="{pw:.2f}" height="{ph:.2f}" fill="none" '
                 f'stroke="#999999" stroke-width="1"/>')
    parts.append(f'<text x="{px0 + pw / 2:.2f}" y="{oy + height - 8:.2f}" text-anchor="middle" '
                 f'font-size="11" fill="#333333" font-family="{_SERIES_FONT}">'
                 f'{html.escape(str(panel["xlabel"]))}</text>')
    parts.append(f'<text x="{ox + 16:.2f}" y="{py0 + ph / 2:.2f}" text-anchor="middle" font-size="11" '
                 f'fill="#333333" font-family="{_SERIES_FONT}" '
                 f'transform="rotate(-90 {ox + 16:.2f} {py0 + ph / 2:.2f})">'
                 f'{html.escape(str(panel["ylabel"]))}</text>')

    for label, xs, ys, color, dashed in series:
        xs_ds, ys_ds = _downsample(xs, ys, _DEFAULT_MAX_POINTS)
        points = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs_ds, ys_ds))
        dash = ' stroke-dasharray="6,3"' if dashed else ""
        parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.4"{dash}/>')

    legend_lines = min(len(series), 8)
    if legend_lines:
        legend_h = legend_lines * 14.0 + 8.0
        legend_w = 150.0
        parts.append(f'<rect x="{px0 + 6:.2f}" y="{py0 + 6:.2f}" width="{legend_w:.2f}" '
                     f'height="{legend_h:.2f}" fill="#ffffff" fill-opacity="0.82" stroke="#dddddd"/>')
        for item_index, (label, _xs, _ys, color, dashed) in enumerate(series[:legend_lines]):
            y = py0 + 21.0 + item_index * 14.0
            dash = ' stroke-dasharray="6,3"' if dashed else ""
            parts.append(f'<line x1="{px0 + 12:.2f}" y1="{y:.2f}" x2="{px0 + 32:.2f}" y2="{y:.2f}" '
                         f'stroke="{color}" stroke-width="1.8"{dash}/>')
            parts.append(f'<text x="{px0 + 38:.2f}" y="{y + 4:.2f}" font-size="10" fill="#333333" '
                         f'font-family="{_SERIES_FONT}">{html.escape(str(label))}</text>')
    return "".join(parts)


def _plot_with_svg(panels: Sequence[Panel], path: str, title: str,
                   columns: int = 3, panel_size: Tuple[float, float] = (430.0, 300.0)) -> str:
    """纯标准库 SVG 渲染（matplotlib 不可用时的降级方案）。"""
    panel_w, panel_h = panel_size
    gap = 16.0
    header_h = 46.0
    rows = int(math.ceil(len(panels) / columns))
    width = columns * panel_w + (columns + 1) * gap
    height = header_h + rows * panel_h + (rows + 1) * gap

    body: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:.0f}" height="{height:.0f}" '
        f'viewBox="0 0 {width:.0f} {height:.0f}">',
        f'<rect width="{width:.0f}" height="{height:.0f}" fill="#fafafa"/>',
        f'<text x="{width / 2:.1f}" y="30" text-anchor="middle" font-size="18" font-weight="bold" '
        f'fill="#111111" font-family="{_SERIES_FONT}">{html.escape(title)}</text>',
    ]
    for i, panel in enumerate(panels):
        row, col = divmod(i, columns)
        ox = gap + col * (panel_w + gap)
        oy = header_h + gap + row * (panel_h + gap)
        body.append(_render_panel_svg(panel, ox, oy, panel_w, panel_h))
    body.append("</svg>")

    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fp:
        fp.write("\n".join(body))
    return path


# ---------------------------------------------------------------- matplotlib 后端
def _pick_cjk_font() -> Optional[str]:
    """挑选一个可用的中文字体，避免图上中文变成方框。"""
    try:  # pragma: no cover - 取决于运行环境
        from matplotlib import font_manager
    except Exception:
        return None
    available = {font.name for font in font_manager.fontManager.ttflist}
    for candidate in (
        "Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC",
        "WenQuanYi Zen Hei", "PingFang SC", "Arial Unicode MS",
    ):
        if candidate in available:
            return candidate
    return None


def _plot_with_matplotlib(panels: Sequence[Panel], before: Any, after: Any, path: str,
                          title: str, show: bool, dpi: int) -> str:
    """matplotlib 渲染：在公共子图基础上额外增加 3D 轨迹视图。"""
    import matplotlib
    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    font = _pick_cjk_font()
    if font:
        matplotlib.rcParams["font.sans-serif"] = [font]
    matplotlib.rcParams["axes.unicode_minus"] = False

    columns = 3
    total = len(panels) + 1  # +1 为 3D 视图
    rows = int(math.ceil(total / columns))
    figure = plt.figure(figsize=(5.4 * columns, 2.9 * rows), dpi=dpi)
    figure.suptitle(title, fontsize=16)

    positions_before = _positions(before)
    positions_after = _positions(after)
    axis3d = figure.add_subplot(rows, columns, 1, projection="3d")
    axis3d.plot(
        [p[0] for p in positions_before], [p[1] for p in positions_before],
        [p[2] for p in positions_before], color=COLOR_RAW, linestyle="--", linewidth=1.0,
        label="规划结果(原始)",
    )
    axis3d.plot(
        [p[0] for p in positions_after], [p[1] for p in positions_after],
        [p[2] for p in positions_after], color=COLOR_SMOOTHED, linewidth=1.4,
        label="中值滤波平滑后",
    )
    axis3d.set_title("3D 轨迹对比", fontsize=11)
    axis3d.set_xlabel("X (mm)", fontsize=8)
    axis3d.set_ylabel("Y (mm)", fontsize=8)
    axis3d.set_zlabel("Z (mm)", fontsize=8)
    axis3d.tick_params(labelsize=7)
    axis3d.legend(fontsize=8, loc="upper left")

    for offset, panel in enumerate(panels, start=2):
        axes = figure.add_subplot(rows, columns, offset)
        for label, xs, ys, color, dashed in panel["series"]:
            axes.plot(xs, ys, color=color, linestyle="--" if dashed else "-",
                      linewidth=1.1, label=label)
        axes.set_title(str(panel["title"]), fontsize=11)
        axes.set_xlabel(str(panel["xlabel"]), fontsize=9)
        axes.set_ylabel(str(panel["ylabel"]), fontsize=9)
        axes.grid(True, alpha=0.3)
        axes.tick_params(labelsize=8)
        axes.legend(fontsize=8, loc="best")

    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    directory = os.path.dirname(os.path.abspath(path))
    if directory:
        os.makedirs(directory, exist_ok=True)
    figure.savefig(path, dpi=dpi)
    if show:  # pragma: no cover - 交互式展示
        plt.show()
    plt.close(figure)
    return path


# ---------------------------------------------------------------------- 对外接口
def plot_comparison(
    before: Any,
    after: Any,
    out_dir: Optional[str] = None,
    prefix: str = "smoothing",
    backend: str = "auto",
    show: bool = False,
    dpi: int = 140,
    title: Optional[str] = None,
) -> List[str]:
    """生成"中值滤波平滑前后"对比图。

    :param before: 原始路径规划结果（具备 ``positions`` 属性即可）
    :param after:  平滑后结果
    :param out_dir: 输出目录，默认 ``results``
    :param prefix:  文件名前缀，默认 ``smoothing``
    :param backend: ``"auto"``（有 matplotlib 用 PNG，否则用 SVG）/
                    ``"matplotlib"``（强制 PNG）/ ``"svg"``（强制纯标准库 SVG）
    :param show:    是否弹窗显示（仅 matplotlib 后端有效）
    :param dpi:     图像分辨率
    :returns:       生成的文件路径列表
    """
    if backend not in ("auto", "matplotlib", "svg"):
        raise ValueError(f"backend 必须是 auto / matplotlib / svg，当前为 {backend!r}")

    panels = build_panels(before, after)
    out_dir = out_dir or "results"
    os.makedirs(out_dir, exist_ok=True)
    figure_title = title or "焊接路径规划结果：中值滤波平滑前后对比"

    if backend in ("auto", "matplotlib"):
        if not matplotlib_available():
            if backend == "matplotlib":
                raise RuntimeError("当前环境未安装 matplotlib，请改用 backend='svg' 或安装 matplotlib")
        else:
            png_path = os.path.join(out_dir, f"{prefix}_comparison.png")
            return [_plot_with_matplotlib(panels, before, after, png_path,
                                          figure_title, show, dpi)]

    svg_path = os.path.join(out_dir, f"{prefix}_comparison.svg")
    return [_plot_with_svg(panels, svg_path, figure_title)]

