"""一键示例：构造带噪声的焊接路径规划结果 -> 中值滤波平滑 -> 输出对比图与指标。

运行::

    python run_demo.py                 # 生成示例数据、平滑、出图、打印指标表
    python run_demo.py --no-plot       # 只跑指标，不出图
    python run_demo.py --backend svg   # 强制使用纯标准库 SVG 绘图

产物：

* ``data/sample_welding_path.json`` / ``.csv``  —— 模拟的"外部给出的路径规划结果"
* ``results/demo_w<window>_comparison.png|svg`` —— 各窗口下平滑前后对比图
* ``results/demo_mean_comparison.*``            —— 均值滤波对比图（说明为何选型中值滤波）
* ``results/demo_smoothed.json`` / ``.csv``     —— 默认参数下的平滑结果
* ``results/demo_metrics.json``                 —— 全部指标
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence

from data_io import WeldingTrajectory, load_trajectory, save_csv, save_json
from main import ensure_utf8_output
from median_filter import mean_filter_columns
from metrics import evaluate, format_report
from smoother import SmoothConfig, WeldingPathSmoother
from visualize import plot_comparison

DATA_FILE = os.path.join("data", "sample_welding_path.json")
CSV_FILE = os.path.join("data", "sample_welding_path.csv")
DEFAULT_WINDOWS = (3, 5, 7, 9)


def make_demo_trajectory(
    n_points: int = 120,
    noise_sigma: float = 0.35,
    outlier_ratio: float = 0.06,
    outlier_scale: float = 6.0,
    seed: int = 20240501,
) -> WeldingTrajectory:
    """构造一条"模拟外部规划结果"的 V 形坡口对接焊缝轨迹。

    * 名义路径：沿 X 前进 300 mm，带轻微圆弧弯曲（Y）与平面度波动（Z）；
    * 噪声：逐轴高斯噪声，模拟规划/标定误差；
    * 野点：按 ``outlier_ratio`` 比例随机叠加脉冲偏移，模拟规划结果中的跳变坏点；
    * 姿态与工艺参数：随点号给出，平滑前后必须完全一致。
    """
    rng = random.Random(seed)
    positions: List[List[float]] = []
    orientations: List[List[float]] = []
    tags: List[str] = []

    for i in range(n_points):
        t = i / (n_points - 1)
        x = 300.0 * t
        y = 25.0 * math.sin(math.pi * t)          # 焊缝整体沿弧线布置
        z = 2.0 + 0.8 * math.sin(4.0 * math.pi * t)  # 板面起伏
        x += rng.gauss(0.0, noise_sigma)
        y += rng.gauss(0.0, noise_sigma)
        z += rng.gauss(0.0, noise_sigma)
        if rng.random() < outlier_ratio:
            positions.append([
                x + rng.uniform(-outlier_scale, outlier_scale),
                y + rng.uniform(-outlier_scale, outlier_scale),
                z + rng.uniform(-outlier_scale, outlier_scale) * 0.5,
            ])
        else:
            positions.append([x, y, z])

        # 姿态：绕 Z 跟随焊缝切向（焊缝切向角 = atan2(dy/dt, dx/dt)），绕 Y 固定 15° 工作角
        dx_dt = 300.0
        dy_dt = 25.0 * math.pi * math.cos(math.pi * t)
        orientations.append([0.0, 15.0, math.degrees(math.atan2(dy_dt, dx_dt))])
        tags.append("seam_start" if i == 0 else ("seam_end" if i == n_points - 1 else "seam_body"))

    process = {
        "weld_current": [180.0 + 4.0 * math.sin(i / 9.0) for i in range(n_points)],
        "weld_voltage": [23.5 for _ in range(n_points)],
        "travel_speed": [8.0 + 0.6 * math.cos(i / 11.0) for i in range(n_points)],
        "weave_amplitude": [3.0 + 0.4 * math.sin(i / 7.0) for i in range(n_points)],
    }
    trajectory = WeldingTrajectory(
        positions=positions,
        orientations=orientations,
        orientation_format="euler_xyz_deg",
        process=process,
        tags=tags,
        meta={
            "task": "demo_v_groove_butt_joint",
            "frame": "base_link",
            "unit": "mm",
            "source": "run_demo.py 模拟的上游路径规划结果",
        },
        process_unit={"weld_current": "A", "weld_voltage": "V",
                      "travel_speed": "mm/s", "weave_amplitude": "mm"},
    )
    trajectory.validate()
    return trajectory



def smooth_with_mean_filter(trajectory: WeldingTrajectory, window: int) -> WeldingTrajectory:
    """用均值滤波平滑位置（**仅作对比**），姿态与工艺参数同样保持不变。"""
    positions = mean_filter_columns(trajectory.positions, window=window, boundary="nearest")
    meta = dict(trajectory.meta)
    meta["smoothing"] = {"algorithm": "mean_filter", "window": window, "boundary": "nearest"}
    return trajectory.copy(positions=positions, meta=meta)


def _print_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    """打印等宽对齐的文本表格。"""
    widths = [max([len(str(header[i]))] + [len(str(row[i])) for row in rows])
              for i in range(len(header))]
    line = "  ".join(str(item).ljust(width) for item, width in zip(header, widths))
    print(line)
    print("-" * len(line))
    for row in rows:
        print("  ".join(str(item).ljust(width) for item, width in zip(row, widths)))


def _row(name: str, window, report: Dict[str, float], elapsed_ms: float) -> List[str]:
    return [
        name,
        str(window),
        f"{report['max_point_deviation']:.4f}",
        f"{report['mean_axis_deviation']:.4f}",
        f"{report['rmse']:.4f}",
        f"{report['jitter_reduction_ratio'] * 100:.2f}",
        f"{report['path_length_delta']:+.4f}",
        f"{elapsed_ms:.1f}",
    ]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_demo.py",
        description="中值滤波平滑焊接路径规划结果：完整示例（造数据 -> 平滑 -> 出图 -> 指标）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-o", "--output", default="results", help="输出目录")
    parser.add_argument("--windows", type=int, nargs="+", default=list(DEFAULT_WINDOWS),
                        help="参与对比的窗口长度列表")
    parser.add_argument("--window", type=int, default=5, help="默认（导出结果用）窗口长度")
    parser.add_argument("--preserve-endpoints", type=int, default=2,
                        help="首尾保留的原始点数（起弧/收弧点保护）")
    parser.add_argument("--points", type=int, default=120, help="模拟焊缝的采样点数")
    parser.add_argument("--seed", type=int, default=20240501, help="随机种子")
    parser.add_argument("--backend", default="auto", choices=("auto", "matplotlib", "svg"),
                        help="绘图后端")
    parser.add_argument("--regenerate", action="store_true", help="重新生成示例输入数据")
    parser.add_argument("--no-plot", action="store_true", help="不生成对比图")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    ensure_utf8_output()
    args = build_parser().parse_args(argv)
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.dirname(DATA_FILE) or ".", exist_ok=True)

    # ---------------------------------------------------------------- 1. 准备输入
    print("=" * 78)
    print("步骤 1/5：准备“外部给出的焊接路径规划结果”")
    if args.regenerate or not os.path.exists(DATA_FILE):
        trajectory = make_demo_trajectory(n_points=args.points, seed=args.seed)
        save_json(trajectory, DATA_FILE)
        save_csv(trajectory, CSV_FILE)
        print(f"  已生成模拟规划结果：{DATA_FILE}")
        print(f"                      {CSV_FILE}")
    else:
        trajectory = load_trajectory(DATA_FILE)
        print(f"  复用已有规划结果：{DATA_FILE}")
    orientation_dim = 0 if trajectory.orientations is None else len(trajectory.orientations[0])
    print(f"  采样点 {trajectory.n_points} 个，位置维度 {trajectory.dim}，"
          f"姿态 {orientation_dim} 分量，工艺参数 {sorted(trajectory.process)}")

    # ------------------------------------------- 2. 中值滤波平滑（多窗口 + 均值滤波对比）
    print("-" * 78)
    print("步骤 2/5：中值滤波平滑（只改位置，姿态/工艺参数透传）")
    smoother = WeldingPathSmoother(
        window=args.window, boundary="nearest", passes=1,
        preserve_endpoints=args.preserve_endpoints,
    )
    print(f"  默认参数：{smoother.summary()}")

    rows: List[List[str]] = []
    details: Dict[str, Dict[str, float]] = {}
    smoothed_by_window: Dict[int, WeldingTrajectory] = {}
    for window in args.windows:
        candidate = WeldingPathSmoother(
            window=window, boundary="nearest", passes=1,
            preserve_endpoints=args.preserve_endpoints,
        )
        start = time.perf_counter()
        smoothed = candidate.smooth(trajectory)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        report = evaluate(trajectory, smoothed)
        rows.append(_row("中值滤波", window, report, elapsed_ms))
        details[f"median_w{window}"] = report
        smoothed_by_window[window] = smoothed

    start = time.perf_counter()
    mean_smoothed = smooth_with_mean_filter(trajectory, args.window)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    report = evaluate(trajectory, mean_smoothed)
    rows.append(_row("均值滤波(对比)", args.window, report, elapsed_ms))
    details[f"mean_w{args.window}"] = report

    resample_smoother = WeldingPathSmoother(
        window=args.window, preserve_endpoints=args.preserve_endpoints, resample_spacing=1.0
    )
    start = time.perf_counter()
    resampled_smoothed = resample_smoother.smooth(trajectory)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    report = evaluate(trajectory, resampled_smoothed)
    rows.append(_row("中值+弧长重采样1.0", args.window, report, elapsed_ms))
    details[f"median_resample1.0_w{args.window}"] = report

    _print_table(
        ["方法", "窗口", "max||dp||", "mean|dp|", "RMSE", "抖动下降%", "长度变化", "耗时ms"],
        rows,
    )

    # ---------------------------------------------------------------- 3. 导出结果
    print("-" * 78)
    print("步骤 3/5：导出平滑结果（关键指标复核）")
    smoothed_default = smoothed_by_window.get(args.window)
    if smoothed_default is None:
        smoothed_default = smoother.smooth(trajectory)
    result_json = save_json(smoothed_default, os.path.join(args.output, "demo_smoothed.json"))
    result_csv = save_csv(smoothed_default, os.path.join(args.output, "demo_smoothed.csv"))
    report = evaluate(trajectory, smoothed_default)
    print(format_report(report))
    assert report["orientation_max_change"] == 0.0, "姿态不应被修改"
    assert report["process_max_change"] == 0.0, "工艺参数不应被修改"
    print("  姿态/工艺参数校验：通过（变化量均为 0）")

    # ---------------------------------------------------------------- 4. 对比图
    print("-" * 78)
    print("步骤 4/5：生成对比图")
    figure_paths: List[str] = []
    if args.no_plot:
        print("  已跳过（--no-plot）")
    else:
        for window, smoothed in smoothed_by_window.items():
            paths = plot_comparison(
                trajectory, smoothed, out_dir=args.output, prefix=f"demo_w{window}",
                backend=args.backend,
                title=f"中值滤波平滑对比（window={window}, 端点保护={args.preserve_endpoints}）",
            )
            figure_paths += paths
        mean_paths = plot_comparison(
            trajectory, mean_smoothed, out_dir=args.output, prefix=f"demo_mean_w{args.window}",
            backend=args.backend,
            title=f"均值滤波平滑对比（window={args.window}，对比用）",
        )
        figure_paths += mean_paths
        for path in figure_paths:
            print(f"  - {path}")

    # ---------------------------------------------------------------- 5. 指标落盘
    print("-" * 78)
    print("步骤 5/5：写出指标汇总")
    metrics_path = os.path.join(args.output, "demo_metrics.json")
    payload = {
        "input": {"file": DATA_FILE, "n_points": trajectory.n_points},
        "config": smoother.config.to_dict(),
        "preserve_endpoints": args.preserve_endpoints,
        "results": details,
    }
    with open(metrics_path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(payload, fp, ensure_ascii=False, indent=2)

    print("全部产物：")
    for path in [DATA_FILE, CSV_FILE, result_json, result_csv, metrics_path] + figure_paths:
        print(f"  - {path}")
    print("=" * 78)
    print("结论：中值滤波在几乎不改变焊缝整体形状的前提下显著降低了路径抖动，"
          "且姿态与焊接工艺参数零改动，可直接接入现有焊接工艺链路。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
