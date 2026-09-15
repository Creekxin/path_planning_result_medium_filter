"""命令行入口：对焊接路径规划结果做中值滤波平滑，并输出结果与对比图。

用法示例::

    # 基本用法（默认窗口 5 点，边界 nearest）
    python main.py --input data/sample_welding_path.json --output results

    # 指定窗口 / 迭代次数 / 端点保护 / 弧长重采样
    python main.py -i data/sample_welding_path.csv -o results \\
        --window 7 --passes 2 --preserve-endpoints 2 --resample-spacing 1.0

    # 只算不平滑、不出图（用于批量脚本）
    python main.py -i data/sample_welding_path.json --no-plot

输出文件（输出目录 ``--output``）::

    <prefix>_path.json     平滑后的完整结果（位置已滤波，姿态/工艺参数保持原值）
    <prefix>_path.csv      同上，CSV 形式
    <prefix>_metrics.json  平滑效果指标
    <prefix>_comparison.png / .svg   平滑前后对比图
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Dict, List, Optional, Sequence

import data_io  # noqa: F401  (对外暴露 data_io，便于脚本内联使用)
import metrics as metrics_module
from data_io import load_trajectory, save_csv, save_json
from median_filter import BOUNDARY_MODES
from smoother import SmoothConfig, WeldingPathSmoother
from visualize import plot_comparison

__all__ = ["build_parser", "run", "main"]


def ensure_utf8_output() -> None:
    """保证控制台输出不会因为编码问题崩溃或乱码。

    中文 Windows 控制台默认使用 GBK（cp936），能正常输出中文，因此保留原编码；
    只有当当前编码无法表示中文/常用符号时，才把输出流切到 UTF-8。
    """
    probe = "焊接路径规划-中值滤波平滑 Δπ"
    for stream in (sys.stdout, sys.stderr):
        if not hasattr(stream, "reconfigure"):
            continue
        encoding = getattr(stream, "encoding", None) or "utf-8"
        try:
            probe.encode(encoding, errors="strict")
        except Exception:
            stream.reconfigure(encoding="utf-8", errors="replace")
        else:
            stream.reconfigure(errors="replace")


def build_parser() -> argparse.ArgumentParser:
    """构造命令行参数解析器。"""
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="使用中值滤波对焊接路径规划结果做平滑（只平滑位置，姿态与工艺参数不变）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-i", "--input", required=True,
                        help="路径规划结果文件（.json / .csv / .txt）")
    parser.add_argument("-o", "--output", default="results", help="输出目录")
    parser.add_argument("--prefix", default="smoothing", help="输出文件名前缀")
    parser.add_argument("-w", "--window", type=int, default=5,
                        help="中值滤波窗口长度（点数，自动规范化为奇数）")
    parser.add_argument("-p", "--passes", type=int, default=1, help="中值滤波迭代次数")
    parser.add_argument("--boundary", default="nearest", choices=list(BOUNDARY_MODES),
                        help="边界处理方式")
    parser.add_argument("--preserve-endpoints", type=int, default=0,
                        help="首尾各保留不参与平滑的原始点数（起弧/收弧点保护）")
    parser.add_argument("--resample-spacing", type=float, default=None,
                        help="弧长重采样间距（与位置同单位）；给定后窗口对应固定弧长")
    parser.add_argument("--backend", default="auto", choices=("auto", "matplotlib", "svg"),
                        help="绘图后端，auto 表示有 matplotlib 用 PNG、否则用 SVG")
    parser.add_argument("--no-plot", action="store_true", help="不生成对比图")
    parser.add_argument("--show", action="store_true", help="生成图片后弹窗显示（仅 matplotlib）")
    parser.add_argument("-q", "--quiet", action="store_true", help="只输出结果文件路径")
    return parser


def run(args: argparse.Namespace) -> Dict[str, object]:
    """执行一次平滑流程，返回结果字典（便于测试与二次集成）。"""
    trajectory = load_trajectory(args.input)
    config = SmoothConfig(
        window=args.window,
        boundary=args.boundary,
        passes=args.passes,
        preserve_endpoints=args.preserve_endpoints,
        resample_spacing=args.resample_spacing,
    )
    smoother = WeldingPathSmoother(config=config)
    smoothed = smoother.smooth(trajectory)

    os.makedirs(args.output, exist_ok=True)
    json_path = save_json(smoothed, os.path.join(args.output, f"{args.prefix}_path.json"))
    csv_path = save_csv(smoothed, os.path.join(args.output, f"{args.prefix}_path.csv"))

    report = metrics_module.evaluate(trajectory, smoothed)
    report["config"] = config.to_dict()
    report["input_file"] = os.path.abspath(args.input)
    metrics_path = os.path.join(args.output, f"{args.prefix}_metrics.json")
    with open(metrics_path, "w", encoding="utf-8", newline="\n") as fp:
        json.dump(report, fp, ensure_ascii=False, indent=2)

    figure_paths: List[str] = []
    if not args.no_plot:
        figure_paths = plot_comparison(
            trajectory, smoothed, out_dir=args.output, prefix=args.prefix,
            backend=args.backend, show=args.show,
        )

    if not args.quiet:
        print(smoother.summary())
        print(f"输入文件            : {os.path.abspath(args.input)}")
        print(f"采样点数量          : {trajectory.n_points}")
        print(metrics_module.format_report(report))
        print("输出文件：")
        for path in [json_path, csv_path, metrics_path] + figure_paths:
            print(f"  - {path}")

    return {
        "trajectory": trajectory,
        "smoothed": smoothed,
        "metrics": report,
        "files": [json_path, csv_path, metrics_path] + figure_paths,
        "smoother": smoother,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    """命令行主函数，返回进程退出码。"""
    ensure_utf8_output()
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except FileNotFoundError as exc:
        print(f"[错误] 找不到输入文件：{exc}", file=sys.stderr)
        return 2
    except (ValueError, TypeError, RuntimeError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
