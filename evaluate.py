"""
Evaluation comparison script
评估比较脚本

This script compares results across different models and configurations,
generates degradation curves, and produces final analysis reports.

本脚本比较不同模型和配置的结果，生成下降曲线，并生成最终分析报告。

Usage / 用法:
    python evaluate.py
    python evaluate.py --results_dir results
"""

import argparse
import json
import os
import sys
import numpy as np
from typing import Dict, List, Optional

# Add project root to path / 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from analysis.degradation_curve import DegradationCurveAnalyzer
from analysis.failure_modes import FailureModeAnalyzer
from analysis.report_generator import ReportGenerator


def load_results(results_dir: str) -> Optional[Dict]:
    """
    Load evaluation results from directory.
    从目录加载评估结果。

    Args / 参数:
        results_dir: Results directory / 结果目录

    Returns / 返回:
        Results dictionary or None / 结果字典或None
    """
    raw_path = os.path.join(results_dir, 'raw_results.json')
    if os.path.exists(raw_path):
        with open(raw_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return None


def compare_models(results_by_model: Dict[str, Dict]) -> Dict:
    """
    Compare degradation across models.
    跨模型比较下降。

    Args / 参数:
        results_by_model: Results per model / 每模型结果

    Returns / 返回:
        Comparison results / 比较结果
    """
    comparison = {}

    for model_name, results in results_by_model.items():
        summary = results.get('summary', {})
        comparison[model_name] = {
            'mean_drop': summary.get('mean_relative_drop', 0),
            'max_drop': summary.get('max_relative_drop', 0),
            'aptitude_loss': summary.get('mean_aptitude_loss', 0),
            'unreliability_increase': summary.get('mean_unreliability_increase', 0),
        }

    return comparison


def run_evaluation_analysis(args):
    """
    Run evaluation analysis on existing results.
    对现有结果运行评估分析。

    Args / 参数:
        args: Command line arguments / 命令行参数
    """
    print("=" * 70)
    print("Evaluation Analysis / 评估分析")
    print("=" * 70)

    # Load results / 加载结果
    results = load_results(args.results_dir)

    if results is None:
        print(f"No results found in {args.results_dir}")
        print(f"Run 'python run_evaluation.py' first.")
        print(f"未在{args.results_dir}中找到结果")
        print(f"请先运行'python run_evaluation.py'。")
        return

    # Print summary / 打印摘要
    report_gen = ReportGenerator(
        output_dir=os.path.join(args.results_dir, 'reports')
    )
    report_gen.print_summary(results)

    # Degradation analysis / 下降分析
    print("\n--- Degradation Curve Analysis / 下降曲线分析 ---")
    curve_analyzer = DegradationCurveAnalyzer(
        output_dir=os.path.join(args.results_dir, 'plots')
    )

    per_task = results.get('per_task', {})
    degradation_report = curve_analyzer.generate_degradation_report(per_task)

    print(f"Tasks analyzed: {degradation_report['summary'].get('n_tasks_analyzed', 0)}")
    print(f"Mean relative drop: {degradation_report['summary'].get('mean_relative_drop', 0):.3f}")

    # Plot curves / 绘制曲线
    curve_analyzer.plot_degradation_curves(per_task)

    # Generate reports / 生成报告
    print("\n--- Generating Reports / 生成报告 ---")
    report_gen.generate_markdown_report(results)
    report_gen.generate_json_report(results)

    # Task-level analysis / 任务级分析
    print("\n--- Task-Level Analysis / 任务级分析 ---")
    for task_name, task_results in per_task.items():
        degradation = task_results.get('degradation', {})
        scores = degradation.get('scores', [])
        turns = [1] + degradation.get('turn_counts', [])

        if scores:
            print(f"\n  {task_name}:")
            print(f"    Single-turn: {scores[0]:.3f}")
            for t, s in zip(turns[1:], scores[1:]):
                print(f"    {t} turns: {s:.3f} (drop: {scores[0]-s:.3f})")

            # Check monotonicity / 检查单调性
            is_monotonic = all(
                scores[i] >= scores[i+1] for i in range(len(scores)-1)
            )
            print(f"    Monotonic degradation: {is_monotonic}")

    print(f"\n{'=' * 70}")
    print("Analysis complete / 分析完成")
    print(f"{'=' * 70}")


def main():
    """Main entry point. 主入口点。"""
    parser = argparse.ArgumentParser(
        description="Analyze evaluation results / 分析评估结果"
    )
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Results directory / 结果目录')

    args = parser.parse_args()
    run_evaluation_analysis(args)


if __name__ == "__main__":
    main()
