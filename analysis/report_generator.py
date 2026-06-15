"""
Report generator for evaluation results
评估结果的报告生成器

This module generates comprehensive summary reports from evaluation results,
including statistics tables, degradation summaries, and failure mode analysis.

本模块从评估结果生成综合摘要报告，包括统计表、下降摘要和失败模式分析。
"""

import json
import os
import numpy as np
from typing import Dict, List, Optional
from datetime import datetime


class ReportGenerator:
    """
    Generate evaluation reports in various formats.
    以各种格式生成评估报告。

    Supported formats / 支持的格式:
    - Markdown / Markdown
    - JSON / JSON
    - Plain text / 纯文本
    """

    def __init__(self, output_dir: str = "results/reports"):
        """
        Initialize report generator.
        初始化报告生成器。

        Args / 参数:
            output_dir: Directory for saving reports / 保存报告的目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_markdown_report(
        self,
        results: Dict,
        filename: str = "evaluation_report.md",
    ) -> str:
        """
        Generate a Markdown report.
        生成Markdown报告。

        Args / 参数:
            results: Evaluation results / 评估结果
            filename: Output filename / 输出文件名

        Returns / 返回:
            Path to saved report / 保存报告的路径
        """
        lines = []
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Header / 头部
        lines.append("# Multi-Turn Evaluation Report / 多轮评估报告")
        lines.append(f"\n**Generated:** {timestamp}")
        lines.append("")

        # Summary / 摘要
        summary = results.get('summary', {})
        lines.append("## Summary / 摘要")
        lines.append("")
        lines.append(f"| Metric / 指标 | Value / 值 |")
        lines.append(f"|---|---|")
        lines.append(f"| Mean Relative Drop / 平均相对下降 | {summary.get('mean_relative_drop', 0):.1%} |")
        lines.append(f"| Max Relative Drop / 最大相对下降 | {summary.get('max_relative_drop', 0):.1%} |")
        lines.append(f"| Mean Aptitude Loss / 平均能力损失 | {summary.get('mean_aptitude_loss', 0):.3f} |")
        lines.append(f"| Mean Unreliability Increase / 平均不可靠性增加 | {summary.get('mean_unreliability_increase', 0):.3f} |")
        lines.append(f"| Tasks Evaluated / 评估的任务 | {summary.get('n_tasks', 0)} |")
        lines.append(f"| Elapsed Time / 耗时 | {results.get('summary', {}).get('elapsed_seconds', 0):.1f}s |")
        lines.append("")

        # Per-task results / 每任务结果
        per_task = results.get('per_task', {})
        if per_task:
            lines.append("## Per-Task Results / 每任务结果")
            lines.append("")
            lines.append("| Task / 任务 | Single-Turn / 单轮 | Multi-Turn Best / 多轮最佳 | Multi-Turn Worst / 多轮最差 | Drop / 下降 |")
            lines.append("|---|---|---|---|---|")

            for task_name, task_results in per_task.items():
                single = task_results.get('single_turn', {}).get('mean_score', 0)
                multi = task_results.get('multi_turn', {})

                multi_scores = [
                    v.get('mean_score', 0) for v in multi.values()
                    if isinstance(v, dict)
                ]
                best = max(multi_scores) if multi_scores else 0
                worst = min(multi_scores) if multi_scores else 0
                drop = (single - worst) / single if single > 0 else 0

                lines.append(f"| {task_name} | {single:.3f} | {best:.3f} | {worst:.3f} | {drop:.1%} |")

            lines.append("")

        # Degradation curves / 下降曲线
        lines.append("## Degradation by Turn Count / 按轮次数的下降")
        lines.append("")

        for task_name, task_results in per_task.items():
            degradation = task_results.get('degradation', {})
            turns = [1] + degradation.get('turn_counts', [])
            scores = degradation.get('scores', [])

            if turns and scores:
                lines.append(f"### {task_name}")
                lines.append("")
                lines.append("| Turn / 轮次 | Score / 分数 | Drop / 下降 |")
                lines.append("|---|---|---|")

                for t, s in zip(turns, scores):
                    drop_from_single = scores[0] - s
                    lines.append(f"| {t} | {s:.3f} | {drop_from_single:.3f} |")

                lines.append("")

        # Key findings / 关键发现
        lines.append("## Key Findings / 关键发现")
        lines.append("")

        mean_drop = summary.get('mean_relative_drop', 0)
        if mean_drop > 0.3:
            lines.append(f"- **Significant degradation**: Mean {mean_drop:.1%} drop across tasks")
            lines.append(f"- **显著下降**：跨任务平均{mean_drop:.1%}下降")
        elif mean_drop > 0.1:
            lines.append(f"- **Moderate degradation**: Mean {mean_drop:.1%} drop across tasks")
            lines.append(f"- **中度下降**：跨任务平均{mean_drop:.1%}下降")
        else:
            lines.append(f"- **Minor degradation**: Mean {mean_drop:.1%} drop across tasks")
            lines.append(f"- **轻微下降**：跨任务平均{mean_drop:.1%}下降")

        lines.append("")
        lines.append("---")
        lines.append("*Report generated by Multi-Turn Evaluation Framework*")
        lines.append("*报告由多轮评估框架生成*")

        # Save / 保存
        report_text = '\n'.join(lines)
        path = os.path.join(self.output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(report_text)

        print(f"Saved Markdown report to / 保存Markdown报告到: {path}")
        return path

    def generate_json_report(
        self,
        results: Dict,
        filename: str = "evaluation_report.json",
    ) -> str:
        """
        Generate a JSON report.
        生成JSON报告。

        Args / 参数:
            results: Evaluation results / 评估结果
            filename: Output filename / 输出文件名

        Returns / 返回:
            Path to saved report / 保存报告的路径
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'results': self._make_serializable(results),
        }

        path = os.path.join(self.output_dir, filename)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

        print(f"Saved JSON report to / 保存JSON报告到: {path}")
        return path

    def _make_serializable(self, obj):
        """
        Convert numpy types to Python native types for JSON serialization.
        将numpy类型转换为Python原生类型以进行JSON序列化。

        Args / 参数:
            obj: Object to convert / 要转换的对象

        Returns / 返回:
            Serializable object / 可序列化对象
        """
        if isinstance(obj, dict):
            return {k: self._make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._make_serializable(v) for v in obj]
        elif isinstance(obj, (np.integer,)):
            return int(obj)
        elif isinstance(obj, (np.floating,)):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return obj

    def print_summary(self, results: Dict):
        """
        Print a summary to console.
        将摘要打印到控制台。

        Args / 参数:
            results: Evaluation results / 评估结果
        """
        summary = results.get('summary', {})

        print("\n" + "=" * 70)
        print("EVALUATION SUMMARY / 评估总结")
        print("=" * 70)

        print(f"\nMean Relative Drop / 平均相对下降: {summary.get('mean_relative_drop', 0):.1%}")
        print(f"Max Relative Drop / 最大相对下降: {summary.get('max_relative_drop', 0):.1%}")
        print(f"Mean Aptitude Loss / 平均能力损失: {summary.get('mean_aptitude_loss', 0):.3f}")
        print(f"Mean Unreliability Increase / 平均不可靠性增加: {summary.get('mean_unreliability_increase', 0):.3f}")
        print(f"Tasks Evaluated / 评估的任务: {summary.get('n_tasks', 0)}")

        per_task = results.get('per_task', {})
        if per_task:
            print(f"\n{'Task':<25} {'Single':>8} {'Multi(best)':>12} {'Multi(worst)':>13} {'Drop':>8}")
            print("-" * 68)

            for task_name, task_results in per_task.items():
                single = task_results.get('single_turn', {}).get('mean_score', 0)
                multi = task_results.get('multi_turn', {})
                multi_scores = [
                    v.get('mean_score', 0) for v in multi.values()
                    if isinstance(v, dict)
                ]
                best = max(multi_scores) if multi_scores else 0
                worst = min(multi_scores) if multi_scores else 0
                drop = (single - worst) / single if single > 0 else 0

                print(f"{task_name:<25} {single:>8.3f} {best:>12.3f} {worst:>13.3f} {drop:>7.1%}")

        print("\n" + "=" * 70)


# Test the report generator / 测试报告生成器
if __name__ == "__main__":
    print("Testing Report Generator / 测试报告生成器")
    print("=" * 70)

    generator = ReportGenerator(output_dir="results/reports")

    # Mock results / 模拟结果
    mock_results = {
        'summary': {
            'mean_relative_drop': 0.39,
            'max_relative_drop': 0.52,
            'mean_aptitude_loss': 0.28,
            'mean_unreliability_increase': 0.11,
            'n_tasks': 3,
            'elapsed_seconds': 45.2,
        },
        'per_task': {
            'summarization': {
                'single_turn': {'mean_score': 0.85},
                'multi_turn': {
                    2: {'mean_score': 0.78},
                    4: {'mean_score': 0.65},
                    6: {'mean_score': 0.50},
                },
                'degradation': {
                    'turn_counts': [2, 4, 6],
                    'scores': [0.85, 0.78, 0.65, 0.50],
                },
            },
            'question_answering': {
                'single_turn': {'mean_score': 0.90},
                'multi_turn': {
                    2: {'mean_score': 0.82},
                    4: {'mean_score': 0.70},
                },
                'degradation': {
                    'turn_counts': [2, 4],
                    'scores': [0.90, 0.82, 0.70],
                },
            },
        },
    }

    # Generate reports / 生成报告
    generator.print_summary(mock_results)
    md_path = generator.generate_markdown_report(mock_results)
    json_path = generator.generate_json_report(mock_results)

    print(f"\nReports generated / 报告已生成:")
    print(f"  Markdown: {md_path}")
    print(f"  JSON: {json_path}")

    print("\nTest passed! / 测试通过！")
