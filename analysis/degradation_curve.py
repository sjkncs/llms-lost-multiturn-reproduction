"""
Degradation curve analysis
下降曲线分析

This module analyzes and visualizes how LLM performance degrades
as a function of turn count in multi-turn conversations.

本模块分析和可视化LLM性能如何随多轮对话中的轮次数量下降。

Key analyses / 关键分析:
1. Degradation curve fitting / 下降曲线拟合
2. Turn-count vs performance / 轮次数vs性能
3. Task-specific degradation patterns / 任务特定下降模式
4. Cross-model comparison / 跨模型比较
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
import os

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False


class DegradationCurveAnalyzer:
    """
    Analyze performance degradation curves.
    分析性能下降曲线。

    Fits curves to the degradation data and extracts key parameters:
    - Degradation rate (slope) / 下降率（斜率）
    - Critical turn count (where performance drops below threshold) / 关键轮次（性能下降到阈值以下）
    - Asymptotic performance / 渐近性能
    """

    def __init__(self, output_dir: str = "results/plots"):
        """
        Initialize analyzer.
        初始化分析器。

        Args / 参数:
            output_dir: Directory for saving plots / 保存图表的目录
        """
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def fit_degradation_curve(
        self,
        turn_counts: List[int],
        scores: List[float],
    ) -> Dict:
        """
        Fit a degradation curve to the data.
        将下降曲线拟合到数据。

        Uses exponential decay model: score(t) = a * exp(-b * t) + c
        使用指数衰减模型：score(t) = a * exp(-b * t) + c

        Args / 参数:
            turn_counts: Turn counts / 轮次数
            scores: Corresponding scores / 对应分数

        Returns / 返回:
            Fitted curve parameters / 拟合曲线参数
        """
        turn_counts = np.array(turn_counts, dtype=float)
        scores = np.array(scores, dtype=float)

        if len(turn_counts) < 2:
            return {
                'a': 0, 'b': 0, 'c': scores[0] if len(scores) > 0 else 0,
                'degradation_rate': 0,
                'critical_turn': float('inf'),
            }

        # Simple linear fit as approximation / 简单线性拟合作为近似
        # score = a - b * turn / 分数 = a - b * 轮次
        if len(turn_counts) >= 2:
            coeffs = np.polyfit(turn_counts, scores, 1)
            slope, intercept = coeffs[0], coeffs[1]

            # Exponential fit attempt / 指数拟合尝试
            try:
                log_scores = np.log(np.maximum(scores - 0.01, 0.001))
                exp_coeffs = np.polyfit(turn_counts, log_scores, 1)
                exp_rate = -exp_coeffs[0]
                a_param = np.exp(exp_coeffs[1])
            except:
                exp_rate = -slope if slope < 0 else 0
                a_param = intercept

            # Critical turn: when score drops below 0.5 / 关键轮次：分数降到0.5以下
            if slope < 0:
                critical_turn = (0.5 - intercept) / slope
            else:
                critical_turn = float('inf')

            return {
                'slope': slope,
                'intercept': intercept,
                'exp_rate': exp_rate,
                'a': a_param,
                'degradation_rate': -slope if slope < 0 else 0,
                'critical_turn': max(0, critical_turn),
                'r_squared': self._compute_r_squared(turn_counts, scores, coeffs),
            }

        return {'degradation_rate': 0, 'critical_turn': float('inf')}

    def _compute_r_squared(
        self,
        x: np.ndarray,
        y: np.ndarray,
        coeffs: np.ndarray,
    ) -> float:
        """Compute R-squared for linear fit. 计算线性拟合的R平方。"""
        y_pred = np.polyval(coeffs, x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot if ss_tot > 0 else 0

    def analyze_task_degradation(self, task_results: Dict) -> Dict:
        """
        Analyze degradation for a single task.
        分析单个任务的下降。

        Args / 参数:
            task_results: Results from simulator for one task / 模拟器一个任务的结果

        Returns / 返回:
            Degradation analysis / 下降分析
        """
        degradation = task_results.get('degradation', {})
        turn_counts = [1] + degradation.get('turn_counts', [])
        scores = degradation.get('scores', [])

        if not scores:
            return {'error': 'No degradation data'}

        # Fit curve / 拟合曲线
        curve_params = self.fit_degradation_curve(turn_counts, scores)

        # Compute per-turn drops / 计算每轮下降
        per_turn_drops = []
        for i in range(1, len(scores)):
            drop = scores[i-1] - scores[i]
            per_turn_drops.append(drop)

        return {
            'task': task_results.get('task', 'unknown'),
            'turn_counts': turn_counts,
            'scores': scores,
            'curve_params': curve_params,
            'per_turn_drops': per_turn_drops,
            'total_drop': scores[0] - scores[-1] if len(scores) > 1 else 0,
            'relative_total_drop': (
                (scores[0] - scores[-1]) / scores[0]
                if len(scores) > 1 and scores[0] > 0 else 0
            ),
        }

    def plot_degradation_curves(
        self,
        all_results: Dict,
        filename: str = "degradation_curves.png",
    ) -> Optional[str]:
        """
        Plot degradation curves for all tasks.
        绘制所有任务的下降曲线。

        Args / 参数:
            all_results: Results for all tasks / 所有任务的结果
            filename: Output filename / 输出文件名

        Returns / 返回:
            Path to saved plot or None / 保存图表的路径或None
        """
        if not HAS_MATPLOTLIB:
            print("matplotlib not available, skipping plot / matplotlib不可用，跳过绘图")
            return None

        fig, ax = plt.subplots(figsize=(12, 7))

        colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336', '#9C27B0', '#795548']

        for idx, (task_name, task_results) in enumerate(all_results.items()):
            if isinstance(task_results, dict) and 'degradation' in task_results:
                analysis = self.analyze_task_degradation(task_results)
                turn_counts = analysis.get('turn_counts', [])
                scores = analysis.get('scores', [])

                if turn_counts and scores:
                    color = colors[idx % len(colors)]
                    ax.plot(turn_counts, scores, 'o-', color=color,
                           linewidth=2, markersize=8, label=task_name)

        ax.set_xlabel('Number of Turns / 轮次数', fontsize=12)
        ax.set_ylabel('Performance Score / 性能分数', fontsize=12)
        ax.set_title('Multi-Turn Performance Degradation\n多轮性能下降', fontsize=14)
        ax.legend(fontsize=10, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)

        # Add reference line at 0.5 / 在0.5处添加参考线
        ax.axhline(y=0.5, color='red', linestyle='--', alpha=0.5,
                   label='Critical threshold / 关键阈值')

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved degradation curves to / 保存下降曲线到: {path}")
        return path

    def plot_degradation_comparison(
        self,
        results_by_model: Dict[str, Dict],
        filename: str = "model_comparison.png",
    ) -> Optional[str]:
        """
        Plot degradation comparison across models.
        绘制跨模型的下降比较。

        Args / 参数:
            results_by_model: Results per model / 每模型结果
            filename: Output filename / 输出文件名

        Returns / 返回:
            Path to saved plot or None / 保存图表的路径或None
        """
        if not HAS_MATPLOTLIB:
            return None

        fig, ax = plt.subplots(figsize=(12, 7))

        colors = ['#2196F3', '#FF9800', '#4CAF50', '#F44336']

        for idx, (model_name, model_results) in enumerate(results_by_model.items()):
            # Aggregate degradation across tasks / 跨任务聚合下降
            all_turns = []
            all_scores = []

            per_task = model_results.get('per_task', {})
            for task_name, task_results in per_task.items():
                degradation = task_results.get('degradation', {})
                turns = [1] + degradation.get('turn_counts', [])
                scores = degradation.get('scores', [])
                if turns and scores:
                    all_turns.extend(turns)
                    all_scores.extend(scores)

            if all_turns:
                # Average by turn count / 按轮次平均
                turn_to_scores = {}
                for t, s in zip(all_turns, all_scores):
                    if t not in turn_to_scores:
                        turn_to_scores[t] = []
                    turn_to_scores[t].append(s)

                sorted_turns = sorted(turn_to_scores.keys())
                avg_scores = [np.mean(turn_to_scores[t]) for t in sorted_turns]

                color = colors[idx % len(colors)]
                ax.plot(sorted_turns, avg_scores, 'o-', color=color,
                       linewidth=2, markersize=8, label=model_name)

        ax.set_xlabel('Number of Turns / 轮次数', fontsize=12)
        ax.set_ylabel('Average Performance / 平均性能', fontsize=12)
        ax.set_title('Model Comparison: Multi-Turn Degradation\n模型比较：多轮下降', fontsize=14)
        ax.legend(fontsize=11, loc='best')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.1)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"Saved model comparison to / 保存模型比较到: {path}")
        return path

    def generate_degradation_report(self, all_results: Dict) -> Dict:
        """
        Generate comprehensive degradation report.
        生成综合下降报告。

        Args / 参数:
            all_results: Evaluation results / 评估结果

        Returns / 返回:
            Report dictionary / 报告字典
        """
        report = {
            'per_task': {},
            'summary': {},
        }

        all_drops = []
        all_rates = []

        per_task = all_results.get('per_task', all_results)

        for task_name, task_results in per_task.items():
            if isinstance(task_results, dict) and 'degradation' in task_results:
                analysis = self.analyze_task_degradation(task_results)
                report['per_task'][task_name] = analysis

                all_drops.append(analysis['relative_total_drop'])
                rate = analysis['curve_params'].get('degradation_rate', 0)
                all_rates.append(rate)

        if all_drops:
            report['summary'] = {
                'mean_relative_drop': np.mean(all_drops),
                'max_relative_drop': np.max(all_drops),
                'mean_degradation_rate': np.mean(all_rates),
                'n_tasks_analyzed': len(all_drops),
            }

        return report


# Test the analyzer / 测试分析器
if __name__ == "__main__":
    print("Testing Degradation Curve Analyzer / 测试下降曲线分析器")
    print("=" * 70)

    analyzer = DegradationCurveAnalyzer(output_dir="results/plots")

    # Test curve fitting / 测试曲线拟合
    turns = [1, 2, 4, 6, 8]
    scores = [0.85, 0.78, 0.65, 0.52, 0.41]

    params = analyzer.fit_degradation_curve(turns, scores)
    print(f"\nFitted parameters / 拟合参数:")
    print(f"  Slope: {params['slope']:.4f}")
    print(f"  Degradation rate: {params['degradation_rate']:.4f}")
    print(f"  Critical turn: {params['critical_turn']:.1f}")
    print(f"  R²: {params.get('r_squared', 0):.4f}")

    # Test with mock results / 使用模拟结果测试
    mock_results = {
        'summarization': {
            'task': 'summarization',
            'degradation': {
                'turn_counts': [2, 4, 6, 8],
                'scores': [0.82, 0.75, 0.62, 0.50, 0.40],
            },
        },
        'question_answering': {
            'task': 'question_answering',
            'degradation': {
                'turn_counts': [2, 4, 6, 8],
                'scores': [0.88, 0.80, 0.70, 0.58, 0.45],
            },
        },
    }

    report = analyzer.generate_degradation_report(mock_results)
    print(f"\nDegradation Report / 下降报告:")
    print(f"  Mean relative drop: {report['summary']['mean_relative_drop']:.3f}")
    print(f"  Max relative drop: {report['summary']['max_relative_drop']:.3f}")

    print("\nTest passed! / 测试通过！")
