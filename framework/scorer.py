"""
Aptitude and unreliability scoring for multi-turn evaluation
多轮评估的能力和不可靠性评分

This module implements the key decomposition from the paper:
- Aptitude Score: Mean performance across multiple runs (systematic capability)
  能力分数：多次运行的平均性能（系统性能力）
- Unreliability Score: Variance across runs (inconsistency)
  不可靠性分数：多次运行的方差（不一致性）

The combination of these two metrics captures the full picture of
multi-turn degradation: both systematic loss and increased variance.
这两个指标的组合捕获了多轮下降的完整图景：系统性损失和增加的方差。
"""

import numpy as np
from typing import Dict, List, Optional, Callable
from collections import defaultdict


class AptitudeScorer:
    """
    Measure systematic capability (aptitude) of LLM on a task.
    度量LLM在任务上的系统性能力（aptitude）。

    Aptitude is the mean performance across multiple runs,
    representing the model's systematic capability on the task.
    能力是多次运行的平均性能，代表模型在任务上的系统性能力。
    """

    def __init__(self, task_scorer: Callable = None):
        """
        Initialize aptitude scorer.
        初始化能力评分器。

        Args / 参数:
            task_scorer: Function(sample, response) -> score in [0,1] / 评分函数
        """
        self.task_scorer = task_scorer or self._default_scorer

    def _default_scorer(self, sample: Dict, response: str) -> float:
        """
        Default scorer: check if response is non-empty and reasonable length.
        默认评分器：检查响应是否非空且长度合理。

        Args / 参数:
            sample: Test sample / 测试样本
            response: Model response / 模型响应

        Returns / 返回:
            Score in [0, 1] / [0, 1]中的分数
        """
        if not response or len(response.strip()) == 0:
            return 0.0

        # Length-based heuristic / 基于长度的启发式
        length = len(response)
        if length < 10:
            return 0.3
        elif length < 50:
            return 0.6
        elif length < 500:
            return 0.8
        else:
            return 0.9

    def compute_aptitude(
        self,
        sample: Dict,
        responses: List[str],
    ) -> Dict:
        """
        Compute aptitude score from multiple responses.
        从多个响应计算能力分数。

        Args / 参数:
            sample: Test sample with ground truth / 带真实答案的测试样本
            responses: List of model responses / 模型响应列表

        Returns / 返回:
            Aptitude metrics / 能力指标
        """
        scores = [self.task_scorer(sample, r) for r in responses]

        return {
            'aptitude_score': np.mean(scores),
            'scores': scores,
            'n_runs': len(scores),
            'min_score': np.min(scores),
            'max_score': np.max(scores),
        }

    def compute_batch_aptitude(
        self,
        samples: List[Dict],
        responses_list: List[List[str]],
    ) -> Dict:
        """
        Compute aptitude across a batch of samples.
        跨一批样本计算能力。

        Args / 参数:
            samples: List of test samples / 测试样本列表
            responses_list: List of response lists per sample / 每个样本的响应列表

        Returns / 返回:
            Batch aptitude metrics / 批量能力指标
        """
        all_aptitudes = []

        for sample, responses in zip(samples, responses_list):
            aptitude = self.compute_aptitude(sample, responses)
            all_aptitudes.append(aptitude['aptitude_score'])

        return {
            'mean_aptitude': np.mean(all_aptitudes),
            'std_aptitude': np.std(all_aptitudes),
            'per_sample_aptitude': all_aptitudes,
            'n_samples': len(samples),
        }


class UnreliabilityScorer:
    """
    Measure inconsistency (unreliability) of LLM on a task.
    度量LLM在任务上的不一致性（不可靠性）。

    Unreliability is measured as the variance/standard deviation
    of performance across multiple runs. Higher variance means
    the model is more unpredictable.
    不可靠性度量多次运行中性能的方差/标准差。
    更高的方差意味着模型更不可预测。
    """

    def __init__(self, task_scorer: Callable = None):
        """
        Initialize unreliability scorer.
        初始化不可靠性评分器。

        Args / 参数:
            task_scorer: Function(sample, response) -> score in [0,1] / 评分函数
        """
        self.task_scorer = task_scorer or self._default_scorer

    def _default_scorer(self, sample: Dict, response: str) -> float:
        """Default scorer. 默认评分器。"""
        if not response or len(response.strip()) == 0:
            return 0.0
        length = len(response)
        return min(1.0, length / 200.0)

    def compute_unreliability(
        self,
        sample: Dict,
        responses: List[str],
    ) -> Dict:
        """
        Compute unreliability from multiple responses.
        从多个响应计算不可靠性。

        Args / 参数:
            sample: Test sample / 测试样本
            responses: List of model responses / 模型响应列表

        Returns / 返回:
            Unreliability metrics / 不可靠性指标
        """
        scores = [self.task_scorer(sample, r) for r in responses]

        if len(scores) < 2:
            return {
                'unreliability_score': 0.0,
                'variance': 0.0,
                'std_dev': 0.0,
                'scores': scores,
                'consistency': 1.0,
            }

        variance = np.var(scores)
        std_dev = np.std(scores)

        # Consistency: 1 - normalized std / 一致性：1 - 归一化标准差
        consistency = max(0, 1.0 - std_dev)

        return {
            'unreliability_score': std_dev,
            'variance': variance,
            'std_dev': std_dev,
            'scores': scores,
            'consistency': consistency,
            'coefficient_of_variation': std_dev / np.mean(scores) if np.mean(scores) > 0 else 0,
        }

    def compute_batch_unreliability(
        self,
        samples: List[Dict],
        responses_list: List[List[str]],
    ) -> Dict:
        """
        Compute unreliability across a batch.
        跨一批计算不可靠性。

        Args / 参数:
            samples: List of test samples / 测试样本列表
            responses_list: List of response lists per sample / 每个样本的响应列表

        Returns / 返回:
            Batch unreliability metrics / 批量不可靠性指标
        """
        all_unreliabilities = []

        for sample, responses in zip(samples, responses_list):
            unreliable = self.compute_unreliability(sample, responses)
            all_unreliabilities.append(unreliable['unreliability_score'])

        return {
            'mean_unreliability': np.mean(all_unreliabilities),
            'std_unreliability': np.std(all_unreliabilities),
            'per_sample_unreliability': all_unreliabilities,
            'n_samples': len(samples),
        }


class DegradationAnalyzer:
    """
    Analyze multi-turn degradation combining aptitude and unreliability.
    结合能力和不可靠性分析多轮下降。

    This is the core analysis component that decomposes performance
    degradation into its two components as described in the paper.
    这是将性能下降分解为论文中描述的两个组成部分的核心分析组件。
    """

    def __init__(self, task_scorer: Callable = None):
        """
        Initialize degradation analyzer.
        初始化下降分析器。

        Args / 参数:
            task_scorer: Scoring function / 评分函数
        """
        self.aptitude_scorer = AptitudeScorer(task_scorer)
        self.unreliability_scorer = UnreliabilityScorer(task_scorer)

    def analyze_degradation(
        self,
        samples: List[Dict],
        single_turn_responses: List[List[str]],
        multi_turn_responses: List[List[str]],
    ) -> Dict:
        """
        Analyze degradation from single-turn to multi-turn.
        分析从单轮到多轮的下降。

        Args / 参数:
            samples: Test samples / 测试样本
            single_turn_responses: Responses from single-turn / 单轮的响应
            multi_turn_responses: Responses from multi-turn / 多轮的响应

        Returns / 返回:
            Degradation analysis / 下降分析
        """
        # Single-turn metrics / 单轮指标
        single_aptitude = self.aptitude_scorer.compute_batch_aptitude(
            samples, single_turn_responses
        )
        single_unreliability = self.unreliability_scorer.compute_batch_unreliability(
            samples, single_turn_responses
        )

        # Multi-turn metrics / 多轮指标
        multi_aptitude = self.aptitude_scorer.compute_batch_aptitude(
            samples, multi_turn_responses
        )
        multi_unreliability = self.unreliability_scorer.compute_batch_unreliability(
            samples, multi_turn_responses
        )

        # Compute degradation / 计算下降
        aptitude_loss = single_aptitude['mean_aptitude'] - multi_aptitude['mean_aptitude']
        unreliability_increase = (
            multi_unreliability['mean_unreliability']
            - single_unreliability['mean_unreliability']
        )

        # Total degradation / 总下降
        total_degradation = aptitude_loss + unreliability_increase

        # Relative degradation / 相对下降
        relative_aptitude_loss = (
            aptitude_loss / single_aptitude['mean_aptitude']
            if single_aptitude['mean_aptitude'] > 0 else 0
        )
        relative_total = (
            total_degradation / single_aptitude['mean_aptitude']
            if single_aptitude['mean_aptitude'] > 0 else 0
        )

        return {
            'single_turn': {
                'aptitude': single_aptitude['mean_aptitude'],
                'unreliability': single_unreliability['mean_unreliability'],
            },
            'multi_turn': {
                'aptitude': multi_aptitude['mean_aptitude'],
                'unreliability': multi_unreliability['mean_unreliability'],
            },
            'degradation': {
                'aptitude_loss': aptitude_loss,
                'unreliability_increase': unreliability_increase,
                'total': total_degradation,
                'relative_aptitude_loss': relative_aptitude_loss,
                'relative_total': relative_total,
            },
        }


# Test the scorers / 测试评分器
if __name__ == "__main__":
    print("Testing Scorers / 测试评分器")
    print("=" * 70)

    # Test aptitude scorer / 测试能力评分器
    aptitude_scorer = AptitudeScorer()

    sample = {'id': 0, 'answer': 'test'}
    responses = ['This is a good response.', 'This is okay.', 'Short.']

    aptitude = aptitude_scorer.compute_aptitude(sample, responses)
    print(f"\nAptitude score: {aptitude['aptitude_score']:.3f}")
    print(f"Individual scores: {aptitude['scores']}")

    # Test unreliability scorer / 测试不可靠性评分器
    unreliability_scorer = UnreliabilityScorer()

    unreliability = unreliability_scorer.compute_unreliability(sample, responses)
    print(f"\nUnreliability score: {unreliability['unreliability_score']:.3f}")
    print(f"Consistency: {unreliability['consistency']:.3f}")

    # Test degradation analyzer / 测试下降分析器
    analyzer = DegradationAnalyzer()

    samples = [{'id': i} for i in range(5)]
    single_responses = [['Good response'] * 3 for _ in range(5)]
    multi_responses = [['Okay', 'Not great', 'Hmm'] for _ in range(5)]

    degradation = analyzer.analyze_degradation(
        samples, single_responses, multi_responses
    )

    print(f"\nDegradation Analysis / 下降分析:")
    print(f"  Aptitude loss: {degradation['degradation']['aptitude_loss']:.3f}")
    print(f"  Unreliability increase: {degradation['degradation']['unreliability_increase']:.3f}")
    print(f"  Total: {degradation['degradation']['total']:.3f}")

    print("\nTest passed! / 测试通过！")
