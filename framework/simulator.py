"""
Multi-turn evaluation simulator
多轮评估模拟器

This module orchestrates the full evaluation pipeline:
1. Generate test samples / 生成测试样本
2. Run single-turn evaluation / 运行单轮评估
3. Run multi-turn evaluation at various turn counts / 在不同轮次数运行多轮评估
4. Compute degradation metrics / 计算下降指标

It ties together the tasks, turn manager, and scorer components.
它将任务、轮次管理器和评分器组件整合在一起。
"""

import numpy as np
import time
from typing import Dict, List, Optional, Callable
from tqdm import tqdm

from framework.tasks import GenerationTask, get_all_tasks
from framework.turn_manager import TurnManager
from framework.scorer import AptitudeScorer, UnreliabilityScorer, DegradationAnalyzer


class MultiTurnSimulator:
    """
    Simulate and evaluate multi-turn conversations.
    模拟和评估多轮对话。

    This is the main orchestrator that runs the complete evaluation pipeline,
    comparing single-turn vs multi-turn performance across tasks and models.
    这是运行完整评估管道的主要协调器，跨任务和模型比较单轮vs多轮性能。
    """

    def __init__(
        self,
        llm,
        n_runs: int = 5,
        turn_counts: List[int] = None,
    ):
        """
        Initialize simulator.
        初始化模拟器。

        Args / 参数:
            llm: LLM instance to evaluate / 要评估的LLM实例
            n_runs: Number of runs for variance estimation / 方差估计的运行次数
            turn_counts: Turn counts to test / 要测试的轮次数
        """
        self.llm = llm
        self.n_runs = n_runs
        self.turn_counts = turn_counts or [2, 4, 6, 8]
        self.turn_manager = TurnManager()

    def run_evaluation(
        self,
        task: GenerationTask,
        n_samples: int = 50,
    ) -> Dict:
        """
        Run full evaluation for a task.
        为任务运行完整评估。

        Args / 参数:
            task: Generation task to evaluate / 要评估的生成任务
            n_samples: Number of test samples / 测试样本数

        Returns / 返回:
            Complete evaluation results / 完整评估结果
        """
        print(f"\n{'=' * 70}")
        print(f"Evaluating: {task.name} / 评估: {task.name}")
        print(f"{'=' * 70}")

        # Generate samples / 生成样本
        samples = task.generate_samples(n_samples)
        print(f"Generated {len(samples)} samples / 生成了{len(samples)}个样本")

        results = {
            'task': task.name,
            'n_samples': len(samples),
            'n_runs': self.n_runs,
            'single_turn': self._evaluate_single_turn(task, samples),
            'multi_turn': {},
        }

        # Evaluate at each turn count / 在每个轮次数评估
        for n_turns in self.turn_counts:
            print(f"\n  Multi-turn ({n_turns} turns) / 多轮（{n_turns}轮）...")
            results['multi_turn'][n_turns] = self._evaluate_multi_turn(
                task, samples, n_turns
            )

        # Compute degradation / 计算下降
        results['degradation'] = self._compute_degradation(task, samples, results)

        return results

    def _evaluate_single_turn(
        self,
        task: GenerationTask,
        samples: List[Dict],
    ) -> Dict:
        """
        Evaluate single-turn performance.
        评估单轮性能。

        Args / 参数:
            task: Generation task / 生成任务
            samples: Test samples / 测试样本

        Returns / 返回:
            Single-turn results / 单轮结果
        """
        all_scores = []

        for run_idx in range(self.n_runs):
            run_scores = []
            for sample in samples:
                prompt = task.build_single_turn_prompt(sample)
                response = self.llm.generate(prompt, turn_number=1)
                score = task.score_response(sample, response)
                run_scores.append(score)
            all_scores.append(np.mean(run_scores))

        return {
            'mean_score': np.mean(all_scores),
            'std_score': np.std(all_scores),
            'per_run_scores': all_scores,
        }

    def _evaluate_multi_turn(
        self,
        task: GenerationTask,
        samples: List[Dict],
        n_turns: int,
    ) -> Dict:
        """
        Evaluate multi-turn performance.
        评估多轮性能。

        Args / 参数:
            task: Generation task / 生成任务
            samples: Test samples / 测试样本
            n_turns: Number of turns / 轮次数

        Returns / 返回:
            Multi-turn results / 多轮结果
        """
        all_scores = []
        turn_level_scores = [[] for _ in range(n_turns)]

        for run_idx in range(self.n_runs):
            run_scores = []
            for sample in samples:
                # Decompose into turns / 分解为轮次
                prompts = task.decompose_to_multi_turn(sample, n_turns)

                # Run conversation / 运行对话
                result = self.turn_manager.run_multi_turn(prompts, self.llm)

                # Score final response / 评分最终响应
                score = task.score_response(sample, result['final_response'])
                run_scores.append(score)

                # Track per-turn scores / 跟踪每轮分数
                for t_idx, resp in enumerate(result['responses']):
                    if t_idx < n_turns:
                        turn_score = task.score_response(sample, resp)
                        turn_level_scores[t_idx].append(turn_score)

            all_scores.append(np.mean(run_scores))

        return {
            'n_turns': n_turns,
            'mean_score': np.mean(all_scores),
            'std_score': np.std(all_scores),
            'per_run_scores': all_scores,
            'turn_level_scores': {
                t + 1: np.mean(scores) if scores else 0
                for t, scores in enumerate(turn_level_scores)
            },
        }

    def _compute_degradation(
        self,
        task: GenerationTask,
        samples: List[Dict],
        results: Dict,
    ) -> Dict:
        """
        Compute degradation metrics.
        计算下降指标。

        Args / 参数:
            task: Generation task / 生成任务
            samples: Test samples / 测试样本
            results: Evaluation results / 评估结果

        Returns / 返回:
            Degradation analysis / 下降分析
        """
        single_score = results['single_turn']['mean_score']
        single_std = results['single_turn']['std_score']

        degradation = {
            'turn_counts': [],
            'scores': [single_score],
            'std_devs': [single_std],
            'aptitude_losses': [0],
            'unreliability_increases': [0],
            'relative_drops': [0],
        }

        for n_turns in self.turn_counts:
            if n_turns in results['multi_turn']:
                multi = results['multi_turn'][n_turns]
                multi_score = multi['mean_score']
                multi_std = multi['std_score']

                aptitude_loss = single_score - multi_score
                unreliability_increase = multi_std - single_std
                relative_drop = aptitude_loss / single_score if single_score > 0 else 0

                degradation['turn_counts'].append(n_turns)
                degradation['scores'].append(multi_score)
                degradation['std_devs'].append(multi_std)
                degradation['aptitude_losses'].append(aptitude_loss)
                degradation['unreliability_increases'].append(unreliability_increase)
                degradation['relative_drops'].append(relative_drop)

        # Summary statistics / 汇总统计
        if len(degradation['scores']) > 1:
            degradation['max_drop'] = max(degradation['relative_drops'])
            degradation['avg_drop'] = np.mean(degradation['relative_drops'][1:])
            degradation['monotonic'] = all(
                degradation['scores'][i] >= degradation['scores'][i+1]
                for i in range(len(degradation['scores']) - 1)
            )
        else:
            degradation['max_drop'] = 0
            degradation['avg_drop'] = 0
            degradation['monotonic'] = True

        return degradation

    def run_full_evaluation(
        self,
        task_names: List[str] = None,
        n_samples: int = 50,
    ) -> Dict:
        """
        Run evaluation across all tasks.
        跨所有任务运行评估。

        Args / 参数:
            task_names: Specific tasks to evaluate (None = all) / 要评估的特定任务
            n_samples: Samples per task / 每任务的样本数

        Returns / 返回:
            Complete evaluation results / 完整评估结果
        """
        print("=" * 70)
        print("Full Multi-Turn Evaluation / 完整多轮评估")
        print(f"Model: {self.llm.name if hasattr(self.llm, 'name') else 'Unknown'}")
        print(f"Turn counts: {self.turn_counts}")
        print(f"Runs per condition: {self.n_runs}")
        print("=" * 70)

        all_tasks = get_all_tasks()

        if task_names:
            tasks = {name: all_tasks[name] for name in task_names if name in all_tasks}
        else:
            tasks = all_tasks

        results = {}
        start_time = time.time()

        for name, task in tasks.items():
            results[name] = self.run_evaluation(task, n_samples)

        elapsed = time.time() - start_time

        # Aggregate results / 聚合结果
        summary = self._aggregate_results(results)
        summary['elapsed_seconds'] = elapsed

        print(f"\n{'=' * 70}")
        print(f"Evaluation completed in {elapsed:.1f}s / 评估在{elapsed:.1f}秒内完成")
        print(f"{'=' * 70}")

        return {
            'per_task': results,
            'summary': summary,
        }

    def _aggregate_results(self, results: Dict) -> Dict:
        """
        Aggregate results across tasks.
        跨任务聚合结果。

        Args / 参数:
            results: Per-task results / 每任务结果

        Returns / 返回:
            Aggregated summary / 聚合摘要
        """
        all_drops = []
        all_aptitude_losses = []
        all_unreliability_increases = []

        for task_name, task_results in results.items():
            degradation = task_results.get('degradation', {})
            if 'relative_drops' in degradation:
                all_drops.extend(degradation['relative_drops'][1:])
            if 'aptitude_losses' in degradation:
                all_aptitude_losses.extend(degradation['aptitude_losses'][1:])
            if 'unreliability_increases' in degradation:
                all_unreliability_increases.extend(degradation['unreliability_increases'][1:])

        return {
            'mean_relative_drop': np.mean(all_drops) if all_drops else 0,
            'max_relative_drop': np.max(all_drops) if all_drops else 0,
            'mean_aptitude_loss': np.mean(all_aptitude_losses) if all_aptitude_losses else 0,
            'mean_unreliability_increase': np.mean(all_unreliability_increases) if all_unreliability_increases else 0,
            'n_tasks': len(results),
        }


# Test the simulator / 测试模拟器
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.mock_llm import MockLLM

    print("Testing Multi-Turn Simulator / 测试多轮模拟器")
    print("=" * 70)

    llm = MockLLM(base_quality=0.85, degradation_rate=0.05)
    simulator = MultiTurnSimulator(
        llm=llm,
        n_runs=3,
        turn_counts=[2, 4],
    )

    results = simulator.run_full_evaluation(
        task_names=['summarization', 'question_answering'],
        n_samples=10,
    )

    print(f"\n{'=' * 70}")
    print("SUMMARY / 总结")
    print(f"{'=' * 70}")
    print(f"Mean relative drop: {results['summary']['mean_relative_drop']:.3f}")
    print(f"Max relative drop: {results['summary']['max_relative_drop']:.3f}")
