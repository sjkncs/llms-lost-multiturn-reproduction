"""
Main evaluation entry point
主评估入口点

This script runs the full multi-turn evaluation suite:
1. Load configuration / 加载配置
2. Initialize models and tasks / 初始化模型和任务
3. Run single-turn and multi-turn evaluations / 运行单轮和多轮评估
4. Generate degradation analysis / 生成下降分析
5. Save results and reports / 保存结果和报告

Usage / 用法:
    python run_evaluation.py --config configs/default.yaml
    python run_evaluation.py --task summarization --turns 2 4 6
    python run_evaluation.py --model mock_llm_large --n_samples 50
"""

import argparse
import json
import os
import sys
import time
import yaml
from typing import Dict, List, Optional

# Add project root to path / 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models.mock_llm import MockLLM
from framework.simulator import MultiTurnSimulator
from framework.tasks import get_all_tasks
from analysis.degradation_curve import DegradationCurveAnalyzer
from analysis.failure_modes import FailureModeAnalyzer
from analysis.report_generator import ReportGenerator


def load_config(config_path: str) -> Dict:
    """
    Load configuration from YAML file.
    从YAML文件加载配置。

    Args / 参数:
        config_path: Path to config file / 配置文件路径

    Returns / 返回:
        Configuration dictionary / 配置字典
    """
    if os.path.exists(config_path):
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    return {}


def create_llm(model_config: Dict) -> MockLLM:
    """
    Create LLM instance from configuration.
    从配置创建LLM实例。

    Args / 参数:
        model_config: Model configuration / 模型配置

    Returns / 返回:
        LLM instance / LLM实例
    """
    model_type = model_config.get('type', 'mock')

    if model_type == 'mock':
        params = model_config.get('params', {})
        return MockLLM(
            base_quality=params.get('base_quality', 0.85),
            degradation_rate=params.get('degradation_rate', 0.05),
            variance=params.get('variance', 0.1),
        )
    else:
        # Default to mock for safety / 默认使用mock以确保安全
        print(f"Warning: Unknown model type '{model_type}', using mock LLM")
        return MockLLM()


def run_evaluation(args):
    """
    Run the full evaluation pipeline.
    运行完整的评估管道。

    Args / 参数:
        args: Command line arguments / 命令行参数
    """
    start_time = time.time()

    print("=" * 70)
    print("Multi-Turn Evaluation Suite / 多轮评估套件")
    print("Reproducing: LLMs Get Lost In Multi-Turn Conversation")
    print("复现：LLM在多轮对话中迷失")
    print("=" * 70)

    # Load configuration / 加载配置
    config = load_config(args.config)

    # Setup model / 设置模型
    if args.model:
        # Find model in config / 在配置中查找模型
        models_config = config.get('models', [])
        model_config = next(
            (m for m in models_config if m.get('name') == args.model),
            {'type': 'mock', 'params': {'base_quality': 0.85}}
        )
    else:
        models_config = config.get('models', [])
        model_config = models_config[0] if models_config else {
            'type': 'mock',
            'params': {'base_quality': 0.85, 'degradation_rate': 0.05}
        }

    llm = create_llm(model_config)
    print(f"\nModel: {llm.name}")

    # Setup turn counts / 设置轮次数
    if args.turns:
        turn_counts = args.turns
    else:
        turn_counts = [2, 4, 6, 8]

    print(f"Turn counts: {turn_counts}")
    print(f"Runs per condition: {args.n_runs}")
    print(f"Samples per task: {args.n_samples}")

    # Create simulator / 创建模拟器
    simulator = MultiTurnSimulator(
        llm=llm,
        n_runs=args.n_runs,
        turn_counts=turn_counts,
    )

    # Determine tasks / 确定任务
    if args.task:
        task_names = [args.task]
    else:
        task_names = None  # All tasks / 所有任务

    # Run evaluation / 运行评估
    results = simulator.run_full_evaluation(
        task_names=task_names,
        n_samples=args.n_samples,
    )

    elapsed = time.time() - start_time
    results['summary']['elapsed_seconds'] = elapsed

    # Run degradation analysis / 运行下降分析
    print("\n--- Degradation Analysis / 下降分析 ---")
    curve_analyzer = DegradationCurveAnalyzer(
        output_dir=os.path.join(args.output_dir, 'plots')
    )
    degradation_report = curve_analyzer.generate_degradation_report(
        results.get('per_task', {})
    )

    # Plot degradation curves / 绘制下降曲线
    curve_analyzer.plot_degradation_curves(results.get('per_task', {}))

    # Generate reports / 生成报告
    print("\n--- Generating Reports / 生成报告 ---")
    report_gen = ReportGenerator(
        output_dir=os.path.join(args.output_dir, 'reports')
    )
    report_gen.print_summary(results)
    report_gen.generate_markdown_report(results)
    report_gen.generate_json_report(results)

    # Save raw results / 保存原始结果
    results_path = os.path.join(args.output_dir, 'raw_results.json')
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    with open(results_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)

    print(f"\nResults saved to / 结果保存到: {results_path}")
    print(f"Total time: {elapsed:.1f}s")

    return results


def main():
    """Main entry point. 主入口点。"""
    parser = argparse.ArgumentParser(
        description="Run multi-turn evaluation / 运行多轮评估"
    )
    parser.add_argument('--config', type=str, default='configs/default.yaml',
                       help='Configuration file / 配置文件')
    parser.add_argument('--model', type=str, default=None,
                       help='Model name from config / 配置中的模型名称')
    parser.add_argument('--task', type=str, default=None,
                       help='Specific task to evaluate / 要评估的特定任务')
    parser.add_argument('--turns', type=int, nargs='+', default=None,
                       help='Turn counts to test / 要测试的轮次数')
    parser.add_argument('--n_runs', type=int, default=3,
                       help='Number of runs per condition / 每条件的运行次数')
    parser.add_argument('--n_samples', type=int, default=20,
                       help='Number of samples per task / 每任务的样本数')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory / 输出目录')

    args = parser.parse_args()
    run_evaluation(args)


if __name__ == "__main__":
    main()
