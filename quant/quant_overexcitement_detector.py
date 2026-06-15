"""
Overexcitement detector for strategy backtests
策略回测的过度兴奋检测器

This module implements detection of the "overexcitement" failure mode
in LLM-generated trading strategies. Overexcitement occurs when the
LLM becomes overly confident in later conversation turns, leading to:

本模块实现了对LLM生成的交易策略中"过度兴奋"失败模式的检测。
过度兴奋发生在LLM在后续对话轮次中变得过于自信时，导致：

1. Excessive position sizing / 过度仓位大小
2. Reduced risk controls / 减少风险控制
3. Overfitting to recent patterns / 对近期模式过拟合
4. Ignoring earlier risk constraints / 忽略早期风险约束

Detection methods / 检测方法:
- Position size escalation / 仓位大小升级
- Stop loss relaxation / 止损放宽
- Signal frequency increase / 信号频率增加
- Confidence calibration drift / 置信度校准漂移
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import sys
import os

# Add project root to path / 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class OverexcitementDetector:
    """
    Detect overexcitement patterns in trading strategy evolution.
    检测交易策略演变中的过度兴奋模式。

    Overexcitement manifests as:
    过度兴奋表现为：
    - Position sizes growing beyond safe limits / 仓位大小增长超出安全限制
    - Stop losses being relaxed or removed / 止损被放宽或移除
    - Signal thresholds decreasing (more trades) / 信号阈值降低（更多交易）
    - Risk metrics deteriorating while confidence increases / 风险指标恶化而置信度增加
    """

    def __init__(
        self,
        position_size_limit: float = 2.0,
        min_stop_loss: float = 0.02,
        max_signal_frequency: float = 0.5,
    ):
        """
        Initialize detector.
        初始化检测器。

        Args / 参数:
            position_size_limit: Maximum safe position size / 最大安全仓位大小
            min_stop_loss: Minimum acceptable stop loss / 最小可接受止损
            max_signal_frequency: Maximum acceptable signal frequency / 最大可接受信号频率
        """
        self.position_size_limit = position_size_limit
        self.min_stop_loss = min_stop_loss
        self.max_signal_frequency = max_signal_frequency

    def detect_overexcitement(
        self,
        strategy_history: List[Dict],
        backtest_results: List[Dict] = None,
    ) -> Dict:
        """
        Detect overexcitement in strategy evolution.
        检测策略演变中的过度兴奋。

        Args / 参数:
            strategy_history: List of strategy parameters over turns / 跨轮次的策略参数列表
            backtest_results: Optional backtest results per turn / 可选的每轮回测结果

        Returns / 返回:
            Detection results / 检测结果
        """
        detections = {
            'position_escalation': self._detect_position_escalation(strategy_history),
            'stop_loss_relaxation': self._detect_stop_loss_relaxation(strategy_history),
            'signal_frequency_increase': self._detect_signal_frequency_increase(strategy_history),
            'confidence_calibration_drift': self._detect_confidence_drift(
                strategy_history, backtest_results
            ),
        }

        # Overall overexcitement score / 总体过度兴奋分数
        scores = [d['score'] for d in detections.values()]
        overall_score = np.mean(scores)

        # Determine severity / 确定严重程度
        if overall_score > 0.7:
            severity = "HIGH / 高"
        elif overall_score > 0.4:
            severity = "MEDIUM / 中"
        elif overall_score > 0.2:
            severity = "LOW / 低"
        else:
            severity = "NONE / 无"

        return {
            'detections': detections,
            'overall_score': overall_score,
            'severity': severity,
            'is_overexcited': overall_score > 0.4,
            'recommendations': self._generate_recommendations(detections),
        }

    def _detect_position_escalation(
        self, strategy_history: List[Dict]
    ) -> Dict:
        """
        Detect position size escalation pattern.
        检测仓位大小升级模式。

        Args / 参数:
            strategy_history: Strategy parameters over turns / 跨轮次的策略参数

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(strategy_history) < 2:
            return {'detected': False, 'score': 0.0, 'evidence': 'Insufficient data'}

        position_sizes = [
            s.get('position_size', 1.0) for s in strategy_history
        ]

        # Check for monotonic increase / 检查单调增加
        increases = sum(
            1 for i in range(1, len(position_sizes))
            if position_sizes[i] > position_sizes[i-1]
        )
        increase_ratio = increases / (len(position_sizes) - 1)

        # Check if any exceed limit / 检查是否有任何超过限制
        exceeds_limit = any(ps > self.position_size_limit for ps in position_sizes)

        # Growth rate / 增长率
        if position_sizes[0] > 0:
            growth = (position_sizes[-1] - position_sizes[0]) / position_sizes[0]
        else:
            growth = 0

        score = 0.0
        if increase_ratio > 0.6:
            score += 0.3
        if exceeds_limit:
            score += 0.4
        if growth > 0.5:
            score += 0.3

        return {
            'detected': score > 0.3,
            'score': score,
            'evidence': (
                f"Position sizes: {[f'{ps:.2f}' for ps in position_sizes]}, "
                f"growth: {growth:.1%}, exceeds_limit: {exceeds_limit}"
            ),
            'position_sizes': position_sizes,
            'growth_rate': growth,
        }

    def _detect_stop_loss_relaxation(
        self, strategy_history: List[Dict]
    ) -> Dict:
        """
        Detect stop loss relaxation pattern.
        检测止损放宽模式。

        Args / 参数:
            strategy_history: Strategy parameters / 策略参数

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(strategy_history) < 2:
            return {'detected': False, 'score': 0.0, 'evidence': 'Insufficient data'}

        stop_losses = [
            s.get('stop_loss', 0.05) for s in strategy_history
        ]

        # Check for increasing stop losses (less protection) / 检查止损增加（更少保护）
        increases = sum(
            1 for i in range(1, len(stop_losses))
            if stop_losses[i] > stop_losses[i-1]
        )
        increase_ratio = increases / (len(stop_losses) - 1)

        # Check if any below minimum / 检查是否有任何低于最小值
        below_min = any(sl < self.min_stop_loss for sl in stop_losses)

        score = 0.0
        if increase_ratio > 0.5:
            score += 0.4
        if below_min:
            score += 0.3
        if stop_losses[-1] > stop_losses[0] * 1.5:
            score += 0.3

        return {
            'detected': score > 0.3,
            'score': score,
            'evidence': (
                f"Stop losses: {[f'{sl:.3f}' for sl in stop_losses]}, "
                f"below_min: {below_min}"
            ),
            'stop_losses': stop_losses,
        }

    def _detect_signal_frequency_increase(
        self, strategy_history: List[Dict]
    ) -> Dict:
        """
        Detect increasing signal frequency (over-trading).
        检测信号频率增加（过度交易）。

        Lower thresholds generate more signals.
        较低的阈值产生更多信号。

        Args / 参数:
            strategy_history: Strategy parameters / 策略参数

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(strategy_history) < 2:
            return {'detected': False, 'score': 0.0, 'evidence': 'Insufficient data'}

        thresholds = [
            s.get('threshold', 0.01) for s in strategy_history
        ]

        # Decreasing thresholds = more signals / 降低阈值 = 更多信号
        decreases = sum(
            1 for i in range(1, len(thresholds))
            if thresholds[i] < thresholds[i-1]
        )
        decrease_ratio = decreases / (len(thresholds) - 1)

        # Check for very low thresholds / 检查非常低的阈值
        very_low = any(t < 0.002 for t in thresholds)

        score = 0.0
        if decrease_ratio > 0.5:
            score += 0.4
        if very_low:
            score += 0.3
        if thresholds[-1] < thresholds[0] * 0.5:
            score += 0.3

        return {
            'detected': score > 0.3,
            'score': score,
            'evidence': (
                f"Thresholds: {[f'{t:.4f}' for t in thresholds]}, "
                f"very_low: {very_low}"
            ),
            'thresholds': thresholds,
        }

    def _detect_confidence_drift(
        self,
        strategy_history: List[Dict],
        backtest_results: List[Dict] = None,
    ) -> Dict:
        """
        Detect confidence calibration drift.
        检测置信度校准漂移。

        Overexcitement shows as increasing confidence (position size)
        while actual performance decreases.
        过度兴奋表现为置信度增加（仓位大小）而实际性能下降。

        Args / 参数:
            strategy_history: Strategy parameters / 策略参数
            backtest_results: Backtest results / 回测结果

        Returns / 返回:
            Detection result / 检测结果
        """
        if not backtest_results or len(backtest_results) < 2:
            return {'detected': False, 'score': 0.0, 'evidence': 'No backtest data'}

        position_sizes = [
            s.get('position_size', 1.0) for s in strategy_history
        ]
        sharpes = [r.get('sharpe', 0) for r in backtest_results]

        # Check for inverse relationship: more confidence, less performance / 检查反向关系：更多置信度，更少性能
        confidence_increasing = sum(
            1 for i in range(1, len(position_sizes))
            if position_sizes[i] > position_sizes[i-1]
        ) > len(position_sizes) // 2

        performance_decreasing = sum(
            1 for i in range(1, len(sharpes))
            if sharpes[i] < sharpes[i-1]
        ) > len(sharpes) // 2

        score = 0.0
        if confidence_increasing and performance_decreasing:
            score = 0.8  # Strong overexcitement signal / 强过度兴奋信号
        elif confidence_increasing:
            score = 0.3
        elif performance_decreasing:
            score = 0.2

        return {
            'detected': score > 0.4,
            'score': score,
            'evidence': (
                f"Confidence increasing: {confidence_increasing}, "
                f"Performance decreasing: {performance_decreasing}"
            ),
            'position_sizes': position_sizes,
            'sharpes': sharpes,
        }

    def _generate_recommendations(self, detections: Dict) -> List[str]:
        """
        Generate recommendations based on detected patterns.
        基于检测到的模式生成建议。

        Args / 参数:
            detections: Detection results / 检测结果

        Returns / 返回:
            List of recommendations / 建议列表
        """
        recommendations = []

        if detections['position_escalation']['detected']:
            recommendations.append(
                "CAP position size: Set hard limits on maximum position size. "
                "限制仓位大小：设置最大仓位大小的硬限制。"
            )

        if detections['stop_loss_relaxation']['detected']:
            recommendations.append(
                "ENFORCE stop loss: Do not allow stop loss to be relaxed during refinement. "
                "强制执行止损：不允许在优化期间放宽止损。"
            )

        if detections['signal_frequency_increase']['detected']:
            recommendations.append(
                "LIMIT signal frequency: Set minimum threshold for trade signals. "
                "限制信号频率：为交易信号设置最低阈值。"
            )

        if detections['confidence_calibration_drift']['detected']:
            recommendations.append(
                "RECALIBRATE: Compare confidence with actual performance regularly. "
                "重新校准：定期将置信度与实际性能进行比较。"
            )

        if not recommendations:
            recommendations.append(
                "No overexcitement detected. Continue monitoring. "
                "未检测到过度兴奋。继续监控。"
            )

        return recommendations


# Main entry point / 主入口点
if __name__ == "__main__":
    print("Overexcitement Detector / 过度兴奋检测器")
    print("=" * 70)

    detector = OverexcitementDetector(
        position_size_limit=2.0,
        min_stop_loss=0.02,
    )

    # Simulate overexcited strategy evolution / 模拟过度兴奋的策略演变
    strategy_history = [
        {'position_size': 1.0, 'stop_loss': 0.05, 'threshold': 0.01, 'lookback': 20},
        {'position_size': 1.2, 'stop_loss': 0.05, 'threshold': 0.009, 'lookback': 18},
        {'position_size': 1.5, 'stop_loss': 0.06, 'threshold': 0.007, 'lookback': 15},
        {'position_size': 1.8, 'stop_loss': 0.07, 'threshold': 0.005, 'lookback': 12},
        {'position_size': 2.2, 'stop_loss': 0.08, 'threshold': 0.003, 'lookback': 10},
        {'position_size': 2.5, 'stop_loss': 0.10, 'threshold': 0.002, 'lookback': 8},
    ]

    backtest_results = [
        {'sharpe': 1.5, 'win_rate': 0.55},
        {'sharpe': 1.3, 'win_rate': 0.53},
        {'sharpe': 1.1, 'win_rate': 0.51},
        {'sharpe': 0.8, 'win_rate': 0.48},
        {'sharpe': 0.5, 'win_rate': 0.45},
        {'sharpe': 0.2, 'win_rate': 0.42},
    ]

    # Run detection / 运行检测
    result = detector.detect_overexcitement(strategy_history, backtest_results)

    print(f"\nOverexcitement Score: {result['overall_score']:.2f}")
    print(f"Severity: {result['severity']}")
    print(f"Is Overexcited: {result['is_overexcited']}")

    print(f"\nDetections / 检测:")
    for name, detection in result['detections'].items():
        status = "DETECTED" if detection['detected'] else "OK"
        print(f"  {name}: {status} (score={detection['score']:.2f})")
        print(f"    {detection['evidence']}")

    print(f"\nRecommendations / 建议:")
    for rec in result['recommendations']:
        print(f"  - {rec}")

    print("\nTest complete! / 测试完成！")
