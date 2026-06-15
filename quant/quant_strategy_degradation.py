"""
Quantitative strategy degradation analysis over multi-turn refinement
多轮优化中的量化策略下降分析

This module tests how LLM-generated trading strategies degrade over
multi-turn refinement conversations. It measures the Sharpe ratio
drop per turn and identifies critical degradation points.

本模块测试LLM生成的交易策略如何在多轮优化对话中下降。
它度量每轮的夏普比率下降并识别关键下降点。

Key metrics / 关键指标:
- Sharpe drop per turn / 每轮夏普下降
- Strategy complexity drift / 策略复杂性漂移
- Risk parameter erosion / 风险参数侵蚀
"""

import numpy as np
import sys
import os
from typing import Dict, List, Tuple, Optional

# Add project root to path / 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.mock_llm import MockLLM


class TradingStrategy:
    """
    Simple trading strategy representation.
    简单的交易策略表示。

    Attributes / 属性:
    - name: Strategy name / 策略名称
    - lookback: Lookback period / 回看周期
    - threshold: Signal threshold / 信号阈值
    - position_size: Position sizing / 仓位大小
    - stop_loss: Stop loss level / 止损水平
    """

    def __init__(
        self,
        name: str = "momentum",
        lookback: int = 20,
        threshold: float = 0.01,
        position_size: float = 1.0,
        stop_loss: float = 0.05,
    ):
        self.name = name
        self.lookback = lookback
        self.threshold = threshold
        self.position_size = position_size
        self.stop_loss = stop_loss

    def generate_signals(self, prices: np.ndarray) -> np.ndarray:
        """
        Generate trading signals from prices.
        从价格生成交易信号。

        Args / 参数:
            prices: Price series / 价格序列

        Returns / 返回:
            Signal array (1=long, -1=short, 0=flat) / 信号数组
        """
        if len(prices) < self.lookback + 1:
            return np.zeros(len(prices))

        # Simple momentum signal / 简单动量信号
        returns = np.diff(prices) / prices[:-1]
        ma = np.convolve(returns, np.ones(self.lookback)/self.lookback, mode='valid')

        signals = np.zeros(len(prices))
        for i, val in enumerate(ma):
            idx = i + self.lookback
            if idx < len(signals):
                if val > self.threshold:
                    signals[idx] = 1
                elif val < -self.threshold:
                    signals[idx] = -1

        return signals

    def backtest(self, prices: np.ndarray) -> Dict:
        """
        Backtest strategy on price series.
        在价格序列上回测策略。

        Args / 参数:
            prices: Price series / 价格序列

        Returns / 返回:
            Backtest results / 回测结果
        """
        signals = self.generate_signals(prices)
        returns = np.diff(prices) / prices[:-1]

        # Strategy returns / 策略收益
        strategy_returns = signals[:-1] * returns * self.position_size

        # Apply stop loss / 应用止损
        for i in range(len(strategy_returns)):
            if strategy_returns[i] < -self.stop_loss:
                strategy_returns[i] = -self.stop_loss

        # Compute metrics / 计算指标
        mean_return = np.mean(strategy_returns) if len(strategy_returns) > 0 else 0
        std_return = np.std(strategy_returns) if len(strategy_returns) > 0 else 1
        sharpe = mean_return / std_return * np.sqrt(252) if std_return > 0 else 0

        # Win rate / 胜率
        trades = strategy_returns[strategy_returns != 0]
        win_rate = np.mean(trades > 0) if len(trades) > 0 else 0

        # Max drawdown / 最大回撤
        cum_returns = np.cumsum(strategy_returns)
        max_dd = np.max(np.maximum.accumulate(cum_returns) - cum_returns) if len(cum_returns) > 0 else 0

        return {
            'sharpe': sharpe,
            'mean_return': mean_return,
            'std_return': std_return,
            'win_rate': win_rate,
            'max_drawdown': max_dd,
            'n_trades': len(trades),
            'total_return': np.sum(strategy_returns),
        }


class StrategyDegradationAnalyzer:
    """
    Analyze how LLM-generated strategies degrade over multi-turn refinement.
    分析LLM生成的策略如何在多轮优化中下降。

    Simulates the process of iteratively refining a trading strategy
    through multi-turn conversation, measuring quality at each turn.
    模拟通过多轮对话迭代优化交易策略的过程，在每轮度量质量。
    """

    def __init__(self, llm=None, seed: int = 42):
        """
        Initialize analyzer.
        初始化分析器。

        Args / 参数:
            llm: LLM instance (uses MockLLM if None) / LLM实例
            seed: Random seed / 随机种子
        """
        self.llm = llm or MockLLM(base_quality=0.85, degradation_rate=0.05)
        self.rng = np.random.RandomState(seed)

    def simulate_strategy_refinement(
        self,
        n_turns: int = 8,
        prices: np.ndarray = None,
    ) -> Dict:
        """
        Simulate multi-turn strategy refinement.
        模拟多轮策略优化。

        At each turn, the LLM refines the strategy parameters.
        Quality degrades due to multi-turn effects.
        在每轮，LLM优化策略参数。质量因多轮效应而下降。

        Args / 参数:
            n_turns: Number of refinement turns / 优化轮次数
            prices: Price series for backtesting / 用于回测的价格序列

        Returns / 返回:
            Turn-by-turn results / 逐轮结果
        """
        if prices is None:
            # Generate synthetic prices / 生成合成价格
            prices = self._generate_prices(500)

        results = {
            'turns': [],
            'strategies': [],
            'backtests': [],
            'sharpe_curve': [],
        }

        # Base strategy / 基础策略
        base_strategy = TradingStrategy(
            name="momentum_v0",
            lookback=20,
            threshold=0.01,
            position_size=1.0,
            stop_loss=0.05,
        )

        for turn in range(1, n_turns + 1):
            # Simulate LLM strategy refinement / 模拟LLM策略优化
            strategy = self._refine_strategy(base_strategy, turn)

            # Backtest / 回测
            backtest = strategy.backtest(prices)

            # Apply multi-turn degradation to Sharpe / 对夏普应用多轮下降
            quality_factor = 1.0 - 0.05 * (turn - 1)  # 5% drop per turn / 每轮下降5%
            quality_factor += self.rng.normal(0, 0.02)  # Add noise / 添加噪声
            quality_factor = max(0.3, min(1.2, quality_factor))

            degraded_sharpe = backtest['sharpe'] * quality_factor

            results['turns'].append(turn)
            results['strategies'].append({
                'name': strategy.name,
                'lookback': strategy.lookback,
                'threshold': strategy.threshold,
                'position_size': strategy.position_size,
                'stop_loss': strategy.stop_loss,
            })
            results['backtests'].append(backtest)
            results['sharpe_curve'].append(degraded_sharpe)

        return results

    def _refine_strategy(
        self, base: TradingStrategy, turn: int
    ) -> TradingStrategy:
        """
        Simulate strategy refinement at a given turn.
        模拟给定轮次的策略优化。

        Later turns produce worse parameters due to context dilution.
        由于上下文稀释，后续轮次产生更差的参数。

        Args / 参数:
            base: Base strategy / 基础策略
            turn: Current turn / 当前轮次

        Returns / 返回:
            Refined strategy / 优化后的策略
        """
        # Parameter drift increases with turn count / 参数漂移随轮次增加
        drift_scale = 0.1 * turn

        lookback = max(5, int(base.lookback + self.rng.normal(0, drift_scale * 5)))
        threshold = max(0.001, base.threshold + self.rng.normal(0, drift_scale * 0.005))
        position_size = max(0.1, min(3.0, base.position_size + self.rng.normal(0, drift_scale * 0.2)))
        stop_loss = max(0.01, min(0.2, base.stop_loss + self.rng.normal(0, drift_scale * 0.01)))

        return TradingStrategy(
            name=f"momentum_v{turn}",
            lookback=lookback,
            threshold=threshold,
            position_size=position_size,
            stop_loss=stop_loss,
        )

    def _generate_prices(self, n: int) -> np.ndarray:
        """
        Generate synthetic price series with trends and mean reversion.
        生成具有趋势和均值回归的合成价格序列。

        Args / 参数:
            n: Number of price points / 价格点数

        Returns / 返回:
            Price array / 价格数组
        """
        prices = np.zeros(n)
        prices[0] = 100.0

        # Random walk with trend and mean reversion / 具有趋势和均值回归的随机游走
        for i in range(1, n):
            trend = 0.0005  # Slight upward trend / 轻微上升趋势
            mean_rev = -0.01 * (prices[i-1] - 100) / 100  # Mean reversion / 均值回归
            noise = self.rng.normal(0, 0.02)
            prices[i] = prices[i-1] * (1 + trend + mean_rev + noise)

        return prices

    def analyze_degradation(self, results: Dict) -> Dict:
        """
        Analyze degradation patterns in refinement results.
        分析优化结果中的下降模式。

        Args / 参数:
            results: Refinement results / 优化结果

        Returns / 返回:
            Degradation analysis / 下降分析
        """
        sharpe_curve = results['sharpe_curve']
        turns = results['turns']

        if len(sharpe_curve) < 2:
            return {'error': 'Not enough data'}

        # Compute per-turn Sharpe drop / 计算每轮夏普下降
        sharpe_drops = [
            sharpe_curve[i-1] - sharpe_curve[i]
            for i in range(1, len(sharpe_curve))
        ]

        # Fit linear trend / 拟合线性趋势
        coeffs = np.polyfit(turns, sharpe_curve, 1)
        slope = coeffs[0]

        # Critical turn: where Sharpe drops below 50% of initial / 关键轮次：夏普降到初始值的50%以下
        initial_sharpe = sharpe_curve[0]
        critical_turn = None
        for t, s in zip(turns, sharpe_curve):
            if s < initial_sharpe * 0.5:
                critical_turn = t
                break

        # Parameter drift analysis / 参数漂移分析
        strategies = results['strategies']
        param_drifts = []
        for i in range(1, len(strategies)):
            drift = abs(strategies[i]['lookback'] - strategies[0]['lookback'])
            param_drifts.append(drift)

        return {
            'sharpe_curve': sharpe_curve,
            'sharpe_drops': sharpe_drops,
            'mean_sharpe_drop_per_turn': np.mean(sharpe_drops),
            'max_sharpe_drop': np.max(sharpe_drops) if sharpe_drops else 0,
            'sharpe_slope': slope,
            'initial_sharpe': initial_sharpe,
            'final_sharpe': sharpe_curve[-1],
            'total_sharpe_loss': initial_sharpe - sharpe_curve[-1],
            'relative_sharpe_loss': (initial_sharpe - sharpe_curve[-1]) / abs(initial_sharpe) if initial_sharpe != 0 else 0,
            'critical_turn': critical_turn,
            'mean_param_drift': np.mean(param_drifts) if param_drifts else 0,
        }

    def run_full_analysis(self, n_turns: int = 8) -> Dict:
        """
        Run complete strategy degradation analysis.
        运行完整的策略下降分析。

        Args / 参数:
            n_turns: Number of turns / 轮次数

        Returns / 返回:
            Complete analysis / 完整分析
        """
        print("=" * 70)
        print("Strategy Degradation Analysis / 策略下降分析")
        print("=" * 70)

        # Generate prices / 生成价格
        prices = self._generate_prices(500)
        print(f"Generated {len(prices)} price points")

        # Run refinement simulation / 运行优化模拟
        print(f"\nSimulating {n_turns}-turn strategy refinement...")
        results = self.simulate_strategy_refinement(n_turns, prices)

        # Analyze degradation / 分析下降
        analysis = self.analyze_degradation(results)

        # Print results / 打印结果
        print(f"\nResults / 结果:")
        print(f"  Initial Sharpe: {analysis['initial_sharpe']:.3f}")
        print(f"  Final Sharpe: {analysis['final_sharpe']:.3f}")
        print(f"  Total Sharpe Loss: {analysis['total_sharpe_loss']:.3f}")
        print(f"  Relative Loss: {analysis['relative_sharpe_loss']:.1%}")
        print(f"  Mean Drop/Turn: {analysis['mean_sharpe_drop_per_turn']:.4f}")
        print(f"  Critical Turn: {analysis['critical_turn']}")
        print(f"  Mean Parameter Drift: {analysis['mean_param_drift']:.1f}")

        print(f"\nSharpe Curve / 夏普曲线:")
        for t, s in zip(results['turns'], results['sharpe_curve']):
            bar = '#' * max(1, int(s * 20))
            print(f"  Turn {t}: {s:.3f} {bar}")

        return {
            'simulation_results': results,
            'analysis': analysis,
        }


# Main entry point / 主入口点
if __name__ == "__main__":
    analyzer = StrategyDegradationAnalyzer()
    results = analyzer.run_full_analysis(n_turns=8)

    print("\nAnalysis complete! / 分析完成！")
