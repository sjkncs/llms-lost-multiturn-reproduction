# Multi-Turn Reliability in Quantitative Finance
# 多轮对话在量化金融中的可靠性

## English

### Overview

The finding that LLMs experience 39% average performance degradation in multi-turn conversations has critical implications for quantitative finance applications where LLMs are used for:

1. **Strategy Generation**: Iterative refinement of trading strategies over multiple conversation turns
2. **Risk Analysis**: Multi-turn analysis of complex portfolio risks
3. **Code Generation**: Building trading systems through incremental code development

### Key Risks

- **Strategy Degradation**: Trading strategies may become less effective as they are refined over multiple turns
- **Overexcitement**: LLMs may become overly confident in later turns, leading to excessive risk-taking
- **Context Loss**: Earlier risk constraints may be forgotten in later turns

### Running the Analysis

```bash
# Test strategy degradation over turns
python quant/quant_strategy_degradation.py

# Detect overexcitement in strategy backtests
python quant/quant_overexcitement_detector.py
```

---

## 中文

### 概述

LLM在多轮对话中经历39%平均性能下降的发现对量化金融应用具有关键影响，其中LLM被用于：

1. **策略生成**：在多个对话轮次中迭代优化交易策略
2. **风险分析**：对复杂投资组合风险进行多轮分析
3. **代码生成**：通过增量代码开发构建交易系统

### 关键风险

- **策略下降**：交易策略可能在多个轮次的优化中变得不那么有效
- **过度兴奋**：LLM可能在后续轮次中变得过于自信，导致过度冒险
- **上下文丢失**：早期的风险约束可能在后续轮次中被遗忘

### 运行分析

```bash
# 测试策略跨轮次下降
python quant/quant_strategy_degradation.py

# 检测策略回测中的过度兴奋
python quant/quant_overexcitement_detector.py
```
