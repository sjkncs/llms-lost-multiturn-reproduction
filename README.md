# LLMs Get Lost In Multi-Turn Conversation - Paper Reproduction
# LLM在多轮对话中迷失 - 论文复现

<p align="center">
  <a href="#english">English</a> •
  <a href="#中文">中文</a>
</p>

---

## English

### Paper Information

**Title:** LLMs Get Lost In Multi-Turn Conversation  
**Authors:** Laban et al.  
**Affiliation:** Microsoft Research  
**Venue:** ICLR 2026 Outstanding Paper  
**Core Contribution:** Large-scale evaluation showing 39% average performance drop across 6 generation tasks in multi-turn vs single-turn settings.

### Key Findings

**39% Average Performance Drop**  
LLMs experience significant degradation when tasks are decomposed into multi-turn conversations rather than presented in a single turn.

**Aptitude-Unreliability Decomposition**  
The degradation decomposes into two components:
- **Aptitude Loss**: Systematic capability reduction when information is spread across turns
- **Unreliability Increase**: Variance and inconsistency growth across turns

**Wrong Turn No Recovery**  
LLMs make early assumptions and struggle to recover from wrong turns, with performance degrading monotonically as turn count increases.

### What This Reproduction Does

Since this is an **empirical evaluation paper**, reproduction means:
1. Implementing the multi-turn evaluation framework
2. Creating test scenarios for 6 generation tasks
3. Running the degradation analysis with mock LLMs
4. Measuring aptitude loss and unreliability increase

### Installation

```bash
pip install -r requirements.txt
```

### Running Evaluation

```bash
# Run full evaluation suite
python run_evaluation.py --config configs/default.yaml

# Analyze results
python evaluate.py

# Run specific task
python run_evaluation.py --task summarization --turns 4
```

### Project Structure

```
├── framework/           # Evaluation framework
│   ├── tasks.py            # 6 generation task definitions
│   ├── turn_manager.py     # Multi-turn conversation management
│   ├── scorer.py           # Aptitude + unreliability scoring
│   └── simulator.py        # Evaluation pipeline
├── models/              # LLM interfaces
│   └── mock_llm.py         # Mock LLM for testing
├── analysis/            # Result analysis
│   ├── degradation_curve.py    # Performance vs turn count
│   ├── failure_modes.py        # Failure categorization
│   └── report_generator.py     # Summary statistics
├── quant/               # Finance applications
│   ├── quant_strategy_degradation.py
│   └── quant_overexcitement_detector.py
├── run_evaluation.py    # Main entry point
└── evaluate.py          # Result comparison
```

### Using Mock LLM

The framework includes a mock LLM that simulates multi-turn degradation without requiring API keys:

```python
from models.mock_llm import MockLLM

llm = MockLLM(base_quality=0.85, degradation_rate=0.05)
response = llm.generate(prompt, turn_number=3)
```

---

## 中文

### 论文信息

**标题：** LLMs Get Lost In Multi-Turn Conversation  
**作者：** Laban et al.  
**机构：** Microsoft Research  
**发表：** ICLR 2026 Outstanding Paper  
**核心贡献：** 大规模评估显示6个生成任务在多轮vs单轮设置下平均性能下降39%。

### 核心发现

**39%平均性能下降**  
当任务被分解为多轮对话而非在单轮中呈现时，LLM经历显著下降。

**能力-不可靠性分解**  
下降分解为两个组成部分：
- **能力损失（Aptitude Loss）**：当信息分布在多个轮次中时，系统性能力降低
- **不可靠性增加（Unreliability Increase）**：跨轮次的方差和不一致性增长

**错误轮次无法恢复**  
LLM做出过早假设并难以从错误轮次中恢复，性能随轮次增加而单调下降。

### 复现内容

由于这是**经验评估论文**，复现意味着：
1. 实现多轮评估框架
2. 为6个生成任务创建测试场景
3. 使用模拟LLM运行下降分析
4. 度量能力损失和不可靠性增加

### 安装

```bash
pip install -r requirements.txt
```

### 运行评估

```bash
# 运行完整评估套件
python run_evaluation.py --config configs/default.yaml

# 分析结果
python evaluate.py

# 运行特定任务
python run_evaluation.py --task summarization --turns 4
```

### 项目结构

```
├── framework/           # 评估框架
│   ├── tasks.py            # 6个生成任务定义
│   ├── turn_manager.py     # 多轮对话管理
│   ├── scorer.py           # 能力 + 不可靠性评分
│   └── simulator.py        # 评估管道
├── models/              # LLM接口
│   └── mock_llm.py         # 用于测试的模拟LLM
├── analysis/            # 结果分析
│   ├── degradation_curve.py    # 性能vs轮次数
│   ├── failure_modes.py        # 失败分类
│   └── report_generator.py     # 汇总统计
├── quant/               # 金融应用
│   ├── quant_strategy_degradation.py
│   └── quant_overexcitement_detector.py
├── run_evaluation.py    # 主入口点
└── evaluate.py          # 结果比较
```

### 使用模拟LLM

框架包含一个模拟LLM，可以模拟多轮下降而无需API密钥：

```python
from models.mock_llm import MockLLM

llm = MockLLM(base_quality=0.85, degradation_rate=0.05)
response = llm.generate(prompt, turn_number=3)
```

---

## Citation

```bibtex
@inproceedings{laban2026llms,
  title={LLMs Get Lost In Multi-Turn Conversation},
  author={Laban, Philippe and others},
  booktitle={International Conference on Learning Representations},
  year={2026},
  organization={Microsoft Research}
}
```
