# Analysis package / 分析包
# LLMs Lost in Multi-Turn Conversation / LLM在多轮对话中迷失

"""
Result analysis and visualization components.
结果分析和可视化组件。

Modules / 模块:
- degradation_curve: Performance vs turn count analysis / 性能vs轮次数分析
- failure_modes: Failure categorization / 失败分类
- report_generator: Summary statistics generation / 汇总统计生成
"""

from analysis.degradation_curve import DegradationCurveAnalyzer
from analysis.failure_modes import FailureModeAnalyzer
from analysis.report_generator import ReportGenerator

__all__ = [
    "DegradationCurveAnalyzer",
    "FailureModeAnalyzer",
    "ReportGenerator",
]
