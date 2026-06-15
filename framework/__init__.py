# Framework package / 框架包
# LLMs Lost in Multi-Turn Conversation / LLM在多轮对话中迷失

"""
Multi-turn evaluation framework components.
多轮评估框架组件。

Modules / 模块:
- tasks: Generation task definitions / 生成任务定义
- turn_manager: Multi-turn conversation management / 多轮对话管理
- scorer: Aptitude and unreliability scoring / 能力和不可靠性评分
- simulator: Evaluation pipeline orchestration / 评估管道编排
"""

from framework.tasks import (
    GenerationTask,
    SummarizationTask,
    TranslationTask,
    CodeGenerationTask,
    QuestionAnsweringTask,
    CreativeWritingTask,
    DataExtractionTask,
)
from framework.turn_manager import TurnManager
from framework.scorer import AptitudeScorer, UnreliabilityScorer
from framework.simulator import MultiTurnSimulator

__all__ = [
    "GenerationTask",
    "SummarizationTask",
    "TranslationTask",
    "CodeGenerationTask",
    "QuestionAnsweringTask",
    "CreativeWritingTask",
    "DataExtractionTask",
    "TurnManager",
    "AptitudeScorer",
    "UnreliabilityScorer",
    "MultiTurnSimulator",
]
