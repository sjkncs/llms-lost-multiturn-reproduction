"""
Turn manager for multi-turn conversation simulation
轮次管理器用于多轮对话模拟

This module manages the conversion of single-turn tasks into multi-turn
conversations with progressive information disclosure. It simulates
the conversation flow and tracks context across turns.

本模块管理将单轮任务转换为具有渐进信息披露的多轮对话。
它模拟对话流程并跨轮次跟踪上下文。

Key features / 关键特性:
- Progressive information disclosure / 渐进信息披露
- Context accumulation / 上下文累积
- Turn-by-turn conversation management / 逐轮对话管理
- History tracking / 历史跟踪
"""

from typing import Dict, List, Tuple, Optional
import json


class TurnManager:
    """
    Manage multi-turn conversation flow.
    管理多轮对话流程。

    This class handles:
    此类处理：
    - Building conversation history / 构建对话历史
    - Managing turn progression / 管理轮次进展
    - Tracking accumulated context / 跟踪累积上下文
    - Formatting prompts with history / 使用历史格式化提示
    """

    def __init__(self, max_turns: int = 10):
        """
        Initialize turn manager.
        初始化轮次管理器。

        Args / 参数:
            max_turns: Maximum number of turns / 最大轮次数
        """
        self.max_turns = max_turns

    def run_single_turn(
        self,
        prompt: str,
        llm,
    ) -> Dict:
        """
        Run a single-turn interaction.
        运行单轮交互。

        Args / 参数:
            prompt: Complete prompt / 完整提示
            llm: LLM instance / LLM实例

        Returns / 返回:
            Result dictionary with response / 带响应的结果字典
        """
        response = llm.generate(prompt, turn_number=1)

        return {
            'mode': 'single_turn',
            'prompt': prompt,
            'response': response,
            'turn_number': 1,
            'conversation_history': [],
        }

    def run_multi_turn(
        self,
        prompts: List[str],
        llm,
    ) -> Dict:
        """
        Run a multi-turn conversation.
        运行多轮对话。

        Args / 参数:
            prompts: List of prompts for each turn / 每个轮次的提示列表
            llm: LLM instance / LLM实例

        Returns / 返回:
            Result dictionary with all responses / 带所有响应的结果字典
        """
        conversation_history = []
        responses = []

        for turn_idx, prompt in enumerate(prompts):
            # Build full prompt with history / 使用历史构建完整提示
            full_prompt = self._build_prompt_with_history(
                prompt, conversation_history
            )

            # Get response / 获取响应
            response = llm.generate(full_prompt, turn_number=turn_idx + 1)
            responses.append(response)

            # Update history / 更新历史
            conversation_history.append({
                'turn': turn_idx + 1,
                'user': prompt,
                'assistant': response,
            })

        return {
            'mode': 'multi_turn',
            'n_turns': len(prompts),
            'prompts': prompts,
            'responses': responses,
            'final_response': responses[-1] if responses else "",
            'conversation_history': conversation_history,
        }

    def _build_prompt_with_history(
        self,
        current_prompt: str,
        history: List[Dict],
    ) -> str:
        """
        Build prompt including conversation history.
        构建包含对话历史的提示。

        Args / 参数:
            current_prompt: Current turn prompt / 当前轮次提示
            history: Previous turns / 之前的轮次

        Returns / 返回:
            Full prompt with history / 带历史的完整提示
        """
        if not history:
            return current_prompt

        # Build conversation context / 构建对话上下文
        parts = []
        for turn in history:
            parts.append(f"User: {turn['user']}")
            parts.append(f"Assistant: {turn['assistant']}")

        parts.append(f"User: {current_prompt}")

        return '\n\n'.join(parts)

    def analyze_turn_degradation(
        self,
        single_turn_result: Dict,
        multi_turn_results: Dict[int, Dict],
        scorer,
        sample: Dict,
    ) -> Dict:
        """
        Analyze performance degradation across turns.
        分析跨轮次的性能下降。

        Args / 参数:
            single_turn_result: Single-turn evaluation result / 单轮评估结果
            multi_turn_results: Results for different turn counts / 不同轮次数的结果
            scorer: Scoring function / 评分函数
            sample: Test sample / 测试样本

        Returns / 返回:
            Degradation analysis / 下降分析
        """
        single_score = scorer.score_response(
            sample, single_turn_result['response']
        )

        degradation_curve = [single_score]  # Turn 1 = single turn

        for n_turns in sorted(multi_turn_results.keys()):
            result = multi_turn_results[n_turns]
            score = scorer.score_response(sample, result['final_response'])
            degradation_curve.append(score)

        # Compute degradation metrics / 计算下降指标
        max_degradation = max(0, single_score - min(degradation_curve))
        avg_degradation = single_score - sum(degradation_curve) / len(degradation_curve)

        return {
            'single_turn_score': single_score,
            'degradation_curve': degradation_curve,
            'max_degradation': max_degradation,
            'avg_degradation': avg_degradation,
            'relative_drop': max_degradation / single_score if single_score > 0 else 0,
        }


class ConversationSimulator:
    """
    Simulate realistic multi-turn conversations.
    模拟真实的多轮对话。

    Adds realistic conversation elements like:
    添加真实的对话元素如：
    - Acknowledgment phrases / 确认短语
    - Clarification requests / 澄清请求
    - Context references / 上下文引用
    """

    def __init__(self, seed: int = 42):
        """
        Initialize simulator.
        初始化模拟器。

        Args / 参数:
            seed: Random seed / 随机种子
        """
        import random
        self.rng = random.Random(seed)

        self.acknowledgments = [
            "Got it.", "I understand.", "Okay.", "Understood.",
            "明白了。", "好的。", "了解了。",
        ]

        self.transitions = [
            "Now, ", "Next, ", "Also, ", "Furthermore, ",
            "接下来，", "另外，", "此外，",
        ]

    def add_realistic_elements(self, prompts: List[str]) -> List[str]:
        """
        Add realistic conversation elements to prompts.
        向提示添加真实的对话元素。

        Args / 参数:
            prompts: Original prompts / 原始提示

        Returns / 返回:
            Enhanced prompts / 增强的提示
        """
        enhanced = []

        for i, prompt in enumerate(prompts):
            if i == 0:
                enhanced.append(prompt)
            else:
                # Add transition / 添加过渡
                transition = self.rng.choice(self.transitions)
                enhanced.append(f"{transition}{prompt}")

        return enhanced

    def simulate_user_followup(
        self, turn_idx: int, n_turns: int
    ) -> Optional[str]:
        """
        Generate a simulated user follow-up message.
        生成模拟的用户后续消息。

        Args / 参数:
            turn_idx: Current turn index / 当前轮次索引
            n_turns: Total turns / 总轮次

        Returns / 返回:
            Follow-up message or None / 后续消息或None
        """
        if turn_idx == 0:
            return None

        if turn_idx == n_turns - 1:
            return "Please provide your final answer now."

        # 30% chance of follow-up / 30%概率的后续
        if self.rng.random() < 0.3:
            return self.rng.choice(self.acknowledgments)

        return None


# Test the turn manager / 测试轮次管理器
if __name__ == "__main__":
    print("Testing Turn Manager / 测试轮次管理器")
    print("=" * 70)

    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from models.mock_llm import MockLLM

    # Create components / 创建组件
    turn_manager = TurnManager(max_turns=5)
    llm = MockLLM(base_quality=0.85, degradation_rate=0.05)

    # Test single turn / 测试单轮
    single_prompt = "What is the capital of France?"
    single_result = turn_manager.run_single_turn(single_prompt, llm)
    print(f"\nSingle turn response: {single_result['response'][:100]}")

    # Test multi-turn / 测试多轮
    multi_prompts = [
        "I'll ask you about geography.",
        "The country I'm thinking of is in Europe.",
        "It's known for the Eiffel Tower.",
        "What is its capital?",
    ]
    multi_result = turn_manager.run_multi_turn(multi_prompts, llm)
    print(f"\nMulti-turn ({multi_result['n_turns']} turns):")
    print(f"Final response: {multi_result['final_response'][:100]}")

    print(f"\nConversation history:")
    for turn in multi_result['conversation_history']:
        print(f"  Turn {turn['turn']}: {turn['user'][:50]}...")

    print("\nTest passed! / 测试通过！")
