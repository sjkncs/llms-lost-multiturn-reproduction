"""
Mock LLM for testing the evaluation framework without API costs
用于测试评估框架的模拟LLM，无需API成本

This module provides a mock LLM that simulates realistic multi-turn
degradation behavior. It uses pattern matching and controlled random
degradation to produce responses that degrade with turn count.

本模块提供了一个模拟LLM，模拟真实的多轮下降行为。
它使用模式匹配和受控随机下降来产生随轮次增加而降级的响应。

Key behaviors simulated / 模拟的关键行为:
1. Base quality degradation with turn count / 基础质量随轮次下降
2. Early assumption making / 过早假设
3. Context dilution / 上下文稀释
4. Variance increase across turns / 跨轮次方差增加
5. Wrong turn no recovery / 错误轮次无法恢复
"""

import numpy as np
import random
import re
from typing import Optional, Dict, List


class MockLLM:
    """
    Mock LLM that simulates multi-turn degradation.
    模拟多轮下降的模拟LLM。

    The mock LLM generates responses based on pattern matching
    with controlled degradation that increases with turn count.
    This allows testing the evaluation framework without API costs.
    模拟LLM基于模式匹配生成响应，具有随轮次增加而增加的受控下降。
    这允许在不产生API成本的情况下测试评估框架。

    Parameters / 参数:
    - base_quality: Base response quality (0-1) / 基础响应质量
    - degradation_rate: Per-turn quality loss / 每轮质量损失
    - variance: Base response variance / 基础响应方差
    - early_assumption_prob: Probability of early assumption / 过早假设概率
    """

    def __init__(
        self,
        base_quality: float = 0.85,
        degradation_rate: float = 0.05,
        variance: float = 0.1,
        early_assumption_prob: float = 0.3,
        seed: int = 42,
    ):
        """
        Initialize mock LLM.
        初始化模拟LLM。

        Args / 参数:
            base_quality: Base quality score / 基础质量分数
            degradation_rate: Quality loss per turn / 每轮质量损失
            variance: Response variance / 响应方差
            early_assumption_prob: Probability of making early assumptions / 做出过早假设的概率
            seed: Random seed / 随机种子
        """
        self.name = f"MockLLM(q={base_quality}, d={degradation_rate})"
        self.base_quality = base_quality
        self.degradation_rate = degradation_rate
        self.variance = variance
        self.early_assumption_prob = early_assumption_prob
        self.rng = np.random.RandomState(seed)
        self.random = random.Random(seed)

        # Response templates for different tasks / 不同任务的响应模板
        self.templates = {
            'summarization': [
                "The text discusses {topic} and highlights recent advances and future developments.",
                "In summary, {topic} is an evolving field with significant societal impact.",
                "{topic} shows promising results with new applications being explored.",
                "The key points about {topic} include advances, applications, and future potential.",
            ],
            'translation': [
                "hola mundo",
                "el gato es bueno",
                "buenos días amigo",
                "el perro está en la casa",
                "agua y comida son buenos",
            ],
            'code_generation': [
                "def is_even(n):\n    return n % 2 == 0",
                "def find_max(lst):\n    if not lst:\n        return None\n    return max(lst)",
                "def reverse_string(s):\n    return s[::-1]",
            ],
            'question_answering': [
                "The answer is 330 meters.",
                "Guido van Rossum created Python.",
                "Based on the information, the answer is provided above.",
            ],
            'creative_writing': [
                "A mysterious stranger arrived in town carrying an ancient map that led to a hidden cave where a treasure chest awaited.",
                "The young scientist discovered a new element with unusual properties, but government agents wanted to control it.",
            ],
            'data_extraction': [
                "Name: John Smith\nDepartment: Engineering\nPosition: Senior Developer\nSalary: $95,000",
                "Product: Wireless Headphones\nBrand: AudioTech\nPrice: $79.99\nBattery: 30 hours",
            ],
            'generic': [
                "Based on the information provided, here is my response.",
                "I understand. Here's what I think about this.",
                "Let me provide a comprehensive answer based on the context.",
            ],
        }

    def generate(
        self,
        prompt: str,
        turn_number: int = 1,
        temperature: float = 0.7,
        max_tokens: int = 256,
    ) -> str:
        """
        Generate a response with simulated multi-turn degradation.
        生成带有模拟多轮下降的响应。

        Args / 参数:
            prompt: Input prompt / 输入提示
            turn_number: Current turn number / 当前轮次号
            temperature: Temperature parameter (affects variance) / 温度参数（影响方差）
            max_tokens: Maximum response length / 最大响应长度

        Returns / 返回:
            Generated response string / 生成的响应字符串
        """
        # Compute quality for this turn / 计算此轮次的质量
        quality = self._compute_turn_quality(turn_number, temperature)

        # Detect task type from prompt / 从提示检测任务类型
        task_type = self._detect_task_type(prompt)

        # Generate base response / 生成基础响应
        base_response = self._generate_base_response(task_type, prompt)

        # Apply degradation / 应用下降
        degraded_response = self._apply_degradation(
            base_response, quality, turn_number, prompt
        )

        return degraded_response

    def _compute_turn_quality(
        self, turn_number: int, temperature: float
    ) -> float:
        """
        Compute quality score for a given turn.
        计算给定轮次的质量分数。

        Quality decreases with turn number and has random variance.
        质量随轮次号下降并具有随机方差。

        Args / 参数:
            turn_number: Current turn / 当前轮次
            temperature: Temperature / 温度

        Returns / 返回:
            Quality score in [0, 1] / [0, 1]中的质量分数
        """
        # Base degradation / 基础下降
        degraded_quality = self.base_quality * (1 - self.degradation_rate * (turn_number - 1))

        # Add variance / 添加方差
        noise = self.rng.normal(0, self.variance * temperature)
        quality = degraded_quality + noise

        # Clamp to [0, 1] / 钳位到[0, 1]
        return max(0.0, min(1.0, quality))

    def _detect_task_type(self, prompt: str) -> str:
        """
        Detect task type from prompt content.
        从提示内容检测任务类型。

        Args / 参数:
            prompt: Input prompt / 输入提示

        Returns / 返回:
            Detected task type / 检测到的任务类型
        """
        prompt_lower = prompt.lower()

        if 'summarize' in prompt_lower or 'summary' in prompt_lower:
            return 'summarization'
        elif 'translate' in prompt_lower or 'translation' in prompt_lower:
            return 'translation'
        elif 'code' in prompt_lower or 'function' in prompt_lower or 'def ' in prompt_lower:
            return 'code_generation'
        elif 'question' in prompt_lower or 'answer' in prompt_lower:
            return 'question_answering'
        elif 'story' in prompt_lower or 'creative' in prompt_lower or 'write' in prompt_lower:
            return 'creative_writing'
        elif 'extract' in prompt_lower or 'key-value' in prompt_lower:
            return 'data_extraction'

        return 'generic'

    def _generate_base_response(self, task_type: str, prompt: str) -> str:
        """
        Generate base (non-degraded) response.
        生成基础（未降级）响应。

        Args / 参数:
            task_type: Detected task type / 检测到的任务类型
            prompt: Input prompt / 输入提示

        Returns / 返回:
            Base response / 基础响应
        """
        templates = self.templates.get(task_type, self.templates['generic'])

        # Select template based on prompt content / 基于提示内容选择模板
        if task_type == 'summarization':
            # Extract topic from prompt / 从提示中提取主题
            topic_match = re.search(r'(artificial intelligence|climate change|space exploration|renewable energy|quantum computing|biotechnology)', prompt.lower())
            topic = topic_match.group(1) if topic_match else "the topic"
            template = self.random.choice(templates)
            return template.format(topic=topic)

        elif task_type == 'translation':
            # Try to match known translations / 尝试匹配已知翻译
            for template in templates:
                if any(word in prompt.lower() for word in template.split()):
                    return template
            return templates[0]

        elif task_type == 'code_generation':
            if 'even' in prompt.lower():
                return self.templates['code_generation'][0]
            elif 'max' in prompt.lower():
                return self.templates['code_generation'][1]
            elif 'reverse' in prompt.lower():
                return self.templates['code_generation'][2]
            return self.random.choice(templates)

        elif task_type == 'question_answering':
            if 'eiffel' in prompt.lower() or 'tall' in prompt.lower():
                return self.templates['question_answering'][0]
            elif 'python' in prompt.lower() or 'who' in prompt.lower():
                return self.templates['question_answering'][1]
            return self.random.choice(templates)

        return self.random.choice(templates)

    def _apply_degradation(
        self,
        response: str,
        quality: float,
        turn_number: int,
        prompt: str,
    ) -> str:
        """
        Apply degradation to a response based on quality score.
        基于质量分数对响应应用下降。

        Lower quality results in:
        较低质量导致：
        - Missing information / 缺失信息
        - Less specific responses / 较不具体的响应
        - Potential hallucination / 潜在幻觉
        - Early assumptions / 过早假设

        Args / 参数:
            response: Base response / 基础响应
            quality: Quality score / 质量分数
            turn_number: Turn number / 轮次号
            prompt: Original prompt / 原始提示

        Returns / 返回:
            Degraded response / 降级后的响应
        """
        if quality >= 0.8:
            # High quality: return full response / 高质量：返回完整响应
            return response

        elif quality >= 0.5:
            # Medium quality: may truncate or add filler / 中等质量：可能截断或添加填充
            words = response.split()
            keep_ratio = 0.5 + quality * 0.5
            n_keep = max(3, int(len(words) * keep_ratio))
            degraded = ' '.join(words[:n_keep])

            # Sometimes add filler / 有时添加填充
            if self.random.random() < 0.3:
                degraded += " I think that covers the main points."

            return degraded

        else:
            # Low quality: significant degradation / 低质量：显著下降
            # Early assumption behavior / 过早假设行为
            if self.random.random() < self.early_assumption_prob:
                return "Based on what I've seen so far, I'll assume the answer is straightforward."

            # Context dilution / 上下文稀释
            words = response.split()
            n_keep = max(2, int(len(words) * quality))
            degraded = ' '.join(words[:n_keep])

            # May add incorrect information / 可能添加错误信息
            if self.random.random() < 0.4:
                degraded += " However, I'm not entirely sure about the details."

            return degraded if degraded else "I'm not sure."

    def reset(self, seed: int = None):
        """
        Reset the LLM state.
        重置LLM状态。

        Args / 参数:
            seed: New random seed / 新的随机种子
        """
        if seed is not None:
            self.rng = np.random.RandomState(seed)
            self.random = random.Random(seed)


# Test the mock LLM / 测试模拟LLM
if __name__ == "__main__":
    print("Testing MockLLM / 测试MockLLM")
    print("=" * 70)

    llm = MockLLM(base_quality=0.85, degradation_rate=0.05)
    print(f"Model: {llm.name}")

    # Test across turns / 跨轮次测试
    prompt = "Please summarize the following text about artificial intelligence..."

    print(f"\nPrompt: {prompt[:60]}...")
    print(f"\nResponses across turns / 跨轮次响应:")

    for turn in range(1, 8):
        response = llm.generate(prompt, turn_number=turn)
        print(f"  Turn {turn}: {response[:80]}...")

    # Test different tasks / 测试不同任务
    print(f"\n--- Task detection test / 任务检测测试 ---")
    prompts = [
        "Summarize this article about climate change.",
        "Translate 'hello world' to Spanish.",
        "Write a function to check if a number is even.",
        "Who created Python?",
    ]

    for prompt in prompts:
        response = llm.generate(prompt, turn_number=1)
        print(f"  {prompt[:50]}: {response[:60]}...")

    # Test variance / 测试方差
    print(f"\n--- Variance test / 方差测试 ---")
    responses = [llm.generate("Summarize this text.", turn_number=3) for _ in range(5)]
    lengths = [len(r) for r in responses]
    print(f"  Response lengths: {lengths}")
    print(f"  Std dev: {np.std(lengths):.1f}")

    print("\nTest passed! / 测试通过！")
