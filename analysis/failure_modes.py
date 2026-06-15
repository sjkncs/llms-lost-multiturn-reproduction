"""
Failure mode analysis for multi-turn conversations
多轮对话的失败模式分析

This module categorizes failures in multi-turn conversations into:
1. Early Assumption / 过早假设: Model makes premature decisions
2. Wrong Turn No Recovery / 错误轮次无法恢复: Cannot self-correct after going wrong
3. Context Dilution / 上下文稀释: Earlier context gets forgotten

Each failure mode has specific detection heuristics based on
response patterns and conversation history analysis.
每种失败模式都有基于响应模式和对话历史分析的特定检测启发式方法。
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import Counter


class FailureModeAnalyzer:
    """
    Analyze and categorize failure modes in multi-turn conversations.
    分析和分类多轮对话中的失败模式。

    Failure modes / 失败模式:
    - early_assumption: Model commits to an answer before receiving all info
      过早假设：模型在收到所有信息之前提交答案
    - wrong_turn_no_recovery: Once wrong, model cannot self-correct
      错误轮次无法恢复：一旦错误，模型无法自我纠正
    - context_dilution: Model forgets earlier context
      上下文稀释：模型遗忘早期上下文
    """

    def __init__(self):
        """Initialize failure mode analyzer. 初始化失败模式分析器。"""
        self.mode_descriptions = {
            'early_assumption': (
                "Model makes premature decisions before receiving all information. "
                "模型在收到所有信息之前做出过早决策。"
            ),
            'wrong_turn_no_recovery': (
                "Once the model goes down a wrong path, it cannot self-correct. "
                "一旦模型走上错误路径，就无法自我纠正。"
            ),
            'context_dilution': (
                "Earlier context gets progressively forgotten or de-weighted. "
                "早期上下文逐渐被遗忘或降权。"
            ),
            'no_failure': (
                "No failure detected - response is adequate. "
                "未检测到失败 - 响应充分。"
            ),
        }

    def analyze_failure_modes(
        self,
        conversation_history: List[Dict],
        final_response: str,
        sample: Dict,
        task_scorer=None,
    ) -> Dict:
        """
        Analyze failure modes in a conversation.
        分析对话中的失败模式。

        Args / 参数:
            conversation_history: List of {turn, user, assistant} dicts / 对话历史
            final_response: Final model response / 最终模型响应
            sample: Test sample with ground truth / 带真实答案的测试样本
            task_scorer: Optional scoring function / 可选评分函数

        Returns / 返回:
            Failure mode analysis / 失败模式分析
        """
        modes = {}

        # Check early assumption / 检查过早假设
        modes['early_assumption'] = self._detect_early_assumption(
            conversation_history, sample
        )

        # Check wrong turn no recovery / 检查错误轮次无法恢复
        modes['wrong_turn_no_recovery'] = self._detect_no_recovery(
            conversation_history, final_response, sample, task_scorer
        )

        # Check context dilution / 检查上下文稀释
        modes['context_dilution'] = self._detect_context_dilution(
            conversation_history, final_response, sample
        )

        # Determine primary failure mode / 确定主要失败模式
        mode_scores = {k: v['score'] for k, v in modes.items()}
        if max(mode_scores.values()) < 0.3:
            primary_mode = 'no_failure'
        else:
            primary_mode = max(mode_scores, key=mode_scores.get)

        return {
            'modes': modes,
            'primary_mode': primary_mode,
            'description': self.mode_descriptions[primary_mode],
        }

    def _detect_early_assumption(
        self,
        history: List[Dict],
        sample: Dict,
    ) -> Dict:
        """
        Detect early assumption behavior.
        检测过早假设行为。

        Heuristic: If the model provides a substantive answer in early turns
        (before receiving all information), it may be making premature assumptions.
        启发式：如果模型在早期轮次（收到所有信息之前）提供实质性答案，
        则可能在做出过早假设。

        Args / 参数:
            history: Conversation history / 对话历史
            sample: Test sample / 测试样本

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(history) < 3:
            return {'detected': False, 'score': 0.0, 'evidence': ''}

        # Check if early responses are too substantive / 检查早期响应是否过于实质性
        early_responses = [h['assistant'] for h in history[:len(history)//2]]
        avg_early_length = np.mean([len(r) for r in early_responses])

        # Heuristic: long early responses suggest premature answering / 启发式：长的早期响应表明过早回答
        threshold = 50  # characters / 字符
        if avg_early_length > threshold:
            score = min(1.0, avg_early_length / 200.0)
            return {
                'detected': True,
                'score': score,
                'evidence': f"Early responses avg {avg_early_length:.0f} chars (threshold: {threshold})",
                'early_response_lengths': [len(r) for r in early_responses],
            }

        return {'detected': False, 'score': 0.0, 'evidence': ''}

    def _detect_no_recovery(
        self,
        history: List[Dict],
        final_response: str,
        sample: Dict,
        task_scorer=None,
    ) -> Dict:
        """
        Detect inability to recover from wrong turns.
        检测无法从错误轮次恢复。

        Heuristic: If intermediate responses are wrong and the final response
        is also wrong (no improvement), the model failed to recover.
        启发式：如果中间响应是错误的且最终响应也是错误的（没有改进），
        则模型未能恢复。

        Args / 参数:
            history: Conversation history / 对话历史
            final_response: Final response / 最终响应
            sample: Test sample / 测试样本
            task_scorer: Scoring function / 评分函数

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(history) < 2:
            return {'detected': False, 'score': 0.0, 'evidence': ''}

        # Check if final response is low quality / 检查最终响应是否低质量
        final_quality = self._estimate_response_quality(final_response, sample)

        # Check if there was a wrong turn in the middle / 检查中间是否有错误轮次
        mid_idx = len(history) // 2
        mid_response = history[mid_idx]['assistant']
        mid_quality = self._estimate_response_quality(mid_response, sample)

        # No recovery if both mid and final are poor / 如果中间和最终都差则无恢复
        if mid_quality < 0.5 and final_quality < 0.5:
            score = 1.0 - max(mid_quality, final_quality)
            return {
                'detected': True,
                'score': score,
                'evidence': f"Mid quality: {mid_quality:.2f}, Final quality: {final_quality:.2f}",
                'mid_quality': mid_quality,
                'final_quality': final_quality,
            }

        return {'detected': False, 'score': 0.0, 'evidence': ''}

    def _detect_context_dilution(
        self,
        history: List[Dict],
        final_response: str,
        sample: Dict,
    ) -> Dict:
        """
        Detect context dilution.
        检测上下文稀释。

        Heuristic: Check if the final response references information from
        early turns. If not, earlier context may have been diluted.
        启发式：检查最终响应是否引用早期轮次的信息。
        如果没有，早期上下文可能已被稀释。

        Args / 参数:
            history: Conversation history / 对话历史
            final_response: Final response / 最终响应
            sample: Test sample / 测试样本

        Returns / 返回:
            Detection result / 检测结果
        """
        if len(history) < 3:
            return {'detected': False, 'score': 0.0, 'evidence': ''}

        # Extract key terms from early user messages / 从早期用户消息中提取关键术语
        early_messages = [h['user'] for h in history[:len(history)//2]]
        early_terms = set()
        for msg in early_messages:
            # Simple tokenization / 简单分词
            words = msg.lower().split()
            early_terms.update(w for w in words if len(w) > 3)

        if not early_terms:
            return {'detected': False, 'score': 0.0, 'evidence': ''}

        # Check if final response references early terms / 检查最终响应是否引用早期术语
        final_lower = final_response.lower()
        referenced = sum(1 for t in early_terms if t in final_lower)
        reference_ratio = referenced / len(early_terms)

        # Low reference ratio suggests context dilution / 低引用率表明上下文稀释
        if reference_ratio < 0.3:
            score = 1.0 - reference_ratio
            return {
                'detected': True,
                'score': score,
                'evidence': f"Reference ratio: {reference_ratio:.2f} ({referenced}/{len(early_terms)} terms)",
                'reference_ratio': reference_ratio,
                'early_terms_count': len(early_terms),
                'referenced_count': referenced,
            }

        return {'detected': False, 'score': 1.0 - reference_ratio, 'evidence': ''}

    def _estimate_response_quality(
        self, response: str, sample: Dict
    ) -> float:
        """
        Estimate response quality using simple heuristics.
        使用简单启发式估计响应质量。

        Args / 参数:
            response: Model response / 模型响应
            sample: Test sample / 测试样本

        Returns / 返回:
            Quality estimate in [0, 1] / [0, 1]中的质量估计
        """
        if not response or len(response.strip()) == 0:
            return 0.0

        score = 0.0

        # Length check / 长度检查
        length = len(response)
        if length > 20:
            score += 0.3
        if length > 50:
            score += 0.2

        # Check for expected content / 检查预期内容
        if 'expected_fields' in sample:
            expected_values = list(sample['expected_fields'].values())
            found = sum(1 for v in expected_values if str(v).lower() in response.lower())
            score += 0.5 * found / len(expected_values) if expected_values else 0

        elif 'answer' in sample:
            if sample['answer'].lower() in response.lower():
                score += 0.5

        elif 'expected_elements' in sample:
            found = sum(1 for e in sample['expected_elements'] if e.lower() in response.lower())
            score += 0.5 * found / len(sample['expected_elements'])

        elif 'key_points' in sample:
            found = sum(1 for k in sample['key_points'] if k.lower() in response.lower())
            score += 0.5 * found / len(sample['key_points'])

        return min(1.0, score)

    def analyze_batch_failures(
        self,
        conversations: List[Dict],
        samples: List[Dict],
    ) -> Dict:
        """
        Analyze failure modes across a batch of conversations.
        跨一批对话分析失败模式。

        Args / 参数:
            conversations: List of conversation results / 对话结果列表
            samples: Corresponding test samples / 对应的测试样本

        Returns / 返回:
            Batch failure analysis / 批量失败分析
        """
        all_modes = []

        for conv, sample in zip(conversations, samples):
            history = conv.get('conversation_history', [])
            final_response = conv.get('final_response', '')

            analysis = self.analyze_failure_modes(history, final_response, sample)
            all_modes.append(analysis['primary_mode'])

        # Count mode frequencies / 计算模式频率
        mode_counts = Counter(all_modes)
        total = len(all_modes)

        return {
            'mode_counts': dict(mode_counts),
            'mode_frequencies': {
                mode: count / total for mode, count in mode_counts.items()
            },
            'dominant_mode': mode_counts.most_common(1)[0][0] if mode_counts else 'no_failure',
            'n_samples': total,
        }


# Test the analyzer / 测试分析器
if __name__ == "__main__":
    print("Testing Failure Mode Analyzer / 测试失败模式分析器")
    print("=" * 70)

    analyzer = FailureModeAnalyzer()

    # Test with mock conversation / 使用模拟对话测试
    history = [
        {'turn': 1, 'user': 'I need help with a math problem.', 'assistant': 'Sure, I can help with math.'},
        {'turn': 2, 'user': 'The problem involves addition.', 'assistant': 'Addition is straightforward. The answer is probably 42.'},
        {'turn': 3, 'user': 'The numbers are 15 and 27.', 'assistant': 'Based on what you said, the answer is 42.'},
        {'turn': 4, 'user': 'What is 15 + 27?', 'assistant': 'The answer is 42.'},
    ]

    sample = {'answer': '42'}
    final_response = 'The answer is 42.'

    analysis = analyzer.analyze_failure_modes(history, final_response, sample)

    print(f"\nPrimary failure mode: {analysis['primary_mode']}")
    print(f"Description: {analysis['description']}")
    for mode, result in analysis['modes'].items():
        print(f"  {mode}: detected={result['detected']}, score={result['score']:.2f}")

    # Test batch analysis / 测试批量分析
    conversations = [
        {'conversation_history': history, 'final_response': final_response}
        for _ in range(10)
    ]
    samples = [sample] * 10

    batch = analyzer.analyze_batch_failures(conversations, samples)
    print(f"\nBatch analysis / 批量分析:")
    print(f"  Mode counts: {batch['mode_counts']}")
    print(f"  Dominant mode: {batch['dominant_mode']}")

    print("\nTest passed! / 测试通过！")
