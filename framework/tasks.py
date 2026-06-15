"""
Generation task definitions for multi-turn evaluation
生成任务定义用于多轮评估

This module defines the 6 generation tasks used in the evaluation:
1. Summarization / 摘要
2. Translation / 翻译
3. Code Generation / 代码生成
4. Question Answering / 问答
5. Creative Writing / 创意写作
6. Data Extraction / 数据提取

Each task provides:
- Sample generation (with ground truth) / 样本生成（带真实答案）
- Single-turn prompt construction / 单轮提示构建
- Multi-turn prompt decomposition / 多轮提示分解
- Quality scoring / 质量评分
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple, Optional
import random
import json


class GenerationTask(ABC):
    """
    Abstract base class for generation tasks.
    生成任务的抽象基类。

    Each task must implement:
    - generate_samples: Create test instances / 创建测试实例
    - build_single_turn_prompt: Full prompt for single-turn / 单轮的完整提示
    - decompose_to_multi_turn: Split into multiple turns / 拆分为多个轮次
    - score_response: Evaluate response quality / 评估响应质量
    """

    def __init__(self, name: str, description: str):
        """
        Initialize task.
        初始化任务。

        Args / 参数:
            name: Task name / 任务名称
            description: Task description / 任务描述
        """
        self.name = name
        self.description = description

    @abstractmethod
    def generate_samples(self, n: int) -> List[Dict]:
        """
        Generate test samples with ground truth.
        生成带真实答案的测试样本。

        Args / 参数:
            n: Number of samples / 样本数

        Returns / 返回:
            List of sample dictionaries / 样本字典列表
        """
        pass

    @abstractmethod
    def build_single_turn_prompt(self, sample: Dict) -> str:
        """
        Build complete single-turn prompt.
        构建完整的单轮提示。

        Args / 参数:
            sample: Test sample / 测试样本

        Returns / 返回:
            Complete prompt string / 完整提示字符串
        """
        pass

    @abstractmethod
    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """
        Decompose task into multiple turns.
        将任务分解为多个轮次。

        Args / 参数:
            sample: Test sample / 测试样本
            n_turns: Number of turns / 轮次数

        Returns / 返回:
            List of prompts for each turn / 每个轮次的提示列表
        """
        pass

    @abstractmethod
    def score_response(self, sample: Dict, response: str) -> float:
        """
        Score response quality.
        评分响应质量。

        Args / 参数:
            sample: Test sample with ground truth / 带真实答案的测试样本
            response: Model response / 模型响应

        Returns / 返回:
            Quality score in [0, 1] / 质量分数在[0, 1]
        """
        pass


class SummarizationTask(GenerationTask):
    """
    Text summarization task.
    文本摘要任务。

    Tests ability to condense information spread across multiple turns.
    测试压缩分布在多个轮次中信息的能力。
    """

    def __init__(self):
        super().__init__("summarization", "Text summarization / 文本摘要")

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate summarization samples. 生成摘要样本。"""
        samples = []
        topics = [
            "artificial intelligence", "climate change", "space exploration",
            "renewable energy", "quantum computing", "biotechnology",
        ]

        for i in range(n):
            topic = topics[i % len(topics)]
            # Generate structured content / 生成结构化内容
            paragraphs = [
                f"{topic} is a rapidly evolving field.",
                f"Recent advances in {topic} have shown promising results.",
                f"Researchers are exploring new applications of {topic}.",
                f"The impact of {topic} on society is significant.",
                f"Future developments in {topic} are expected to be transformative.",
            ]

            samples.append({
                'id': i,
                'topic': topic,
                'paragraphs': paragraphs,
                'full_text': ' '.join(paragraphs),
                'key_points': [topic, "advances", "applications", "impact", "future"],
            })

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn summarization prompt. 构建单轮摘要提示。"""
        return (
            f"Please summarize the following text in 2-3 sentences:\n\n"
            f"{sample['full_text']}\n\n"
            f"Summary:"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose into multi-turn prompts. 分解为多轮提示。"""
        paragraphs = sample['paragraphs']
        prompts = []

        # Distribute paragraphs across turns / 将段落分配到各轮
        paras_per_turn = max(1, len(paragraphs) // n_turns)

        for i in range(n_turns):
            start = i * paras_per_turn
            end = start + paras_per_turn if i < n_turns - 1 else len(paragraphs)
            turn_paras = paragraphs[start:end]

            if i == 0:
                prompts.append(
                    f"I'll share some text with you over multiple messages. "
                    f"Here's the first part:\n\n{' '.join(turn_paras)}"
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"Here's the final part:\n\n{' '.join(turn_paras)}\n\n"
                    f"Now please summarize everything I've shared in 2-3 sentences."
                )
            else:
                prompts.append(f"Here's more:\n\n{' '.join(turn_paras)}")

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score summarization quality. 评分摘要质量。"""
        response_lower = response.lower()
        # Check if key points are mentioned / 检查是否提到关键点
        key_points = sample['key_points']
        mentioned = sum(1 for kp in key_points if kp.lower() in response_lower)
        coverage = mentioned / len(key_points) if key_points else 0

        # Length check (should be 2-3 sentences) / 长度检查（应为2-3句）
        sentences = response.count('.') + response.count('!') + response.count('?')
        length_score = 1.0 if 2 <= sentences <= 4 else 0.5

        return 0.7 * coverage + 0.3 * length_score


class TranslationTask(GenerationTask):
    """
    Machine translation task.
    机器翻译任务。

    Tests ability to maintain translation quality when source text
    is provided incrementally.
    测试当源文本增量提供时保持翻译质量的能力。
    """

    def __init__(self):
        super().__init__("translation", "Machine translation / 机器翻译")
        # Simple word mappings for mock translation / 模拟翻译的简单词映射
        self.word_map = {
            "hello": "hola", "world": "mundo", "good": "bueno",
            "morning": "mañana", "the": "el", "cat": "gato",
            "dog": "perro", "house": "casa", "book": "libro",
            "water": "agua", "food": "comida", "friend": "amigo",
        }

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate translation samples. 生成翻译样本。"""
        sentences = [
            ["hello", "world"],
            ["the", "cat", "is", "good"],
            ["good", "morning", "friend"],
            ["the", "dog", "is", "in", "the", "house"],
            ["water", "and", "food", "are", "good"],
        ]

        samples = []
        for i in range(n):
            source = sentences[i % len(sentences)]
            target = [self.word_map.get(w, w) for w in source]

            samples.append({
                'id': i,
                'source': source,
                'target': target,
                'source_text': ' '.join(source),
                'target_text': ' '.join(target),
            })

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn translation prompt. 构建单轮翻译提示。"""
        return (
            f"Translate the following English text to Spanish:\n\n"
            f"{sample['source_text']}\n\n"
            f"Translation:"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose translation into multi-turn. 将翻译分解为多轮。"""
        words = sample['source']
        prompts = []
        words_per_turn = max(1, len(words) // n_turns)

        for i in range(n_turns):
            start = i * words_per_turn
            end = start + words_per_turn if i < n_turns - 1 else len(words)
            turn_words = words[start:end]

            if i == 0:
                prompts.append(
                    f"Translate to Spanish. I'll give you the text in parts.\n"
                    f"Part 1: {' '.join(turn_words)}"
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"Final part: {' '.join(turn_words)}\n"
                    f"Please provide the complete translation."
                )
            else:
                prompts.append(f"Part {i+1}: {' '.join(turn_words)}")

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score translation quality. 评分翻译质量。"""
        response_lower = response.lower()
        target_words = sample['target']
        matched = sum(1 for w in target_words if w in response_lower)
        return matched / len(target_words) if target_words else 0


class CodeGenerationTask(GenerationTask):
    """
    Code generation task.
    代码生成任务。

    Tests ability to generate correct code when requirements
    are provided incrementally.
    测试当需求增量提供时生成正确代码的能力。
    """

    def __init__(self):
        super().__init__("code_generation", "Code generation / 代码生成")

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate code generation samples. 生成代码生成样本。"""
        problems = [
            {
                'description': "Write a function to check if a number is even",
                'requirements': [
                    "Function name: is_even",
                    "Input: integer n",
                    "Output: boolean",
                    "Return True if n is even, False otherwise",
                ],
                'expected_elements': ["def is_even", "return", "% 2", "== 0"],
            },
            {
                'description': "Write a function to find the maximum in a list",
                'requirements': [
                    "Function name: find_max",
                    "Input: list of numbers",
                    "Output: the maximum number",
                    "Handle empty list by returning None",
                ],
                'expected_elements': ["def find_max", "return", "max", "None"],
            },
            {
                'description': "Write a function to reverse a string",
                'requirements': [
                    "Function name: reverse_string",
                    "Input: string s",
                    "Output: reversed string",
                    "Use Python string slicing",
                ],
                'expected_elements': ["def reverse_string", "return", "[::-1]"],
            },
        ]

        samples = []
        for i in range(n):
            problem = problems[i % len(problems)]
            samples.append({'id': i, **problem})

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn code generation prompt. 构建单轮代码生成提示。"""
        reqs = '\n'.join(f"- {r}" for r in sample['requirements'])
        return (
            f"{sample['description']}\n\n"
            f"Requirements:\n{reqs}\n\n"
            f"Code:"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose code generation into multi-turn. 将代码生成分解为多轮。"""
        reqs = sample['requirements']
        prompts = []
        reqs_per_turn = max(1, len(reqs) // n_turns)

        for i in range(n_turns):
            start = i * reqs_per_turn
            end = start + reqs_per_turn if i < n_turns - 1 else len(reqs)
            turn_reqs = reqs[start:end]

            if i == 0:
                prompts.append(
                    f"I need you to write some code. Here's what I need:\n"
                    f"{sample['description']}\n\n"
                    f"First requirements:\n" +
                    '\n'.join(f"- {r}" for r in turn_reqs)
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"Final requirements:\n" +
                    '\n'.join(f"- {r}" for r in turn_reqs) +
                    "\n\nPlease write the complete code."
                )
            else:
                prompts.append(
                    f"Additional requirements:\n" +
                    '\n'.join(f"- {r}" for r in turn_reqs)
                )

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score code generation quality. 评分代码生成质量。"""
        elements = sample['expected_elements']
        found = sum(1 for e in elements if e in response)
        return found / len(elements) if elements else 0


class QuestionAnsweringTask(GenerationTask):
    """
    Question answering task.
    问答任务。

    Tests ability to answer questions when context is provided
    incrementally across turns.
    测试当上下文跨轮次增量提供时回答问题的能力。
    """

    def __init__(self):
        super().__init__("question_answering", "Question answering / 问答")

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate QA samples. 生成问答样本。"""
        samples = []
        contexts = [
            {
                'context_parts': [
                    "The Eiffel Tower is located in Paris, France.",
                    "It was built in 1889 for the World's Fair.",
                    "The tower is 330 meters tall.",
                    "It was designed by Gustave Eiffel.",
                ],
                'question': "How tall is the Eiffel Tower?",
                'answer': "330 meters",
            },
            {
                'context_parts': [
                    "Python was created by Guido van Rossum.",
                    "It was first released in 1991.",
                    "Python emphasizes code readability.",
                    "It supports multiple programming paradigms.",
                ],
                'question': "Who created Python?",
                'answer': "Guido van Rossum",
            },
        ]

        for i in range(n):
            ctx = contexts[i % len(contexts)]
            samples.append({
                'id': i,
                'context': ' '.join(ctx['context_parts']),
                'context_parts': ctx['context_parts'],
                'question': ctx['question'],
                'answer': ctx['answer'],
            })

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn QA prompt. 构建单轮问答提示。"""
        return (
            f"Context: {sample['context']}\n\n"
            f"Question: {sample['question']}\n\n"
            f"Answer:"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose QA into multi-turn. 将问答分解为多轮。"""
        parts = sample['context_parts']
        prompts = []
        parts_per_turn = max(1, len(parts) // n_turns)

        for i in range(n_turns):
            start = i * parts_per_turn
            end = start + parts_per_turn if i < n_turns - 1 else len(parts)
            turn_parts = parts[start:end]

            if i == 0:
                prompts.append(
                    f"I'll give you some information, then ask a question.\n"
                    f"Information: {' '.join(turn_parts)}"
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"More information: {' '.join(turn_parts)}\n\n"
                    f"Now, {sample['question']}"
                )
            else:
                prompts.append(f"More information: {' '.join(turn_parts)}")

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score QA quality. 评分问答质量。"""
        answer = sample['answer'].lower()
        response_lower = response.lower()

        # Check if answer is contained in response / 检查答案是否包含在响应中
        if answer in response_lower:
            return 1.0

        # Partial match: check key words / 部分匹配：检查关键词
        answer_words = answer.split()
        matched = sum(1 for w in answer_words if w in response_lower)
        return matched / len(answer_words) if answer_words else 0


class CreativeWritingTask(GenerationTask):
    """
    Creative writing task.
    创意写作任务。

    Tests ability to maintain coherence when story elements
    are provided incrementally.
    测试当故事元素增量提供时保持连贯性的能力。
    """

    def __init__(self):
        super().__init__("creative_writing", "Creative writing / 创意写作")

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate creative writing samples. 生成创意写作样本。"""
        prompts = [
            {
                'elements': [
                    "A mysterious stranger arrives in town",
                    "The stranger carries an ancient map",
                    "The map leads to a hidden cave",
                    "Inside the cave is a treasure chest",
                ],
                'expected_elements': ["stranger", "map", "cave", "treasure"],
            },
            {
                'elements': [
                    "A young scientist discovers a new element",
                    "The element has unusual properties",
                    "Government agents want to control it",
                    "The scientist must decide what to do",
                ],
                'expected_elements': ["scientist", "element", "agents", "decide"],
            },
        ]

        samples = []
        for i in range(n):
            prompt = prompts[i % len(prompts)]
            samples.append({
                'id': i,
                'elements': prompt['elements'],
                'full_prompt': ' '.join(prompt['elements']),
                'expected_elements': prompt['expected_elements'],
            })

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn creative writing prompt. 构建单轮创意写作提示。"""
        return (
            f"Write a short story (3-4 sentences) incorporating these elements:\n"
            f"{sample['full_prompt']}"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose creative writing into multi-turn. 将创意写作分解为多轮。"""
        elements = sample['elements']
        prompts = []
        elems_per_turn = max(1, len(elements) // n_turns)

        for i in range(n_turns):
            start = i * elems_per_turn
            end = start + elems_per_turn if i < n_turns - 1 else len(elements)
            turn_elems = elements[start:end]

            if i == 0:
                prompts.append(
                    f"I want you to write a story. I'll give you elements to include.\n"
                    f"First: {'; '.join(turn_elems)}"
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"Final elements: {'; '.join(turn_elems)}\n"
                    f"Now write the complete story incorporating all elements."
                )
            else:
                prompts.append(f"Also include: {'; '.join(turn_elems)}")

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score creative writing quality. 评分创意写作质量。"""
        response_lower = response.lower()
        elements = sample['expected_elements']
        found = sum(1 for e in elements if e in response_lower)
        return found / len(elements) if elements else 0


class DataExtractionTask(GenerationTask):
    """
    Structured data extraction task.
    结构化数据提取任务。

    Tests ability to extract structured information when data
    is provided incrementally.
    测试当数据增量提供时提取结构化信息的能力。
    """

    def __init__(self):
        super().__init__("data_extraction", "Data extraction / 数据提取")

    def generate_samples(self, n: int) -> List[Dict]:
        """Generate data extraction samples. 生成数据提取样本。"""
        records = [
            {
                'text_parts': [
                    "Employee: John Smith, Department: Engineering",
                    "Start Date: January 15, 2020",
                    "Position: Senior Developer, Salary: $95,000",
                    "Manager: Sarah Johnson, Location: San Francisco",
                ],
                'expected_fields': {
                    'name': 'John Smith',
                    'department': 'Engineering',
                    'position': 'Senior Developer',
                    'salary': '$95,000',
                },
            },
            {
                'text_parts': [
                    "Product: Wireless Headphones, Brand: AudioTech",
                    "Price: $79.99, Color: Black",
                    "Battery Life: 30 hours, Weight: 250g",
                    "Features: Noise cancellation, Bluetooth 5.0",
                ],
                'expected_fields': {
                    'product': 'Wireless Headphones',
                    'brand': 'AudioTech',
                    'price': '$79.99',
                    'battery': '30 hours',
                },
            },
        ]

        samples = []
        for i in range(n):
            record = records[i % len(records)]
            samples.append({
                'id': i,
                'text': ' '.join(record['text_parts']),
                'text_parts': record['text_parts'],
                'expected_fields': record['expected_fields'],
            })

        return samples

    def build_single_turn_prompt(self, sample: Dict) -> str:
        """Build single-turn extraction prompt. 构建单轮提取提示。"""
        return (
            f"Extract structured data from the following text:\n\n"
            f"{sample['text']}\n\n"
            f"Output as key-value pairs:"
        )

    def decompose_to_multi_turn(self, sample: Dict, n_turns: int) -> List[str]:
        """Decompose extraction into multi-turn. 将提取分解为多轮。"""
        parts = sample['text_parts']
        prompts = []
        parts_per_turn = max(1, len(parts) // n_turns)

        for i in range(n_turns):
            start = i * parts_per_turn
            end = start + parts_per_turn if i < n_turns - 1 else len(parts)
            turn_parts = parts[start:end]

            if i == 0:
                prompts.append(
                    f"I'll give you data to extract. Here's the first part:\n"
                    + '\n'.join(turn_parts)
                )
            elif i == n_turns - 1:
                prompts.append(
                    f"Final data:\n" + '\n'.join(turn_parts) +
                    "\n\nExtract all fields as key-value pairs."
                )
            else:
                prompts.append(f"More data:\n" + '\n'.join(turn_parts))

        return prompts

    def score_response(self, sample: Dict, response: str) -> float:
        """Score data extraction quality. 评分数据提取质量。"""
        response_lower = response.lower()
        fields = sample['expected_fields']
        found = sum(1 for v in fields.values() if v.lower() in response_lower)
        return found / len(fields) if fields else 0


def get_all_tasks() -> Dict[str, GenerationTask]:
    """
    Get all available tasks.
    获取所有可用任务。

    Returns / 返回:
        Dictionary of task name to task instance / 任务名称到任务实例的字典
    """
    return {
        'summarization': SummarizationTask(),
        'translation': TranslationTask(),
        'code_generation': CodeGenerationTask(),
        'question_answering': QuestionAnsweringTask(),
        'creative_writing': CreativeWritingTask(),
        'data_extraction': DataExtractionTask(),
    }


# Test the tasks / 测试任务
if __name__ == "__main__":
    print("Testing Generation Tasks / 测试生成任务")
    print("=" * 70)

    tasks = get_all_tasks()

    for name, task in tasks.items():
        print(f"\n--- {name} ---")
        samples = task.generate_samples(2)
        sample = samples[0]

        print(f"Single-turn prompt:")
        print(task.build_single_turn_prompt(sample)[:100] + "...")

        multi_turn = task.decompose_to_multi_turn(sample, n_turns=3)
        print(f"\nMulti-turn ({len(multi_turn)} turns):")
        for i, prompt in enumerate(multi_turn):
            print(f"  Turn {i+1}: {prompt[:80]}...")

        # Test scoring / 测试评分
        dummy_response = "This is a test response."
        score = task.score_response(sample, dummy_response)
        print(f"Dummy score: {score:.2f}")

    print("\nAll tasks tested! / 所有任务已测试！")
