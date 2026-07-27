"""Few-shot baseline with exactly 64 retrieved training examples."""

from ..llm import LLMCallable
from . import fewshot_memory


class FewShotN64(fewshot_memory.FewShotMemory):
    """Few-shot baseline using up to 64 stored examples."""

    def __init__(self, llm: LLMCallable):
        super().__init__(llm, max_examples=64)
