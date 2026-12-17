from abc import ABC, abstractmethod
from typing import ClassVar

from langchain_core.callbacks import UsageMetadataCallbackHandler
import tiktoken


class Pipeline(ABC):
    label: ClassVar[str]

    def __init_subclass__(cls):
        if not getattr(cls, "label", None):
            raise TypeError("class-level label is required")

    @staticmethod
    def usage_totals(callback: UsageMetadataCallbackHandler) -> tuple[int, int]:
        usage = callback.usage_metadata.values()
        return sum(u.get("input_tokens", 0) for u in usage), sum(u.get("output_tokens", 0) for u in usage)

    @abstractmethod
    def run(self, hadm_id: int) -> dict:
        pass

    @staticmethod
    def estimate_tokens(text: str) -> int:
        encoded = tiktoken.get_encoding("cl100k_base")
        return len(encoded.encode(text))
