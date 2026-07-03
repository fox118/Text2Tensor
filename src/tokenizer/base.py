"""Base tokenizer contract used by the app."""

from __future__ import annotations

from abc import ABC, abstractmethod


class BaseTokenizer(ABC):
    """Abstract interface for future tokenizer implementations."""

    @abstractmethod
    def tokenize(self, text: str) -> list[str]:
        """Split text into token strings."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Convert text into token IDs."""

    @abstractmethod
    def decode(self, token_ids: list[int]) -> str:
        """Convert token IDs back into text."""

    @abstractmethod
    def get_vocab_size(self) -> int:
        """Return the tokenizer vocabulary size."""
