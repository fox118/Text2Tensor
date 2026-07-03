"""Intentionally simple tokenizer used only to keep the scaffold runnable."""

from __future__ import annotations

import tiktoken

from src.config import DEFAULT_ENCODER_NAME
from src.tokenizer.base import BaseTokenizer


class SimpleTokenizer(BaseTokenizer):
    """Whitespace-only placeholder tokenizer.

    This class is deliberately small. It is useful for the app scaffold, but it
    does not model the real tokenization behavior from modern LLM tokenizers.
    """
    def __init__(self, encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
        """Initialize the tokenizer with a tiktoken encoding name."""
        self.encoder_name = encoder_name
        self.tokenizer = tiktoken.get_encoding(encoder_name)

    def tokenize(self, text: str) -> list[str]:
        """Split text on whitespace only."""

        tids = self.tokenizer.encode(text)
        individual_tokens = [
            self.tokenizer.decode_single_token_bytes(token).decode(
                "utf-8",
                errors="replace",
            )
            for token in tids
        ]

        return individual_tokens

    def encode(self, text: str) -> list[int]:
        """Return stable placeholder IDs based on token positions."""

        tids = self.tokenizer.encode(text)

        return tids

    def decode(self, token_ids: list[int]) -> str:
        """Return placeholder text for token IDs."""
        return self.tokenizer.decode(token_ids)

    def get_vocab_size(self) -> int:
        """Return a placeholder vocabulary size."""
        return self.tokenizer.n_vocab
