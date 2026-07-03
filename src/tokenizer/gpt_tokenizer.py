"""Future GPT-style tokenizer implementation."""

from __future__ import annotations

from src.tokenizer.base import BaseTokenizer


class GPTTokenizer(BaseTokenizer):
    """Stub for a future GPT-style tokenizer.

    TODO: Use `tiktoken` here later to explore byte pair encoding and GPT token
    IDs. For now, methods return safe placeholder values.
    """

    def tokenize(self, text: str) -> list[str]:
        """Return a placeholder token list."""
        # TODO: Convert text to GPT-style token strings with tiktoken.
        return text.split()

    def encode(self, text: str) -> list[int]:
        """Return placeholder GPT token IDs."""
        # TODO: Replace with tiktoken encoding.
        return list(range(len(self.tokenize(text))))

    def decode(self, token_ids: list[int]) -> str:
        """Return placeholder decoded text."""
        # TODO: Replace with tiktoken decoding.
        return " ".join(f"<gpt_token_{token_id}>" for token_id in token_ids)

    def get_vocab_size(self) -> int:
        """Return a placeholder GPT vocabulary size."""
        # TODO: Return the real vocabulary size from the tokenizer backend.
        return 0
