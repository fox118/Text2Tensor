"""Tests for tokenizer contracts and placeholders."""

from __future__ import annotations

from src.tokenizer.base import BaseTokenizer
from src.tokenizer.gpt_tokenizer import GPTTokenizer
from src.tokenizer.simple_tokenizer import SimpleTokenizer


class FakeEncoding:
    """Small test double for a tiktoken encoding."""

    n_vocab = 10

    def encode(self, text: str) -> list[int]:
        """Return one fake token ID for the full text."""
        return [0] if text else []

    def decode(self, token_ids: list[int]) -> str:
        """Decode fake token IDs."""
        return "hello world" if token_ids else ""

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """Return bytes for one fake token."""
        return b"hello world"


def test_simple_tokenizer_implements_base_contract() -> None:
    """SimpleTokenizer should satisfy the BaseTokenizer contract."""
    tokenizer = SimpleTokenizer()

    assert isinstance(tokenizer, BaseTokenizer)
    assert isinstance(tokenizer.tokenize("hello world"), list)
    assert isinstance(tokenizer.encode("hello world"), list)
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"
    assert isinstance(tokenizer.get_vocab_size(), int)


def test_gpt_tokenizer_stub_returns_placeholder_types() -> None:
    """GPTTokenizer stub should return safe placeholder types."""
    tokenizer = GPTTokenizer()

    assert isinstance(tokenizer.tokenize("hello world"), list)
    assert isinstance(tokenizer.encode("hello world"), list)
    assert isinstance(tokenizer.decode([0]), str)
    assert isinstance(tokenizer.get_vocab_size(), int)


def test_simple_tokenizer_uses_selected_encoder_name(monkeypatch) -> None:
    """SimpleTokenizer should honor the selected encoder name."""
    selected_names = []

    def fake_get_encoding(encoder_name: str) -> FakeEncoding:
        selected_names.append(encoder_name)
        return FakeEncoding()

    monkeypatch.setattr("src.tokenizer.simple_tokenizer.tiktoken.get_encoding", fake_get_encoding)
    tokenizer = SimpleTokenizer(encoder_name="cl100k_base")

    assert tokenizer.encoder_name == "cl100k_base"
    assert selected_names == ["cl100k_base"]
    assert tokenizer.decode(tokenizer.encode("hello world")) == "hello world"
