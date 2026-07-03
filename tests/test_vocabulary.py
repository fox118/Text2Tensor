"""Tests for vocabulary inspection helpers."""

from __future__ import annotations

from src.tokenizer.vocabulary import (
    get_encoding_vocab_size,
    get_vocabulary_page_entries,
    render_ascii_vocabulary_table,
)


def test_get_vocabulary_page_entries_returns_visible_slice() -> None:
    """Vocabulary helpers decode only the requested token ID range."""
    entries = get_vocabulary_page_entries("gpt2", start_token_id=0, page_size=5)

    assert len(entries) == 5
    assert entries[0].token_id == 0
    assert isinstance(entries[0].decoded_token, str)


def test_get_encoding_vocab_size_returns_int() -> None:
    """The encoding vocabulary size is exposed as an integer."""
    assert get_encoding_vocab_size("gpt2") > 0


def test_render_ascii_vocabulary_table_uses_multiple_pairs() -> None:
    """The ASCII table renderer supports repeated token/token columns."""
    entries = get_vocabulary_page_entries("gpt2", start_token_id=0, page_size=6)
    table = render_ascii_vocabulary_table(entries, pair_columns=3)

    assert "token_id" in table
    assert "decoded token" in table
    assert "||" in table
