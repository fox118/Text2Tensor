"""Tests for sliding-window placeholders."""

from __future__ import annotations

from src.pipeline.sliding_window import create_input_target_pairs


def test_create_input_target_pairs_returns_list() -> None:
    """The placeholder sliding-window function returns a list."""
    result = create_input_target_pairs([0, 1, 2, 3], context_length=2, stride=1)

    assert isinstance(result, list)


def test_create_input_target_pairs_handles_invalid_values() -> None:
    """Invalid placeholder inputs return an empty list."""
    assert create_input_target_pairs([], context_length=2, stride=1) == []
    assert create_input_target_pairs([1, 2], context_length=0, stride=1) == []
    assert create_input_target_pairs([1, 2], context_length=2, stride=0) == []
