"""Formatting helpers for placeholder displays."""

from __future__ import annotations


def format_token_id_list(token_ids: list[int]) -> str:
    """Format token IDs for display."""
    # TODO: Add compact formatting for long token ID sequences.
    return ", ".join(str(token_id) for token_id in token_ids)
