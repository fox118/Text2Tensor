"""Validation helpers for user-entered placeholder values."""

from __future__ import annotations


def parse_int_list(raw_value: str) -> list[int]:
    """Parse a comma-separated list of integers.

    Invalid pieces are ignored to keep the scaffold forgiving while learning.
    """
    values: list[int] = []
    for piece in raw_value.split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            values.append(int(piece))
        except ValueError:
            # TODO: Surface validation messages in the UI once interactions are richer.
            continue
    return values
