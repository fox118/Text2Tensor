"""Sliding-window input/target pair placeholders."""

from __future__ import annotations


def create_input_target_pairs(
    token_ids: list[int],
    context_length: int,
    stride: int,
) -> list[tuple[list[int], list[int]]]:
    """Create input and target pairs from token IDs.
    """

    if not token_ids or context_length <= 0 or stride <= 0:
        return []

    output = []
    for i in range(0, len(token_ids) - context_length, stride):
        input_chunk = token_ids[i:i + context_length]
        target_chunk = token_ids[i + 1: i + context_length + 1]
        output.append((input_chunk, target_chunk))

    # Placeholder only: return an empty list so the app clearly shows that this
    # learning step still needs to be implemented.
    return output
