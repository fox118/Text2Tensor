"""Vocabulary inspection helpers for tokenizer encodings."""

from __future__ import annotations

from dataclasses import dataclass

import tiktoken


@dataclass(frozen=True)
class VocabularyEntry:
    """Decoded display information for one vocabulary token ID."""

    token_id: int
    decoded_token: str


def get_encoding_vocab_size(encoder_name: str) -> int:
    """Return the vocabulary size for a tiktoken encoder."""
    return tiktoken.get_encoding(encoder_name).n_vocab


def decode_token_for_display(encoder_name: str, token_id: int) -> str:
    """Decode a token ID into a readable display string."""
    encoding = tiktoken.get_encoding(encoder_name)
    try:
        token_bytes = encoding.decode_single_token_bytes(token_id)
    except KeyError:
        return "<reserved>"

    decoded = token_bytes.decode("utf-8", errors="replace")
    if decoded == "":
        return "<empty>"
    return repr(decoded)


def get_vocabulary_page_entries(
    encoder_name: str,
    start_token_id: int,
    page_size: int,
) -> list[VocabularyEntry]:
    """Return decoded vocabulary entries for the requested token ID range."""
    vocab_size = get_encoding_vocab_size(encoder_name)
    safe_start = max(0, min(start_token_id, max(vocab_size - 1, 0)))
    safe_end = min(safe_start + page_size, vocab_size)

    return [
        VocabularyEntry(
            token_id=token_id,
            decoded_token=decode_token_for_display(encoder_name, token_id),
        )
        for token_id in range(safe_start, safe_end)
    ]


def render_ascii_vocabulary_table(
    entries: list[VocabularyEntry],
    pair_columns: int,
) -> str:
    """Format vocabulary entries as a multi-column ASCII-style table."""
    safe_pair_columns = max(1, pair_columns)
    id_width = max(
        len("token_id"),
        *(len(str(entry.token_id)) for entry in entries),
    )
    token_width = max(
        len("decoded token"),
        *(len(entry.decoded_token) for entry in entries),
    )
    token_width = min(max(token_width, 14), 28)

    header_pair = f"{'token_id':>{id_width}} | {'decoded token':<{token_width}}"
    divider_pair = f"{'-' * id_width}-+-{'-' * token_width}"
    header = " || ".join(header_pair for _ in range(safe_pair_columns))
    divider = " || ".join(divider_pair for _ in range(safe_pair_columns))

    rows = [header, divider]
    for row_start in range(0, len(entries), safe_pair_columns):
        row_entries = entries[row_start : row_start + safe_pair_columns]
        cells = []
        for entry in row_entries:
            decoded = _truncate(entry.decoded_token, token_width)
            cells.append(f"{entry.token_id:>{id_width}} | {decoded:<{token_width}}")

        while len(cells) < safe_pair_columns:
            cells.append(f"{'':>{id_width}} | {'':<{token_width}}")

        rows.append(" || ".join(cells))

    return "\n".join(rows)


def _truncate(value: str, width: int) -> str:
    """Truncate text to fit a fixed-width table cell."""
    if len(value) <= width:
        return value
    if width <= 3:
        return value[:width]
    return f"{value[: width - 3]}..."
