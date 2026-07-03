"""Encoder-name registry scaffold.

This module is the future home for discovering available tokenizer encoders.
It intentionally avoids importing `tiktoken` for now so the scaffold stays
lightweight and beginner-friendly.
"""

from __future__ import annotations

from src.config import DEFAULT_ENCODER_NAME

import tiktoken


def list_available_encoder_names() -> list[str]:
    """Return encoder names for the sidebar dropdown.

    TODO: Replace this placeholder list with `tiktoken.list_encoding_names()`
    after adding `tiktoken` to the project dependencies.
    """
    return tiktoken.list_encoding_names()


def get_default_encoder_name(encoder_names: list[str] | None = None) -> str:
    """Return the default encoder name if available, otherwise the first option."""
    names = encoder_names or list_available_encoder_names()
    if DEFAULT_ENCODER_NAME in names:
        return DEFAULT_ENCODER_NAME
    return names[0] if names else DEFAULT_ENCODER_NAME
