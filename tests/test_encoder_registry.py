"""Tests for encoder-name registry scaffolding."""

from __future__ import annotations

from src.config import DEFAULT_ENCODER_NAME
from src.tokenizer.encoders import get_default_encoder_name, list_available_encoder_names


def test_list_available_encoder_names_returns_placeholder_names() -> None:
    """The encoder registry returns a non-empty list of names."""
    encoder_names = list_available_encoder_names()

    assert isinstance(encoder_names, list)
    assert DEFAULT_ENCODER_NAME in encoder_names


def test_get_default_encoder_name_prefers_configured_default() -> None:
    """The configured default is preferred when it is present."""
    assert get_default_encoder_name(["custom", DEFAULT_ENCODER_NAME]) == DEFAULT_ENCODER_NAME


def test_get_default_encoder_name_falls_back_to_first_name() -> None:
    """The first available encoder is used if the configured default is absent."""
    assert get_default_encoder_name(["custom"]) == "custom"
