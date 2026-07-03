"""Tokenization concept page."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_ENCODER_NAME
from src.sample_texts import SAMPLE_TEXTS
from src.tokenizer.simple_tokenizer import SimpleTokenizer
from src.ui.components.token_display import render_token_display


def render_tokenization_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the tokenization placeholder page."""
    st.header("Tokenization")
    st.write("Explore how raw text can be split into smaller token-like pieces.")
    st.caption(f"Selected encoder: {encoder_name}")

    sample_name = st.selectbox("Sample text", list(SAMPLE_TEXTS))
    text = st.text_area("Raw text", SAMPLE_TEXTS[sample_name], height=140)

    # TODO: Let users compare simple tokenization with GPT-style tokenization.
    tokenizer = SimpleTokenizer(encoder_name=encoder_name)
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)

    render_token_display(tokens)
    st.caption(f"Placeholder token IDs: {token_ids}")
