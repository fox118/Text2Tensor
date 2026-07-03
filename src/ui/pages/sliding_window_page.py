"""Sliding-window concept page."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_CONTEXT_LENGTH, DEFAULT_ENCODER_NAME, DEFAULT_STRIDE
from src.pipeline.sliding_window import create_input_target_pairs
from src.sample_texts import SAMPLE_TEXTS
from src.tokenizer.simple_tokenizer import SimpleTokenizer
from src.ui.components.token_display import render_token_display


def render_sliding_window_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the sliding-window placeholder page."""
    st.header("Sliding Window")
    st.write("Create input and target chunks from a sequence of token IDs.")
    st.caption(f"Selected encoder: {encoder_name}")

    sample_name = st.selectbox("Sample text", list(SAMPLE_TEXTS))
    text = st.text_area("Raw text", SAMPLE_TEXTS[sample_name], height=140)

    context_length = st.number_input(
        "Context length",
        min_value=1,
        value=DEFAULT_CONTEXT_LENGTH,
        step=1,
    )
    stride = st.number_input("Stride", min_value=1, value=DEFAULT_STRIDE, step=1)

    tokenizer = SimpleTokenizer(encoder_name=encoder_name)
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)
    pairs = create_input_target_pairs(token_ids, int(context_length), int(stride))

    render_token_display(tokens)
    st.caption(f"Token IDs used for sliding windows: {token_ids}")

    # TODO: Render side-by-side input/target windows after implementing logic.
    st.write("Placeholder pairs:", pairs)
