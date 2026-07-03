"""Vocabulary explorer placeholder page."""

from __future__ import annotations

import math

import streamlit as st

from src.config import DEFAULT_ENCODER_NAME
from src.tokenizer.vocabulary import (
    get_encoding_vocab_size,
    get_vocabulary_page_entries,
    render_ascii_vocabulary_table,
)
from src.ui.components.metrics_card import render_metrics_card


def render_vocabulary_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the vocabulary explorer placeholder page."""
    st.header("Vocabulary Explorer")
    st.write("Inspect token IDs and decoded tokens for the selected encoder.")

    vocab_size = get_encoding_vocab_size(encoder_name)
    render_metrics_card("Vocabulary size", str(vocab_size))
    st.caption(f"Selected encoder: {encoder_name}")

    controls = st.columns(3)
    with controls[0]:
        pair_columns = st.number_input(
            "Column pairs",
            min_value=1,
            max_value=4,
            value=3,
            step=1,
        )
    with controls[1]:
        rows_per_page = st.number_input(
            "Rows per page",
            min_value=5,
            max_value=50,
            value=20,
            step=5,
        )

    page_size = int(pair_columns) * int(rows_per_page)
    total_pages = max(1, math.ceil(vocab_size / page_size))

    with controls[2]:
        page_number = st.number_input(
            "Page",
            min_value=1,
            max_value=total_pages,
            value=1,
            step=1,
        )

    start_token_id = (int(page_number) - 1) * page_size
    entries = get_vocabulary_page_entries(
        encoder_name=encoder_name,
        start_token_id=start_token_id,
        page_size=page_size,
    )
    end_token_id = entries[-1].token_id if entries else start_token_id

    st.caption(
        f"Showing token IDs {start_token_id} through {end_token_id} "
        f"of {vocab_size - 1}."
    )
    st.code(
        render_ascii_vocabulary_table(entries, int(pair_columns)),
        language="text",
    )

    # TODO: Add search by token text, filter special/reserved IDs, and link rows
    # to examples where each token appears in input text.
