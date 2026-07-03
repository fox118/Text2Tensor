"""Positional embeddings placeholder page."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_CONTEXT_LENGTH, DEFAULT_EMBEDDING_DIM, DEFAULT_ENCODER_NAME
from src.pipeline.embeddings import EmbeddingWorkbench
from src.tokenizer.simple_tokenizer import SimpleTokenizer
from src.ui.components.tensor_shape_card import render_tensor_shape_card


def render_positional_embeddings_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the positional embeddings placeholder page."""
    st.header("Positional Embeddings")
    st.write("Add position information so token order can be represented.")
    st.caption(f"Selected encoder: {encoder_name}")

    context_length = st.number_input(
        "Context length",
        min_value=1,
        value=DEFAULT_CONTEXT_LENGTH,
        step=1,
    )
    embedding_dim = st.number_input(
        "Embedding dimension",
        min_value=1,
        value=DEFAULT_EMBEDDING_DIM,
        step=1,
    )

    tokenizer = SimpleTokenizer(encoder_name=encoder_name)
    embedding_workbench = EmbeddingWorkbench(
        vocab_size=tokenizer.get_vocab_size(),
        embedding_dim=int(embedding_dim),
        context_length=int(context_length),
    )
    embeddings = embedding_workbench.lookup_positional_embeddings()

    # TODO: Add controls for learned vs fixed positional embedding strategies.
    render_tensor_shape_card(
        "Positional embedding shape",
        int(context_length),
        int(embedding_dim),
    )
    st.write("Positional embeddings:", embeddings)
