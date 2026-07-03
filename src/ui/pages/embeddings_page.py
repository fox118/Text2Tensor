"""Token embeddings placeholder page."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_EMBEDDING_DIM, DEFAULT_ENCODER_NAME
from src.pipeline.embeddings import EmbeddingWorkbench
from src.sample_texts import SAMPLE_TEXTS
from src.tokenizer.simple_tokenizer import SimpleTokenizer
from src.ui.components.token_display import render_token_display
from src.ui.components.tensor_shape_card import render_tensor_shape_card


def render_embeddings_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the embeddings placeholder page."""
    st.header("Embeddings")
    st.write("Represent token IDs as vectors.")
    st.caption(f"Selected encoder: {encoder_name}")

    sample_name = st.selectbox("Sample text", list(SAMPLE_TEXTS))
    text = st.text_area("Raw text", SAMPLE_TEXTS[sample_name], height=140)

    embedding_dim = st.number_input(
        "Embedding dimension",
        min_value=1,
        value=DEFAULT_EMBEDDING_DIM,
        step=1,
    )

    tokenizer = SimpleTokenizer(encoder_name=encoder_name)
    tokens = tokenizer.tokenize(text)
    token_ids = tokenizer.encode(text)
    embedding_workbench = EmbeddingWorkbench(
        vocab_size=tokenizer.get_vocab_size(),
        embedding_dim=int(embedding_dim),
        context_length=max(len(token_ids), 1),
    )
    embeddings = embedding_workbench.lookup_token_embeddings(token_ids)

    render_token_display(tokens)
    st.caption(f"Token IDs used for embeddings: {token_ids}")

    # TODO: Add controls for inspecting the shared embedding layer weights.
    render_tensor_shape_card("Token embedding shape", len(embeddings), int(embedding_dim))
    st.write("Token embeddings:", embeddings)
