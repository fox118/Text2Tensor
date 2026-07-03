"""Sidebar navigation for Text2Tensor Lab."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import streamlit as st

from src.config import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_STRIDE,
    DEFAULT_TOKENIZER_NAME,
)
from src.tokenizer.encoders import get_default_encoder_name, list_available_encoder_names


class PageName(StrEnum):
    """Available app pages."""

    TOKENIZATION = "Tokenization"
    VOCABULARY = "Vocabulary Explorer"
    SLIDING_WINDOW = "Sliding Window"
    EMBEDDINGS = "Embeddings"
    POSITIONAL_EMBEDDINGS = "Positional Embeddings"
    FULL_PIPELINE = "Full Pipeline"


@dataclass(frozen=True)
class SidebarState:
    """Current sidebar selections."""

    page: PageName
    encoder_name: str


def render_sidebar() -> SidebarState:
    """Render sidebar controls and return current selections."""
    st.sidebar.header("Navigation")
    selected = st.sidebar.radio("Concept", list(PageName), index=0)

    encoder_names = list_available_encoder_names()
    default_encoder = get_default_encoder_name(encoder_names)
    default_index = encoder_names.index(default_encoder) if encoder_names else 0

    st.sidebar.header("Encoder")
    encoder_name = st.sidebar.selectbox(
        "Encoding name",
        encoder_names,
        index=default_index,
        help=(
            "Placeholder list for now. Later, wire this to "
            "tiktoken.list_encoding_names()."
        ),
    )
    st.sidebar.caption(f"Selected encoder: {encoder_name}")

    st.sidebar.header("Defaults")
    st.sidebar.caption(f"Tokenizer: {DEFAULT_TOKENIZER_NAME}")
    st.sidebar.caption(f"Context length: {DEFAULT_CONTEXT_LENGTH}")
    st.sidebar.caption(f"Stride: {DEFAULT_STRIDE}")
    st.sidebar.caption(f"Embedding dim: {DEFAULT_EMBEDDING_DIM}")

    return SidebarState(page=PageName(selected), encoder_name=encoder_name)
