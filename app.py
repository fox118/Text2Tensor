"""Streamlit entry point for Text2Tensor Lab."""

from __future__ import annotations

import streamlit as st

from src.config import APP_NAME
from src.ui.layout import render_app_header
from src.ui.sidebar import PageName, render_sidebar
from src.ui.pages.embeddings_page import render_embeddings_page
from src.ui.pages.full_pipeline_page import render_full_pipeline_page
from src.ui.pages.positional_embeddings_page import render_positional_embeddings_page
from src.ui.pages.sliding_window_page import render_sliding_window_page
from src.ui.pages.tokenization_page import render_tokenization_page
from src.ui.pages.vocabulary_page import render_vocabulary_page


def main() -> None:
    """Render the Text2Tensor Lab application shell."""
    st.set_page_config(page_title=APP_NAME, page_icon="T2T", layout="wide")
    render_app_header()

    sidebar_state = render_sidebar()
    selected_page = (
        sidebar_state.page if hasattr(sidebar_state, "page") else sidebar_state
    )
    encoder_name = getattr(sidebar_state, "encoder_name", "gpt2")

    if selected_page == PageName.TOKENIZATION:
        render_tokenization_page(encoder_name=encoder_name)
    elif selected_page == PageName.VOCABULARY:
        render_vocabulary_page(encoder_name=encoder_name)
    elif selected_page == PageName.SLIDING_WINDOW:
        render_sliding_window_page(encoder_name=encoder_name)
    elif selected_page == PageName.EMBEDDINGS:
        render_embeddings_page(encoder_name=encoder_name)
    elif selected_page == PageName.POSITIONAL_EMBEDDINGS:
        render_positional_embeddings_page(encoder_name=encoder_name)
    elif selected_page == PageName.FULL_PIPELINE:
        render_full_pipeline_page(encoder_name=encoder_name)
    else:
        st.error("Unknown page selected.")


if __name__ == "__main__":
    main()
