"""Shared Streamlit layout helpers."""

from __future__ import annotations

import streamlit as st

from src.config import APP_NAME


def render_app_header() -> None:
    """Render the application title and description."""
    st.title(APP_NAME)
    st.write(
        "A hands-on scaffold for exploring how raw text becomes the tensors used "
        "as language model input."
    )
