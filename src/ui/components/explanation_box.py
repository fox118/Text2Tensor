"""Explanation box component."""

from __future__ import annotations

import streamlit as st


def render_explanation_box(message: str) -> None:
    """Render an educational explanation block."""
    # TODO: Add examples, references, and links to relevant chapter sections.
    st.info(message)
