"""Tensor shape display component."""

from __future__ import annotations

import streamlit as st


def render_tensor_shape_card(label: str, rows: int, columns: int) -> None:
    """Render a tensor shape placeholder."""
    # TODO: Add tensor diagrams and dimensional annotations.
    st.metric(label=label, value=f"({rows}, {columns})")
