"""Metric card component."""

from __future__ import annotations

import streamlit as st


def render_metrics_card(label: str, value: str) -> None:
    """Render a simple metric."""
    # TODO: Replace with richer cards if metrics become more visual.
    st.metric(label=label, value=value)
