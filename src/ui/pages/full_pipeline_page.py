"""Full pipeline placeholder page."""

from __future__ import annotations

import streamlit as st

from src.config import DEFAULT_ENCODER_NAME
from src.pipeline.text_pipeline import TextPipeline
from src.ui.components.metrics_card import render_metrics_card
from src.ui.components.pipeline_diagram import render_pipeline_diagram
from src.ui.components.tensor_shape_card import render_tensor_shape_card


FULL_PIPELINE_EXAMPLES = {
    "Simple example": "This is an example.",
    "Tiny phrase": "Tokenize this text.",
    "Short question": "How tokens work?",
}


def render_full_pipeline_page(encoder_name: str = DEFAULT_ENCODER_NAME) -> None:
    """Render the full pipeline placeholder page."""
    st.header("Full Pipeline")
    st.write("Trace the future end-to-end path from raw text to LLM input tensors.")
    st.caption(f"Selected encoder: {encoder_name}")

    sample_name = st.selectbox("Sample text", list(FULL_PIPELINE_EXAMPLES))
    text = st.text_area("Raw text", FULL_PIPELINE_EXAMPLES[sample_name], height=100)

    pipeline = TextPipeline(encoder_name=encoder_name)
    result = pipeline.run(text)

    render_pipeline_diagram(
        raw_text=result.raw_text,
        tokens=result.tokens,
        token_ids=result.token_ids,
        token_embeddings=result.token_embeddings,
        positional_embeddings=result.positional_embeddings,
        final_input_embeddings=result.final_input_embeddings,
    )

    render_metrics_card("Token count", str(len(result.tokens)))
    render_metrics_card("Token ID count", str(len(result.token_ids)))
    render_tensor_shape_card(
        "Token embedding shape",
        len(result.token_embeddings),
        len(result.token_embeddings[0]) if result.token_embeddings else 0,
    )
    render_tensor_shape_card(
        "Positional embedding shape",
        len(result.positional_embeddings),
        len(result.positional_embeddings[0]) if result.positional_embeddings else 0,
    )
    render_tensor_shape_card(
        "Final input embedding shape",
        len(result.final_input_embeddings),
        len(result.final_input_embeddings[0]) if result.final_input_embeddings else 0,
    )
    st.write("Final input embeddings:", result.final_input_embeddings)
    st.write("Pipeline result placeholder:", result)
