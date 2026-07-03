"""Visual pipeline diagram component."""

from __future__ import annotations

from html import escape

import streamlit as st


def render_pipeline_diagram(
    raw_text: str,
    tokens: list[str],
    token_ids: list[int],
    token_embeddings: list[list[float]],
    positional_embeddings: list[list[float]],
    final_input_embeddings: list[list[float]],
    max_items: int = 8,
) -> None:
    """Render a compact visual diagram of the text-to-tensor pipeline."""
    visible_tokens = tokens[:max_items]
    visible_token_ids = token_ids[:max_items]
    item_count = max(len(visible_tokens), len(visible_token_ids), 1)

    rows = [
        _render_single_input_row(raw_text, item_count),
        _render_arrow_row(item_count),
        _render_token_row(visible_tokens, item_count),
        _render_arrow_row(item_count),
        _render_id_row(visible_token_ids, item_count),
        _render_arrow_row(item_count),
        _render_vector_row(
            "Token embeddings",
            token_embeddings[:max_items],
            item_count,
        ),
        _render_plus_row(item_count),
        _render_vector_row(
            "Positional embeddings",
            positional_embeddings[:max_items],
            item_count,
        ),
        _render_arrow_row(item_count),
        _render_vector_row(
            "Input embeddings",
            final_input_embeddings[:max_items],
            item_count,
        ),
    ]

    overflow_note = ""
    if len(tokens) > max_items:
        overflow_note = (
            f'<div class="pipeline-note">Showing first {max_items} of '
            f"{len(tokens)} tokens.</div>"
        )

    st.markdown(
        f"""
        <style>
            .pipeline-frame {{
                width: 100%;
                overflow-x: auto;
                padding: 0.75rem 0 0.25rem;
            }}

            .pipeline-grid {{
                display: grid;
                grid-template-columns: 12.5rem repeat({item_count}, minmax(7.4rem, 1fr));
                gap: 0.45rem 0.8rem;
                align-items: center;
                min-width: {12.5 + item_count * 8.1}rem;
            }}

            .pipeline-label {{
                justify-self: end;
                color: #26323f;
                font-weight: 700;
                font-size: 1rem;
                white-space: nowrap;
            }}

            .pipeline-cell {{
                min-height: 2.1rem;
                display: flex;
                align-items: center;
                justify-content: center;
            }}

            .pipeline-box {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                min-width: 3.8rem;
                max-width: 8rem;
                min-height: 2rem;
                padding: 0.22rem 0.48rem;
                border: 2px solid #2d333a;
                border-radius: 0.18rem;
                background: #ffffff;
                color: #111827;
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                    "Liberation Mono", "Courier New", monospace;
                font-size: 0.94rem;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
                box-shadow: 0 1px 2px rgba(31, 41, 55, 0.08);
            }}

            .pipeline-input {{
                min-width: 11rem;
                max-width: 28rem;
                font-style: italic;
                font-size: 1rem;
            }}

            .pipeline-token {{
                font-style: italic;
            }}

            .pipeline-arrow,
            .pipeline-plus {{
                color: #111827;
                font-weight: 800;
                font-size: 1.65rem;
                line-height: 1;
            }}

            .vector-glyph {{
                display: inline-flex;
                align-items: center;
                justify-content: center;
                min-width: 6.8rem;
                max-width: 8.4rem;
                min-height: 2rem;
                padding: 0.2rem 0.38rem;
                border: 2px solid #2d333a;
                border-radius: 0.18rem;
                background: linear-gradient(180deg, #ffffff 0%, #eef4f8 100%);
                color: #111827;
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                    "Liberation Mono", "Courier New", monospace;
                font-size: 0.78rem;
                line-height: 1.1;
                white-space: nowrap;
                overflow: hidden;
                text-overflow: ellipsis;
                box-shadow: 0 1px 2px rgba(31, 41, 55, 0.08);
            }}

            .pipeline-note {{
                color: #5b6470;
                font-size: 0.85rem;
                margin-top: 0.6rem;
            }}
        </style>
        <div class="pipeline-frame">
            <div class="pipeline-grid">
                {"".join(rows)}
            </div>
            {overflow_note}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_single_input_row(raw_text: str, item_count: int) -> str:
    """Render the single raw input text box centered across token columns."""
    safe_text = escape(_shorten(raw_text.replace("\n", "\\n"), 48))
    empty_cells = "".join('<div class="pipeline-cell"></div>' for _ in range(item_count))
    center_index = max(item_count // 2, 0)
    cells = []
    for index in range(item_count):
        if index == center_index:
            cells.append(
                '<div class="pipeline-cell">'
                f'<span class="pipeline-box pipeline-input">{safe_text}</span>'
                "</div>"
            )
        else:
            cells.append('<div class="pipeline-cell"></div>')
    return f'<div class="pipeline-label">Input text:</div>{"".join(cells) or empty_cells}'


def _render_token_row(tokens: list[str], item_count: int) -> str:
    """Render token boxes."""
    cells = []
    for index in range(item_count):
        value = _format_visible_token(tokens[index]) if index < len(tokens) else ""
        cells.append(_render_box_cell(value, "pipeline-token"))
    return f'<div class="pipeline-label">Tokenized text:</div>{"".join(cells)}'


def _render_id_row(token_ids: list[int], item_count: int) -> str:
    """Render token ID boxes."""
    cells = []
    for index in range(item_count):
        value = str(token_ids[index]) if index < len(token_ids) else ""
        cells.append(_render_box_cell(value, ""))
    return f'<div class="pipeline-label">Token IDs:</div>{"".join(cells)}'


def _render_vector_row(
    label: str,
    vectors: list[list[float]],
    item_count: int,
) -> str:
    """Render compact vector previews."""
    cells = []
    for index in range(item_count):
        if index < len(vectors):
            cells.append(
                f'<div class="pipeline-cell">{_render_vector_glyph(vectors[index])}</div>'
            )
        else:
            cells.append('<div class="pipeline-cell"></div>')
    return f'<div class="pipeline-label">{escape(label)}:</div>{"".join(cells)}'


def _render_arrow_row(item_count: int) -> str:
    """Render one centered arrow row."""
    return _render_center_symbol_row(item_count, "↓", "pipeline-arrow")


def _render_plus_row(item_count: int) -> str:
    """Render one centered plus row."""
    return _render_center_symbol_row(item_count, "+", "pipeline-plus")


def _render_center_symbol_row(item_count: int, symbol: str, class_name: str) -> str:
    """Render a symbol in the center token column."""
    center_index = max(item_count // 2, 0)
    cells = []
    for index in range(item_count):
        if index == center_index:
            cells.append(f'<div class="pipeline-cell {class_name}">{symbol}</div>')
        else:
            cells.append('<div class="pipeline-cell"></div>')
    return '<div class="pipeline-label"></div>' + "".join(cells)


def _render_box_cell(value: str, extra_class: str) -> str:
    """Render one boxed value cell."""
    safe_value = escape(_shorten(value, 18))
    return (
        '<div class="pipeline-cell">'
        f'<span class="pipeline-box {extra_class}">{safe_value}</span>'
        "</div>"
    )


def _render_vector_glyph(vector: list[float]) -> str:
    """Render a compact numeric vector preview."""
    preview = _format_vector_preview(vector)
    title = escape(", ".join(f"{value:.4f}" for value in vector[:12]))
    if len(vector) > 12:
        title = f"{title}, ..."
    return f'<span class="vector-glyph" title="{title}">{escape(preview)}</span>'


def _format_vector_preview(vector: list[float], visible_values: int = 2) -> str:
    """Format a vector as a short preview like [0.00, ...]."""
    if not vector:
        return "[]"

    values = ", ".join(f"{value:.2f}" for value in vector[:visible_values])
    if len(vector) > visible_values:
        return f"[{values}, ...]"
    return f"[{values}]"


def _format_visible_token(token: str) -> str:
    """Make whitespace visible inside token boxes."""
    return token.replace(" ", "·").replace("\n", "\\n").replace("\t", "\\t")


def _shorten(value: str, max_length: int) -> str:
    """Shorten text for compact diagram cells."""
    if len(value) <= max_length:
        return value
    return f"{value[: max_length - 1]}…"
