"""Token display component."""

from __future__ import annotations

from html import escape

import streamlit as st


TOKEN_COLORS = [
    ("#E8F3FF", "#175A8A"),
    ("#EAF8EF", "#1F6B3A"),
    ("#FFF3D8", "#7A4D00"),
    ("#F3ECFF", "#5B3A8E"),
    ("#FFECEF", "#8A3046"),
    ("#EAF7F7", "#1D6266"),
    ("#F6F1E8", "#6A4B24"),
    ("#EEF2FF", "#37428A"),
]


def _format_token_text(token: str) -> str:
    """Format token text for visible inline display."""
    visible_token = token.replace(" ", "\u00a0").replace("\n", "\\n")
    return escape(visible_token)


def render_token_display(tokens: list[str]) -> None:
    """Render token strings in a paragraph-like colored flow."""
    # TODO: Add token IDs, byte spans, and hover details when the tokenizer
    # visualization grows beyond the scaffold.
    st.subheader("Tokens")
    if not tokens:
        st.info("No tokens yet.")
        return

    token_spans = []
    for index, token in enumerate(tokens):
        background, foreground = TOKEN_COLORS[index % len(TOKEN_COLORS)]
        token_spans.append(
            (
                '<span class="token-chip" '
                f'style="background:{background}; color:{foreground};" '
                f'title="Token {index}">'
                f"{_format_token_text(token)}"
                "</span>"
            )
        )

    st.markdown(
        f"""
        <style>
            .token-flow {{
                line-height: 2.6;
                overflow-wrap: anywhere;
            }}

            .token-chip {{
                display: inline-block;
                padding: 0.18rem 0.42rem;
                margin: 0.12rem 0.08rem;
                border-radius: 0.38rem;
                border: 1px solid rgba(31, 41, 55, 0.12);
                font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas,
                    "Liberation Mono", "Courier New", monospace;
                font-size: 0.92rem;
                white-space: pre-wrap;
                box-shadow: 0 1px 1px rgba(31, 41, 55, 0.04);
            }}
        </style>
        <div class="token-flow">
            {"".join(token_spans)}
        </div>
        """,
        unsafe_allow_html=True,
    )
