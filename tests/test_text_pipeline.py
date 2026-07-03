"""Tests for the high-level placeholder text pipeline."""

from __future__ import annotations

from src.pipeline.text_pipeline import TextPipeline, TextPipelineResult


class FakeEncoding:
    """Small test double for a tiktoken encoding."""

    n_vocab = 10

    def encode(self, text: str) -> list[int]:
        """Return one fake token ID for the full text."""
        return [0] if text else []

    def decode(self, token_ids: list[int]) -> str:
        """Decode fake token IDs."""
        return "hello world" if token_ids else ""

    def decode_single_token_bytes(self, token_id: int) -> bytes:
        """Return bytes for one fake token."""
        return b"hello world"


def test_text_pipeline_returns_result_container() -> None:
    """The placeholder pipeline returns a structured result."""
    pipeline = TextPipeline()
    result = pipeline.run("hello world")

    assert isinstance(result, TextPipelineResult)
    assert result.raw_text == "hello world"
    assert isinstance(result.tokens, list)
    assert isinstance(result.token_ids, list)
    assert isinstance(result.input_target_pairs, list)
    assert isinstance(result.token_embeddings, list)
    assert isinstance(result.positional_embeddings, list)
    assert isinstance(result.final_input_embeddings, list)
    assert len(result.final_input_embeddings) == len(result.token_embeddings)


def test_text_pipeline_passes_encoder_name_to_default_tokenizer(monkeypatch) -> None:
    """The pipeline default tokenizer should use the selected encoder."""
    monkeypatch.setattr(
        "src.tokenizer.simple_tokenizer.tiktoken.get_encoding",
        lambda encoder_name: FakeEncoding(),
    )
    pipeline = TextPipeline(encoder_name="cl100k_base")

    assert pipeline.encoder_name == "cl100k_base"
    assert getattr(pipeline.tokenizer, "encoder_name") == "cl100k_base"
