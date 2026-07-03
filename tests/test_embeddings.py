"""Tests for the embedding workbench."""

from __future__ import annotations

from src.pipeline.embeddings import EmbeddingWorkbench


def test_embedding_workbench_reuses_instance_layers() -> None:
    """The workbench owns embedding layers as instance state."""
    workbench = EmbeddingWorkbench(vocab_size=10, embedding_dim=4, context_length=3)

    assert workbench.token_embedding_layer is workbench.token_embedding_layer
    assert workbench.positional_embedding_layer is workbench.positional_embedding_layer


def test_embedding_workbench_returns_expected_shapes() -> None:
    """Embedding lookups return list shapes matching the configured dimensions."""
    workbench = EmbeddingWorkbench(vocab_size=10, embedding_dim=4, context_length=3)

    token_embeddings = workbench.lookup_token_embeddings([1, 2])
    positional_embeddings = workbench.lookup_positional_embeddings(length=2)
    combined_embeddings = workbench.combine_token_and_positional_embeddings(
        token_embeddings,
        positional_embeddings,
    )

    assert len(token_embeddings) == 2
    assert len(token_embeddings[0]) == 4
    assert len(positional_embeddings) == 2
    assert len(positional_embeddings[0]) == 4
    assert len(combined_embeddings) == 2
    assert len(combined_embeddings[0]) == 4
