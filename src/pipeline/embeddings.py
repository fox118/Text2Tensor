"""Stateful embedding helpers for future PyTorch implementation."""

from __future__ import annotations

import torch
from torch import nn


class EmbeddingWorkbench:
    """Own token and positional embedding layers for one experiment.

    The class keeps embedding layers as instance state so future calls can share
    the same weights instead of creating local embeddings inside each function.
    """

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        context_length: int,
    ) -> None:
        """Create token and positional embedding layers."""
        self.vocab_size = max(1, vocab_size)
        self.embedding_dim = max(1, embedding_dim)
        self.context_length = max(1, context_length)
        self.token_embedding_layer = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.embedding_dim,
        )
        self.positional_embedding_layer = nn.Embedding(
            num_embeddings=self.context_length,
            embedding_dim=self.embedding_dim,
        )

    def lookup_token_embeddings(self, token_ids: list[int]) -> list[list[float]]:
        """Look up token embeddings for token IDs."""
        # TODO: Let the UI display real tensor values, gradients, and layer
        # weights once the embedding lesson is implemented.
        if not token_ids:
            return []

        safe_token_ids = [token_id % self.vocab_size for token_id in token_ids]
        input_ids = torch.tensor(safe_token_ids, dtype=torch.long)
        embeddings = self.token_embedding_layer(input_ids)
        return embeddings.detach().tolist()

    def lookup_positional_embeddings(self, length: int | None = None) -> list[list[float]]:
        """Look up positional embeddings for a sequence length."""
        # TODO: Compare learned positional embeddings with fixed alternatives.
        sequence_length = self.context_length if length is None else max(0, length)
        sequence_length = min(sequence_length, self.context_length)
        if sequence_length == 0:
            return []

        positions = torch.arange(sequence_length, dtype=torch.long)
        embeddings = self.positional_embedding_layer(positions)
        return embeddings.detach().tolist()

    def combine_token_and_positional_embeddings(
        self,
        token_embeddings: list[list[float]],
        positional_embeddings: list[list[float]],
    ) -> list[list[float]]:
        """Combine token and positional embeddings by elementwise addition."""
        # TODO: Replace list conversion with direct tensor operations in the
        # final PyTorch pipeline.
        if len(token_embeddings) != len(positional_embeddings):
            return []

        token_tensor = torch.tensor(token_embeddings, dtype=torch.float)
        positional_tensor = torch.tensor(positional_embeddings, dtype=torch.float)
        return (token_tensor + positional_tensor).tolist()

    def describe_tensor_shape(self, rows: int, columns: int) -> tuple[int, int]:
        """Return a simple shape tuple for placeholder tensor displays."""
        # TODO: Replace with helpers that inspect real tensor objects.
        return rows, columns
