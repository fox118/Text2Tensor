"""High-level text-to-tensor pipeline placeholder."""

from __future__ import annotations

from dataclasses import dataclass

from src.config import (
    DEFAULT_CONTEXT_LENGTH,
    DEFAULT_EMBEDDING_DIM,
    DEFAULT_ENCODER_NAME,
    DEFAULT_STRIDE,
)
from src.pipeline.embeddings import EmbeddingWorkbench
from src.pipeline.sliding_window import create_input_target_pairs
from src.tokenizer.base import BaseTokenizer
from src.tokenizer.simple_tokenizer import SimpleTokenizer


@dataclass
class TextPipelineResult:
    """Container for intermediate placeholder pipeline outputs."""

    raw_text: str
    tokens: list[str]
    token_ids: list[int]
    input_target_pairs: list[tuple[list[int], list[int]]]
    token_embeddings: list[list[float]]
    positional_embeddings: list[list[float]]
    final_input_embeddings: list[list[float]]


class TextPipeline:
    """Placeholder pipeline that connects future learning modules."""

    def __init__(
        self,
        tokenizer: BaseTokenizer | None = None,
        context_length: int = DEFAULT_CONTEXT_LENGTH,
        stride: int = DEFAULT_STRIDE,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        encoder_name: str = DEFAULT_ENCODER_NAME,
    ) -> None:
        """Initialize the placeholder pipeline."""
        self.encoder_name = encoder_name
        self.tokenizer = tokenizer or SimpleTokenizer(encoder_name=encoder_name)
        self.context_length = context_length
        self.stride = stride
        self.embedding_dim = embedding_dim

    def run(self, text: str) -> TextPipelineResult:
        """Run the scaffold pipeline and return placeholder outputs."""
        # TODO: Connect real tokenization, special token insertion, sliding
        # windows, token embeddings, positional embeddings, and tensor shaping.
        tokens = self.tokenizer.tokenize(text)
        token_ids = self.tokenizer.encode(text)
        input_target_pairs = create_input_target_pairs(
            token_ids=token_ids,
            context_length=self.context_length,
            stride=self.stride,
        )
        embedding_workbench = EmbeddingWorkbench(
            vocab_size=self.tokenizer.get_vocab_size(),
            embedding_dim=self.embedding_dim,
            context_length=max(self.context_length, len(token_ids), 1),
        )
        token_embeddings = embedding_workbench.lookup_token_embeddings(token_ids)
        positional_embeddings = embedding_workbench.lookup_positional_embeddings(
            len(token_ids)
        )
        final_input_embeddings = (
            embedding_workbench.combine_token_and_positional_embeddings(
                token_embeddings,
                positional_embeddings,
            )
        )

        return TextPipelineResult(
            raw_text=text,
            tokens=tokens,
            token_ids=token_ids,
            input_target_pairs=input_target_pairs,
            token_embeddings=token_embeddings,
            positional_embeddings=positional_embeddings,
            final_input_embeddings=final_input_embeddings,
        )
