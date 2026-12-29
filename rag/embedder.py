"""Local PyTorch embeddings with sentence-transformers (BAAI/bge-small-en-v1.5 by default)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from functools import cached_property

from rag.config import EMBEDDING_BATCH_SIZE, EMBEDDING_MODEL

log = logging.getLogger(__name__)

# BGE models expect this instruction in front of search queries (not in front of documents).
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon
        return "mps"
    return "cpu"


class Embedder:
    """Wraps one SentenceTransformer model; vectors are L2-normalised for cosine search."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, batch_size: int = EMBEDDING_BATCH_SIZE):
        self.model_name = model_name
        self.batch_size = batch_size

    @cached_property
    def model(self):
        from sentence_transformers import SentenceTransformer

        device = pick_device()
        log.info("loading %s on %s", self.model_name, device)
        return SentenceTransformer(self.model_name, device=device)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def count_tokens(self, text: str) -> int:
        """Token count in the model's own tokenizer, without [CLS]/[SEP]."""
        return len(self.model.tokenizer(text, add_special_tokens=False, verbose=False)["input_ids"])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        prefix = BGE_QUERY_INSTRUCTION if "bge" in self.model_name.lower() else ""
        return self.embed_documents([prefix + text])[0]
