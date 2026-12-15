"""Cross-encoder reranking.

A bi-encoder (the embedding model) embeds query and passage separately, which is fast but
coarse. A cross-encoder reads the query and passage together and scores how well the passage
answers the query: much more accurate, but too slow to run on every chunk. So it only
re-orders the few dozen candidates that dense + BM25 search already found.
"""

import logging
import math
import threading
from collections.abc import Sequence
from typing import Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Reranker(Protocol):
    @property
    def model_name(self) -> str: ...

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Relevance of each passage to the query, in [0, 1]; higher is better."""


class CrossEncoderReranker:
    """sentence-transformers CrossEncoder, loaded lazily on first use."""

    def __init__(self, model_name: str, *, device: str = "cpu", batch_size: int = 32):
        self._model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self._model = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading reranker %s on %s", self._model_name, self.device)
                    self._model = CrossEncoder(self._model_name, device=self.device)
        return self._model

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        import torch

        # Ask for raw logits explicitly. Depending on the model's saved config,
        # sentence-transformers may already apply a sigmoid by default; applying ours on top
        # would squash every score into 0.5-0.73 and make the relevance threshold meaningless.
        logits = self.model.predict(
            [(query, p) for p in passages],
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
        )
        return [sigmoid(float(x)) for x in logits]


def sigmoid(x: float) -> float:
    """Logit -> probability in [0, 1]. Numerically stable for large |x|; NaN stays NaN so the
    caller can detect a broken model."""
    if math.isnan(x):
        return x
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    z = math.exp(x)
    return z / (1.0 + z)


class TermOverlapReranker:
    """FOR TESTS AND OFFLINE DEVELOPMENT ONLY: scores by the share of query terms present in
    the passage. Needs no model download; not a real relevance model."""

    @property
    def model_name(self) -> str:
        return "term-overlap"

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        from app.services.retrieval.bm25 import analyze

        terms = set(analyze(query))
        if not terms:
            return [0.0] * len(passages)
        return [len(terms & set(analyze(p))) / len(terms) for p in passages]


def build_reranker(settings: Settings) -> Reranker | None:
    if settings.reranker_provider == "none":
        return None
    if settings.reranker_provider == "term-overlap":
        logger.warning("Using the term-overlap reranker: for tests/offline development only")
        return TermOverlapReranker()
    return CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
