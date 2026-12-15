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


class OnnxCrossEncoderReranker:
    """The same cross-encoder, run with ONNX Runtime instead of PyTorch.

    Uses the ONNX export published in the model's Hugging Face repository (`onnx/model.onnx`)
    and the model's own tokenizer, so scores match the PyTorch version. Useful where PyTorch
    misbehaves (it produced NaN scores and crashed on macOS 14 with torch 2.15) and lighter on
    CPU. `model_name` may also be a local directory containing the tokenizer and ONNX file.
    """

    def __init__(
        self, model_name: str, *, onnx_file: str = "onnx/model.onnx", batch_size: int = 32, max_length: int = 512
    ):
        self._model_name = model_name
        self.onnx_file = onnx_file
        self.batch_size = batch_size
        self.max_length = max_length
        self._session = None
        self._tokenizer = None
        self._inputs: set[str] = set()
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    def _load(self) -> None:
        if self._session is not None:
            return
        with self._lock:
            if self._session is not None:
                return
            import os

            import onnxruntime as ort
            from transformers import AutoTokenizer

            if os.path.isdir(self._model_name):
                path = os.path.join(self._model_name, self.onnx_file)
            else:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(self._model_name, self.onnx_file)
            logger.info("Loading reranker %s with ONNX Runtime (%s)", self._model_name, self.onnx_file)
            self._tokenizer = AutoTokenizer.from_pretrained(self._model_name)
            session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            self._inputs = {i.name for i in session.get_inputs()}
            self._session = session

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        self._load()
        logits: list[float] = []
        for start in range(0, len(passages), self.batch_size):
            batch = list(passages[start : start + self.batch_size])
            encoded = self._tokenizer(  # type: ignore[misc]
                [query] * len(batch),
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="np",
            )
            feed = {name: value.astype("int64") for name, value in encoded.items() if name in self._inputs}
            output = self._session.run(None, feed)[0]  # type: ignore[union-attr]  # shape (batch, 1)
            logits.extend(float(x) for x in output.reshape(len(batch), -1)[:, 0])
        return [sigmoid(x) for x in logits]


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
    if settings.reranker_backend == "onnx":
        return OnnxCrossEncoderReranker(settings.reranker_model)
    return CrossEncoderReranker(settings.reranker_model, device=settings.embedding_device)
