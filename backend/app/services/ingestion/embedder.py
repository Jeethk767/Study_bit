"""Text embedding. The rest of the system sees only the `Embedder` protocol, so swapping the
runtime (e.g. sentence-transformers/PyTorch → ONNX Runtime) changes this file only."""

import hashlib
import logging
import math
import re
import threading
from collections.abc import Sequence
from typing import Protocol

from app.core.config import Settings

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    @property
    def model_name(self) -> str: ...

    @property
    def max_tokens(self) -> int:
        """The longest input the model reads without truncating."""

    def count_tokens(self, text: str) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Hugging Face sentence-transformers model, run with PyTorch. Loaded lazily on first use,
    so importing this module (or starting the API) doesn't load the model."""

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
                    from sentence_transformers import SentenceTransformer  # heavy import, deferred

                    logger.info("Loading embedding model %s on %s", self._model_name, self.device)
                    self._model = SentenceTransformer(self._model_name, device=self.device)
        return self._model

    @property
    def max_tokens(self) -> int:
        return int(self.model.max_seq_length) - 2  # room for the [CLS]/[SEP] tokens the model adds

    def count_tokens(self, text: str) -> int:
        return len(self.model.tokenizer(text, add_special_tokens=False)["input_ids"])

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        return vectors.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class HashingEmbedder:
    """Deterministic bag-of-words vectors from hashed tokens.

    FOR TESTS AND OFFLINE DEVELOPMENT ONLY: it needs no model download, but has no
    understanding of meaning (synonyms score zero). Never use it for real documents.
    """

    _TOKEN = re.compile(r"\w+|[^\w\s]")

    def __init__(self, dimensions: int = 256, max_tokens: int = 382):
        self.dimensions = dimensions
        self._max_tokens = max_tokens

    @property
    def model_name(self) -> str:
        return f"hashing-{self.dimensions}"

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, text: str) -> int:
        return len(self._TOKEN.findall(text))

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dimensions
        for token in self._TOKEN.findall(text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            vec[index] += 1.0 if digest[4] & 1 else -1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedding_provider == "sentence-transformers":
        return SentenceTransformerEmbedder(
            settings.embedding_model, device=settings.embedding_device, batch_size=settings.embedding_batch_size
        )
    if settings.embedding_provider == "hashing":
        logger.warning("Using the hashing embedder: for tests/offline development only, not real search")
        return HashingEmbedder()
    raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")
