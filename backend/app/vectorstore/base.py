"""Vector store interface.

ChromaDB holds one embedding per chunk, keyed by the Postgres `chunks.id`, with metadata
{owner_id, document_id} for filtering, and no chunk text: text and page numbers live in
Postgres only.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from app.core.config import Settings


class VectorStoreError(Exception):
    """The vector store couldn't complete an operation (e.g. it is unreachable)."""


@dataclass(frozen=True)
class VectorRecord:
    chunk_id: uuid.UUID
    document_id: uuid.UUID
    owner_id: uuid.UUID
    embedding: list[float]


@dataclass(frozen=True)
class VectorHit:
    chunk_id: uuid.UUID
    similarity: float  # cosine similarity, higher is closer
    embedding: list[float] | None = None


class VectorStore(Protocol):
    def upsert(self, records: Sequence[VectorRecord]) -> None:
        """Insert or replace vectors by chunk ID. Idempotent."""

    def delete_document(self, document_id: uuid.UUID) -> None:
        """Remove every vector belonging to the document. Idempotent."""

    def count_document(self, document_id: uuid.UUID) -> int: ...

    def query(
        self,
        embedding: list[float],
        *,
        owner_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID],
        limit: int,
        include_embeddings: bool = False,
    ) -> list[VectorHit]:
        """Nearest chunks, restricted to the owner's listed documents. The owner filter is always
        applied, so a bug elsewhere can't leak another user's vectors."""

    def check_ready(self) -> None:
        """Raise VectorStoreError if the store is unreachable."""


class NullVectorStore:
    """Stores nothing. For running the API without ChromaDB (e.g. some tests)."""

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        return None

    def delete_document(self, document_id: uuid.UUID) -> None:
        return None

    def count_document(self, document_id: uuid.UUID) -> int:
        return 0

    def query(self, embedding, *, owner_id, document_ids, limit, include_embeddings=False) -> list[VectorHit]:
        return []

    def check_ready(self) -> None:
        return None


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store_backend == "none":
        return NullVectorStore()
    if settings.vector_store_backend == "chroma":
        from app.vectorstore.chroma import ChromaVectorStore

        return ChromaVectorStore(
            host=settings.chroma_host,
            port=settings.chroma_port,
            collection_name=collection_name_for(settings.chroma_collection_prefix, settings.embedding_model_label),
        )
    raise ValueError(f"Unknown vector store backend: {settings.vector_store_backend}")


def collection_name_for(prefix: str, model_label: str) -> str:
    """One collection per embedding model: vectors from different models are never mixed, and
    switching models means filling a new collection rather than corrupting the current one."""
    slug = "".join(ch if ch.isalnum() else "-" for ch in model_label.lower()).strip("-")
    while "--" in slug:
        slug = slug.replace("--", "-")
    return f"{prefix}__{slug}"[:63]  # Chroma limits names to 63 characters
