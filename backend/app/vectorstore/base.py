"""Vector store interface.

ChromaDB will hold one embedding per chunk, keyed by the Postgres `chunks.id`, with metadata
{user_id, document_id} for filtering, and no chunk text. This phase only needs deletion
(so deleting a document can't leave orphaned vectors); the Chroma adapter and the
add/query methods arrive with the retrieval phase.
"""

import uuid
from typing import Protocol

from app.core.config import Settings


class VectorStoreError(Exception):
    """The vector store couldn't complete an operation (e.g. it is unreachable)."""


class VectorStore(Protocol):
    def delete_document(self, document_id: uuid.UUID) -> None:
        """Remove every vector belonging to the document. Must be idempotent."""

    def check_ready(self) -> None:
        """Raise VectorStoreError if the store is unreachable."""


class NullVectorStore:
    """Used until embeddings exist: there is nothing to delete."""

    def delete_document(self, document_id: uuid.UUID) -> None:
        return None

    def check_ready(self) -> None:
        return None


def build_vector_store(settings: Settings) -> VectorStore:
    if settings.vector_store_backend == "none":
        return NullVectorStore()
    raise ValueError(f"Unknown vector store backend: {settings.vector_store_backend}")
