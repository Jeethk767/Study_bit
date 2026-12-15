import logging
import threading
import uuid
from collections.abc import Sequence

import chromadb

from app.vectorstore.base import VectorHit, VectorRecord, VectorStoreError

logger = logging.getLogger(__name__)


class ChromaVectorStore:
    """ChromaDB over HTTP. The API and the worker are separate processes, so they share one
    Chroma server rather than each opening the same on-disk database (which isn't safe)."""

    def __init__(self, *, host: str, port: int, collection_name: str):
        self.host = host
        self.port = port
        self.collection_name = collection_name
        self._client = None
        self._collection = None
        self._lock = threading.Lock()

    # Connect lazily: the API should start (and report "not ready") even if Chroma is down.
    def _get_collection(self):
        if self._collection is None:
            with self._lock:
                if self._collection is None:
                    try:
                        self._client = chromadb.HttpClient(host=self.host, port=self.port)
                        self._collection = self._client.get_or_create_collection(
                            self.collection_name,
                            metadata={"hnsw:space": "cosine"},
                            embedding_function=None,  # we always supply vectors ourselves
                        )
                    except Exception as exc:
                        self._client = None
                        raise VectorStoreError(f"ChromaDB unavailable at {self.host}:{self.port}: {exc}") from exc
        return self._collection

    def upsert(self, records: Sequence[VectorRecord]) -> None:
        if not records:
            return
        collection = self._get_collection()
        try:
            batch = max(1, min(1000, self._client.get_max_batch_size()))  # type: ignore[union-attr]
            for i in range(0, len(records), batch):
                part = records[i : i + batch]
                collection.upsert(
                    ids=[str(r.chunk_id) for r in part],
                    embeddings=[r.embedding for r in part],
                    metadatas=[{"document_id": str(r.document_id), "owner_id": str(r.owner_id)} for r in part],
                )
        except Exception as exc:
            raise VectorStoreError(f"Writing vectors failed: {exc}") from exc

    def delete_document(self, document_id: uuid.UUID) -> None:
        collection = self._get_collection()
        try:
            collection.delete(where={"document_id": str(document_id)})
        except Exception as exc:
            raise VectorStoreError(f"Deleting vectors failed: {exc}") from exc

    def count_document(self, document_id: uuid.UUID) -> int:
        collection = self._get_collection()
        try:
            return len(collection.get(where={"document_id": str(document_id)}, include=[])["ids"])
        except Exception as exc:
            raise VectorStoreError(f"Reading vectors failed: {exc}") from exc

    def query(
        self,
        embedding: list[float],
        *,
        owner_id: uuid.UUID,
        document_ids: Sequence[uuid.UUID],
        limit: int,
        include_embeddings: bool = False,
    ) -> list[VectorHit]:
        if not document_ids or limit < 1:
            return []
        collection = self._get_collection()
        where = {
            "$and": [
                {"owner_id": str(owner_id)},
                {"document_id": {"$in": [str(d) for d in document_ids]}},
            ]
        }
        include = ["distances", "embeddings"] if include_embeddings else ["distances"]
        try:
            result = collection.query(query_embeddings=[embedding], n_results=limit, where=where, include=include)
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc
        ids = result["ids"][0]
        distances = result["distances"][0]
        embeddings = result["embeddings"][0] if include_embeddings else [None] * len(ids)
        return [
            VectorHit(
                chunk_id=uuid.UUID(i),
                similarity=1.0 - float(d),  # Chroma returns cosine distance
                embedding=[float(x) for x in e] if e is not None else None,
            )
            for i, d, e in zip(ids, distances, embeddings, strict=True)
        ]

    def check_ready(self) -> None:
        self._get_collection()
        try:
            self._client.heartbeat()  # type: ignore[union-attr]
        except Exception as exc:
            raise VectorStoreError(f"ChromaDB heartbeat failed: {exc}") from exc
