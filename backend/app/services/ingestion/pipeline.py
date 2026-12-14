"""Ingestion pipeline: parse → chunk → embed → store vectors.

The worker hands each claimed document to a pipeline and saves what comes back (chunk rows
and the document's status) in Postgres. Vectors go to ChromaDB here, under the same IDs as
the chunk rows the worker will write.

Ordering, given that Postgres and Chroma can't share a transaction:
1. old vectors for the document are deleted first, so retries never leave duplicates;
2. new vectors are written;
3. the worker then replaces the chunk rows and marks the document completed.
If step 3 doesn't happen (crash, or the document was deleted meanwhile), the worker removes
the vectors again, and a retry redoes everything from step 1.
"""

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from app.services.ingestion.chunker import TokenChunker
from app.services.ingestion.embedder import Embedder
from app.services.ingestion.errors import IngestionError
from app.services.ingestion.parser import PdfParser
from app.vectorstore import VectorRecord, VectorStore, VectorStoreError

logger = logging.getLogger(__name__)

__all__ = ["ChunkData", "DocumentIngestionPipeline", "IngestionError", "IngestionInput", "IngestionResult"]


@dataclass(frozen=True)
class IngestionInput:
    document_id: uuid.UUID
    owner_id: uuid.UUID
    file_path: Path


@dataclass(frozen=True)
class ChunkData:
    id: uuid.UUID
    ordinal: int
    text: str
    page_start: int
    page_end: int
    token_count: int | None = None


@dataclass(frozen=True)
class IngestionResult:
    page_count: int
    chunks: list[ChunkData] = field(default_factory=list)
    pages_without_text: int = 0
    embedding_model: str | None = None
    chunking_version: str | None = None


class IngestionPipeline(Protocol):
    def run(self, job: IngestionInput) -> IngestionResult: ...


class DocumentIngestionPipeline:
    def __init__(self, parser: PdfParser, chunker: TokenChunker, embedder: Embedder, vector_store: VectorStore):
        self.parser = parser
        self.chunker = chunker
        self.embedder = embedder
        self.vector_store = vector_store

    def run(self, job: IngestionInput) -> IngestionResult:
        if not job.file_path.is_file():
            raise IngestionError("The stored file is missing")
        started = time.perf_counter()

        parsed = self.parser.parse(job.file_path)
        if self.chunker.chunk_size > self.embedder.max_tokens:
            raise RuntimeError(
                f"CHUNK_SIZE_TOKENS ({self.chunker.chunk_size}) exceeds what {self.embedder.model_name} "
                f"reads ({self.embedder.max_tokens} tokens)"
            )
        text_chunks = self.chunker.chunk(parsed)
        if not text_chunks:
            raise IngestionError("No text could be extracted from the PDF")
        chunks = [
            ChunkData(
                id=uuid.uuid4(),
                ordinal=c.ordinal,
                text=c.text,
                page_start=c.page_start,
                page_end=c.page_end,
                token_count=c.token_count,
            )
            for c in text_chunks
        ]

        embeddings = self.embedder.embed_documents([c.text for c in chunks])
        try:
            self.vector_store.delete_document(job.document_id)
            self.vector_store.upsert(
                [
                    VectorRecord(chunk_id=c.id, document_id=job.document_id, owner_id=job.owner_id, embedding=e)
                    for c, e in zip(chunks, embeddings, strict=True)
                ]
            )
        except VectorStoreError:
            self._cleanup(job.document_id)
            raise  # transient infrastructure problem: the worker retries

        logger.info(
            "Document %s: %d pages (%d without text) → %d chunks in %.1fs",
            job.document_id,
            parsed.page_count,
            parsed.pages_without_text,
            len(chunks),
            time.perf_counter() - started,
        )
        return IngestionResult(
            page_count=parsed.page_count,
            chunks=chunks,
            pages_without_text=parsed.pages_without_text,
            embedding_model=self.embedder.model_name,
            chunking_version=self.chunker.version,
        )

    def discard(self, document_id: uuid.UUID) -> None:
        """Remove vectors written for a document whose results won't be kept."""
        self._cleanup(document_id)

    def _cleanup(self, document_id: uuid.UUID) -> None:
        try:
            self.vector_store.delete_document(document_id)
        except VectorStoreError:
            logger.warning("Couldn't remove vectors for document %s; the next attempt replaces them", document_id)
