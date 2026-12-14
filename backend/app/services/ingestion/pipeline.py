"""Ingestion pipeline interface.

The worker hands each queued document to an IngestionPipeline and stores what comes back.
This phase ships a placeholder that only verifies the stored file; the retrieval phase
replaces it with parse → chunk → embed (vectors to Chroma, chunk text to Postgres) without
changing the worker or the API.
"""

import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from pypdf import PdfReader


class IngestionError(Exception):
    """A failure whose message is safe to show to the document's owner."""


@dataclass(frozen=True)
class ChunkData:
    ordinal: int
    text: str
    page_start: int
    page_end: int
    token_count: int | None = None


@dataclass(frozen=True)
class IngestionResult:
    page_count: int
    chunks: list[ChunkData] = field(default_factory=list)


class IngestionPipeline(Protocol):
    def run(self, document_id: uuid.UUID, file_path: Path) -> IngestionResult: ...


class PlaceholderIngestionPipeline:
    def run(self, document_id: uuid.UUID, file_path: Path) -> IngestionResult:
        if not file_path.is_file():
            raise IngestionError("The stored file is missing")
        try:
            reader = PdfReader(file_path, strict=False)
            if reader.is_encrypted:
                reader.decrypt("")
            page_count = len(reader.pages)
        except Exception as exc:
            raise IngestionError("The PDF couldn't be read") from exc
        return IngestionResult(page_count=page_count, chunks=[])
