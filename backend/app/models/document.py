"""Documents, their text chunks and their ingestion jobs.

Data ownership between the two stores:
- PostgreSQL (these tables) is the system of record: document metadata, processing state and
  the chunk text with page numbers. BM25 search and citations read chunk text from here.
- ChromaDB holds only the embedding for each chunk, under the same UUID as `chunks.id`, plus
  the few IDs needed to filter (user_id, document_id). It never stores chunk text, so the
  two stores share keys, not content, and Chroma can be rebuilt from this table.
"""

import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import BigInteger, CheckConstraint, ForeignKey, Index, String, Text, UniqueConstraint, func, text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, string_enum

if TYPE_CHECKING:
    from app.models.user import User


class DocumentStatus(enum.StrEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class JobStatus(enum.StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Document(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "documents"
    __table_args__ = (
        UniqueConstraint("owner_id", "sha256"),  # same file uploaded twice by one user
        CheckConstraint("size_bytes > 0", name="size_positive"),
        CheckConstraint("page_count IS NULL OR page_count > 0", name="page_count_positive"),
        CheckConstraint("char_length(sha256) = 64", name="sha256_length"),
        CheckConstraint(
            "pages_without_text IS NULL OR pages_without_text >= 0", name="pages_without_text_non_negative"
        ),
        Index("ix_documents_owner_id_created_at", "owner_id", "created_at"),
    )

    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    # Server-generated ("<owner_id>/<document_id>.pdf"); the uploaded filename is never used as a path.
    storage_key: Mapped[str] = mapped_column(String(512), unique=True)
    content_type: Mapped[str] = mapped_column(String(100))
    size_bytes: Mapped[int] = mapped_column(BigInteger)
    sha256: Mapped[str] = mapped_column(String(64))
    page_count: Mapped[int | None]
    status: Mapped[DocumentStatus] = mapped_column(
        string_enum(DocumentStatus, "document_status"),
        default=DocumentStatus.PENDING,
        server_default=DocumentStatus.PENDING.value,
    )
    error_message: Mapped[str | None] = mapped_column(Text)
    processing_started_at: Mapped[datetime | None]
    processed_at: Mapped[datetime | None]
    # Which model and chunking rules produced this document's chunks and vectors. Changing
    # either means re-processing, and these columns show which documents are affected.
    embedding_model: Mapped[str | None] = mapped_column(String(200))
    chunking_version: Mapped[str | None] = mapped_column(String(50))
    # Pages with no extractable text (e.g. scanned images), so the owner can be told.
    pages_without_text: Mapped[int | None]

    owner: Mapped["User"] = relationship(back_populates="documents")
    chunks: Mapped[list["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True, order_by="Chunk.ordinal"
    )
    ingestion_jobs: Mapped[list["IngestionJob"]] = relationship(
        back_populates="document", cascade="all, delete-orphan", passive_deletes=True
    )


class Chunk(UUIDPrimaryKeyMixin, Base):
    """A passage of a document. `id` doubles as the vector ID in ChromaDB.

    Filled by the ingestion pipeline (retrieval phase); empty until then.
    """

    __tablename__ = "chunks"
    __table_args__ = (
        UniqueConstraint("document_id", "ordinal"),
        CheckConstraint("ordinal >= 0", name="ordinal_non_negative"),
        CheckConstraint("page_start >= 1 AND page_end >= page_start", name="page_range_valid"),
        CheckConstraint("token_count IS NULL OR token_count > 0", name="token_count_positive"),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"))
    ordinal: Mapped[int]
    text: Mapped[str] = mapped_column(Text)
    page_start: Mapped[int]
    page_end: Mapped[int]
    token_count: Mapped[int | None]
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    document: Mapped[Document] = relationship(back_populates="chunks")


class IngestionJob(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """A unit of work for the ingestion worker, which claims jobs with SELECT ... FOR UPDATE SKIP LOCKED."""

    __tablename__ = "ingestion_jobs"
    __table_args__ = (
        CheckConstraint("attempts >= 0", name="attempts_non_negative"),
        CheckConstraint("max_attempts >= 1", name="max_attempts_positive"),
        # Small partial index: the worker only ever scans queued jobs.
        Index("ix_ingestion_jobs_queue", "available_at", postgresql_where=text("status = 'queued'")),
    )

    document_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("documents.id", ondelete="CASCADE"), index=True)
    status: Mapped[JobStatus] = mapped_column(
        string_enum(JobStatus, "job_status"), default=JobStatus.QUEUED, server_default=JobStatus.QUEUED.value
    )
    attempts: Mapped[int] = mapped_column(default=0, server_default=text("0"))
    max_attempts: Mapped[int]
    available_at: Mapped[datetime]
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]
    error_message: Mapped[str | None] = mapped_column(Text)

    document: Mapped[Document] = relationship(back_populates="ingestion_jobs")
