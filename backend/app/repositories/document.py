import uuid
from collections.abc import Sequence
from datetime import datetime

from sqlalchemy import delete, func, select, update
from sqlalchemy.orm import Session

from app.models import Chunk, Document, DocumentStatus, IngestionJob, JobStatus


class DocumentRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_for_owner(self, document_id: uuid.UUID, owner_id: uuid.UUID) -> Document | None:
        return self.session.scalar(select(Document).where(Document.id == document_id, Document.owner_id == owner_id))

    def get_many_for_owner(self, document_ids: Sequence[uuid.UUID], owner_id: uuid.UUID) -> list[Document]:
        if not document_ids:
            return []
        return list(
            self.session.scalars(select(Document).where(Document.id.in_(document_ids), Document.owner_id == owner_id))
        )

    def list_completed_for_owner(self, owner_id: uuid.UUID) -> list[Document]:
        return list(
            self.session.scalars(
                select(Document).where(Document.owner_id == owner_id, Document.status == DocumentStatus.COMPLETED)
            )
        )

    def get_by_sha256(self, owner_id: uuid.UUID, sha256: str) -> Document | None:
        return self.session.scalar(select(Document).where(Document.owner_id == owner_id, Document.sha256 == sha256))

    def list_for_owner(
        self, owner_id: uuid.UUID, *, status: DocumentStatus | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        conditions = [Document.owner_id == owner_id]
        if status is not None:
            conditions.append(Document.status == status)
        total = self.session.scalar(select(func.count()).select_from(Document).where(*conditions)) or 0
        items = self.session.scalars(
            select(Document)
            .where(*conditions)
            .order_by(Document.created_at.desc(), Document.id)
            .limit(limit)
            .offset(offset)
        )
        return list(items), total

    def add(self, document: Document) -> Document:
        self.session.add(document)
        return document

    def delete(self, document: Document) -> None:
        self.session.delete(document)

    def chunk_counts(self, document_ids: Sequence[uuid.UUID]) -> dict[uuid.UUID, int]:
        if not document_ids:
            return {}
        rows = self.session.execute(
            select(Chunk.document_id, func.count())
            .where(Chunk.document_id.in_(document_ids))
            .group_by(Chunk.document_id)
        )
        return {doc_id: count for doc_id, count in rows}

    def list_chunks(self, document_id: uuid.UUID, *, limit: int, offset: int) -> tuple[list[Chunk], int]:
        total = (
            self.session.scalar(select(func.count()).select_from(Chunk).where(Chunk.document_id == document_id)) or 0
        )
        items = self.session.scalars(
            select(Chunk).where(Chunk.document_id == document_id).order_by(Chunk.ordinal).limit(limit).offset(offset)
        )
        return list(items), total

    def replace_chunks(self, document_id: uuid.UUID, chunks: Sequence[Chunk]) -> None:
        """Idempotent for retries: a re-run replaces whatever an earlier attempt wrote."""
        self.session.execute(delete(Chunk).where(Chunk.document_id == document_id))
        self.session.add_all(chunks)


class IngestionJobRepository:
    def __init__(self, session: Session):
        self.session = session

    def add(self, job: IngestionJob) -> IngestionJob:
        self.session.add(job)
        return job

    def get(self, job_id: uuid.UUID, *, for_update: bool = False) -> IngestionJob | None:
        stmt = select(IngestionJob).where(IngestionJob.id == job_id)
        if for_update:
            stmt = stmt.with_for_update()
        return self.session.scalar(stmt)

    def claim_next(self, now: datetime) -> IngestionJob | None:
        """Lock the oldest due job. SKIP LOCKED lets several workers poll without blocking each other."""
        return self.session.scalar(
            select(IngestionJob)
            .where(IngestionJob.status == JobStatus.QUEUED, IngestionJob.available_at <= now)
            .order_by(IngestionJob.available_at, IngestionJob.created_at)
            .limit(1)
            .with_for_update(skip_locked=True)
        )

    def stale_running(self, started_before: datetime) -> list[IngestionJob]:
        """Jobs left 'running' by a worker that died, locked so two reapers can't both handle them."""
        return list(
            self.session.scalars(
                select(IngestionJob)
                .where(IngestionJob.status == JobStatus.RUNNING, IngestionJob.started_at < started_before)
                .with_for_update(skip_locked=True)
            )
        )

    def set_document_status(self, document_id: uuid.UUID, **values: object) -> None:
        self.session.execute(update(Document).where(Document.id == document_id).values(**values))
