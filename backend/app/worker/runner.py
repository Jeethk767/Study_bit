"""Ingestion worker backed by a PostgreSQL job table.

Why not Celery/Redis: the stack has no message broker, and upload volume doesn't need one.
`SELECT ... FOR UPDATE SKIP LOCKED` gives safe concurrent claiming, so several worker
processes can run side by side.

A job's life: queued → running → succeeded, or back to queued with a delay (retry) until
max_attempts, then failed. The document's status mirrors it: pending → processing →
completed | failed.
"""

import logging
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.models import Chunk, Document, DocumentStatus, JobStatus
from app.repositories import DocumentRepository, IngestionJobRepository
from app.services.ingestion.errors import IngestionError
from app.services.ingestion.pipeline import IngestionInput, IngestionPipeline, IngestionResult
from app.storage import FileStorage
from app.vectorstore import VectorStoreError

logger = logging.getLogger(__name__)

GENERIC_FAILURE = "Processing failed because of an unexpected error"


def utcnow() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class ClaimedJob:
    job_id: uuid.UUID
    document_id: uuid.UUID
    owner_id: uuid.UUID
    storage_key: str
    attempt: int
    max_attempts: int


class IngestionWorker:
    def __init__(
        self,
        session_factory: sessionmaker[Session],
        storage: FileStorage,
        pipeline: IngestionPipeline,
        settings: Settings,
        clock: Callable[[], datetime] = utcnow,
    ):
        self.session_factory = session_factory
        self.storage = storage
        self.pipeline = pipeline
        self.settings = settings
        self.clock = clock

    # --- one iteration ----------------------------------------------------------

    def process_next_job(self) -> bool:
        """Claim and process one due job. Returns False when there was nothing to do."""
        claimed = self._claim()
        if claimed is None:
            return False
        logger.info(
            "Processing document %s (attempt %d/%d)", claimed.document_id, claimed.attempt, claimed.max_attempts
        )
        try:
            result = self.pipeline.run(
                IngestionInput(claimed.document_id, claimed.owner_id, self.storage.local_path(claimed.storage_key))
            )
        except IngestionError as exc:  # a problem with the file itself
            self._record_failure(claimed, str(exc))
        except VectorStoreError as exc:  # infrastructure: worth retrying
            logger.warning("Vector store error for document %s: %s", claimed.document_id, exc)
            self._record_failure(claimed, "The search index was unavailable")
        except Exception:
            logger.exception("Unexpected ingestion error for document %s", claimed.document_id)
            self._record_failure(claimed, GENERIC_FAILURE)
        else:
            self._record_success(claimed, result)
        return True

    def _claim(self) -> ClaimedJob | None:
        now = self.clock()
        with self.session_factory() as session:
            jobs = IngestionJobRepository(session)
            job = jobs.claim_next(now)
            if job is None:
                return None
            document = session.get(Document, job.document_id)
            if document is None:  # deleted between queueing and claiming; cascade normally removes the job
                session.delete(job)
                session.commit()
                return None
            job.status = JobStatus.RUNNING
            job.attempts += 1
            job.started_at = now
            job.finished_at = None
            document.status = DocumentStatus.PROCESSING
            document.processing_started_at = now
            document.error_message = None
            session.commit()  # release the row lock while the (slow) pipeline runs
            return ClaimedJob(
                job.id, document.id, document.owner_id, document.storage_key, job.attempts, job.max_attempts
            )

    def _record_success(self, claimed: ClaimedJob, result: IngestionResult) -> None:
        now = self.clock()
        with self.session_factory() as session:
            job = IngestionJobRepository(session).get(claimed.job_id, for_update=True)
            if job is None:
                logger.info("Document %s was deleted during processing; discarding results", claimed.document_id)
                self._discard(claimed.document_id)
                return
            DocumentRepository(session).replace_chunks(
                claimed.document_id,
                [
                    Chunk(
                        id=c.id,
                        document_id=claimed.document_id,
                        ordinal=c.ordinal,
                        text=c.text,
                        page_start=c.page_start,
                        page_end=c.page_end,
                        token_count=c.token_count,
                    )
                    for c in result.chunks
                ],
            )
            job.status = JobStatus.SUCCEEDED
            job.finished_at = now
            job.error_message = None
            IngestionJobRepository(session).set_document_status(
                claimed.document_id,
                status=DocumentStatus.COMPLETED,
                page_count=result.page_count,
                pages_without_text=result.pages_without_text,
                embedding_model=result.embedding_model,
                chunking_version=result.chunking_version,
                processed_at=now,
                error_message=None,
            )
            try:
                session.commit()
            except Exception:
                # Postgres didn't take the chunks, so the vectors just written point at nothing.
                session.rollback()
                self._discard(claimed.document_id)
                raise
        logger.info("Document %s processed (%d chunks)", claimed.document_id, len(result.chunks))

    def _discard(self, document_id: uuid.UUID) -> None:
        discard = getattr(self.pipeline, "discard", None)
        if discard is not None:
            discard(document_id)

    def _record_failure(self, claimed: ClaimedJob, message: str) -> None:
        now = self.clock()
        with self.session_factory() as session:
            jobs = IngestionJobRepository(session)
            job = jobs.get(claimed.job_id, for_update=True)
            if job is None:
                return
            job.error_message = message
            if job.attempts >= job.max_attempts:
                job.status = JobStatus.FAILED
                job.finished_at = now
                jobs.set_document_status(claimed.document_id, status=DocumentStatus.FAILED, error_message=message)
                logger.warning("Document %s failed permanently: %s", claimed.document_id, message)
            else:
                delay = self.settings.ingestion_retry_base_seconds * (2 ** (job.attempts - 1))
                job.status = JobStatus.QUEUED
                job.available_at = now + timedelta(seconds=delay)
                jobs.set_document_status(
                    claimed.document_id,
                    status=DocumentStatus.PENDING,
                    error_message=f"Attempt {job.attempts} of {job.max_attempts} failed: {message}. Retrying.",
                )
                logger.warning(
                    "Document %s attempt %d failed, retry in %ss: %s", claimed.document_id, job.attempts, delay, message
                )
            session.commit()

    # --- housekeeping -----------------------------------------------------------

    def requeue_stale_jobs(self) -> int:
        """Recover jobs whose worker died mid-run (left 'running' longer than the job timeout)."""
        now = self.clock()
        cutoff = now - timedelta(seconds=self.settings.ingestion_job_timeout_seconds)
        with self.session_factory() as session:
            jobs = IngestionJobRepository(session)
            stale = jobs.stale_running(cutoff)
            for job in stale:
                message = "Processing timed out"
                job.error_message = message
                if job.attempts >= job.max_attempts:
                    job.status = JobStatus.FAILED
                    job.finished_at = now
                    jobs.set_document_status(job.document_id, status=DocumentStatus.FAILED, error_message=message)
                else:
                    job.status = JobStatus.QUEUED
                    job.available_at = now
                    jobs.set_document_status(job.document_id, status=DocumentStatus.PENDING, error_message=message)
            session.commit()
        if stale:
            logger.warning("Requeued or failed %d stale job(s)", len(stale))
        return len(stale)

    # --- main loop --------------------------------------------------------------

    def run_forever(self, stop: threading.Event) -> None:
        logger.info("Ingestion worker started")
        last_reap = 0.0
        while not stop.is_set():
            try:
                if self.clock().timestamp() - last_reap > 60:
                    self.requeue_stale_jobs()
                    last_reap = self.clock().timestamp()
                worked = self.process_next_job()
            except Exception:
                logger.exception("Worker loop error; backing off")
                worked = False
            if not worked:
                stop.wait(self.settings.worker_poll_interval_seconds)
        logger.info("Ingestion worker stopped")
