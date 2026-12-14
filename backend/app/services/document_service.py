import logging
import re
import unicodedata
import uuid
from datetime import UTC, datetime

from fastapi import UploadFile
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    PayloadTooLargeError,
    ServiceUnavailableError,
    UnsupportedMediaTypeError,
)
from app.models import Chunk, Document, DocumentStatus, IngestionJob, User
from app.repositories import DocumentRepository, IngestionJobRepository
from app.services.pdf_inspection import check_pdf_signature, count_pdf_pages
from app.storage import FileStorage, FileTooLargeError, StagedFile
from app.vectorstore import VectorStore, VectorStoreError

logger = logging.getLogger(__name__)

# Browsers and HTTP clients label PDFs inconsistently; the file signature is what's trusted.
ACCEPTED_CONTENT_TYPES = {"application/pdf", "application/x-pdf", "application/octet-stream", ""}


def clean_filename(raw: str | None) -> str:
    """A display-safe filename: no directories, no control characters, at most 255 characters."""
    name = (raw or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = unicodedata.normalize("NFC", name)
    name = "".join(ch for ch in name if unicodedata.category(ch)[0] != "C").strip()
    if len(name) > 255:
        stem, dot, ext = name.rpartition(".")
        name = (stem[: 255 - len(ext) - 1] + dot + ext) if dot else name[:255]
    return name


def title_from_filename(filename: str) -> str:
    stem = filename[:-4] if filename.lower().endswith(".pdf") else filename
    stem = re.sub(r"[_]+", " ", stem).strip()
    return stem[:255] or "Untitled document"


class DocumentService:
    def __init__(self, session: Session, storage: FileStorage, vector_store: VectorStore, settings: Settings):
        self.session = session
        self.storage = storage
        self.vector_store = vector_store
        self.settings = settings
        self.documents = DocumentRepository(session)
        self.jobs = IngestionJobRepository(session)

    # --- upload ---------------------------------------------------------------

    def upload(self, owner: User, upload: UploadFile, title: str | None) -> Document:
        filename = clean_filename(upload.filename)
        if not filename:
            raise InvalidInputError("The uploaded file has no name")
        if not filename.lower().endswith(".pdf"):
            raise UnsupportedMediaTypeError("Only PDF files (.pdf) can be uploaded")
        content_type = (upload.content_type or "").split(";")[0].strip().lower()
        if content_type not in ACCEPTED_CONTENT_TYPES:
            raise UnsupportedMediaTypeError(f"Unsupported content type {content_type!r}; upload a PDF")

        try:
            staged = self.storage.stage(upload.file, self.settings.max_upload_size_bytes)
        except FileTooLargeError as exc:
            raise PayloadTooLargeError(f"The file exceeds the {self.settings.max_upload_size_mb} MB limit") from exc

        try:
            return self._accept(owner, staged, filename, title)
        finally:
            self.storage.discard(staged)  # no-op once committed

    def _accept(self, owner: User, staged: StagedFile, filename: str, title: str | None) -> Document:
        if staged.size == 0:
            raise InvalidInputError("The file is empty")
        check_pdf_signature(staged.head)
        page_count = count_pdf_pages(staged.path, self.settings.max_pdf_pages)

        existing = self.documents.get_by_sha256(owner.id, staged.sha256)
        if existing:
            raise ConflictError("You have already uploaded this file", details={"document_id": str(existing.id)})

        document_id = uuid.uuid4()
        storage_key = f"{owner.id}/{document_id}.pdf"
        document = Document(
            id=document_id,
            owner_id=owner.id,
            title=(title.strip()[:255] if title and title.strip() else title_from_filename(filename)),
            original_filename=filename,
            storage_key=storage_key,
            content_type="application/pdf",
            size_bytes=staged.size,
            sha256=staged.sha256,
            page_count=page_count,
            status=DocumentStatus.PENDING,
        )
        self.documents.add(document)
        # Queue ingestion in the same transaction: a document row never exists without its job.
        self.jobs.add(
            IngestionJob(
                document_id=document_id,
                max_attempts=self.settings.ingestion_max_attempts,
                available_at=datetime.now(UTC),
            )
        )
        try:
            self.session.flush()
        except IntegrityError as exc:  # concurrent upload of the same file
            self.session.rollback()
            raise ConflictError("You have already uploaded this file") from exc

        self.storage.commit(staged, storage_key)
        try:
            self.session.commit()
        except Exception:
            self.session.rollback()
            self.storage.delete(storage_key)
            raise
        logger.info(
            "Document %s uploaded by user %s (%d bytes, %d pages)", document_id, owner.id, staged.size, page_count
        )
        return document

    # --- read -----------------------------------------------------------------

    def get(self, owner: User, document_id: uuid.UUID) -> Document:
        document = self.documents.get_for_owner(document_id, owner.id)
        if document is None:
            # 404 rather than 403 for other users' documents: don't reveal that the ID exists.
            raise NotFoundError("Document not found")
        return document

    def list_documents(
        self, owner: User, *, status: DocumentStatus | None, limit: int, offset: int
    ) -> tuple[list[Document], int]:
        return self.documents.list_for_owner(owner.id, status=status, limit=limit, offset=offset)

    def chunk_counts(self, documents: list[Document]) -> dict[uuid.UUID, int]:
        return self.documents.chunk_counts([d.id for d in documents])

    def list_chunks(self, owner: User, document_id: uuid.UUID, *, limit: int, offset: int) -> tuple[list[Chunk], int]:
        document = self.get(owner, document_id)
        return self.documents.list_chunks(document.id, limit=limit, offset=offset)

    # --- delete ---------------------------------------------------------------

    def delete(self, owner: User, document_id: uuid.UUID) -> None:
        document = self.get(owner, document_id)
        storage_key = document.storage_key

        # 1. Vectors first. If this fails nothing else has changed, so the request can simply be retried.
        try:
            self.vector_store.delete_document(document.id)
        except VectorStoreError as exc:
            logger.warning("Vector deletion failed for document %s: %s", document.id, exc)
            raise ServiceUnavailableError("The document couldn't be deleted right now; try again shortly") from exc

        # 2. Database row; chunks, jobs and conversation links go with it (ON DELETE CASCADE).
        self.documents.delete(document)
        self.session.commit()

        # 3. The file last: a leftover file is harmless, a row pointing at a missing file is not.
        try:
            self.storage.delete(storage_key)
        except OSError:
            logger.exception("Couldn't remove stored file %s; it is now orphaned", storage_key)
        logger.info("Document %s deleted by user %s", document_id, owner.id)
