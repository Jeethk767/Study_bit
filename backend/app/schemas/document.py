import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.models.document import Document, DocumentStatus


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    original_filename: str
    content_type: str
    size_bytes: int
    page_count: int | None
    status: DocumentStatus
    error_message: str | None
    created_at: datetime
    updated_at: datetime
    processed_at: datetime | None
    chunk_count: int = 0
    pages_without_text: int | None = None
    embedding_model: str | None = None

    @classmethod
    def from_model(cls, document: Document, chunk_count: int = 0) -> "DocumentRead":
        return cls.model_validate(document).model_copy(update={"chunk_count": chunk_count})


class ChunkRead(BaseModel):
    """A passage of a document as stored for search: its text and the pages it came from."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    ordinal: int
    text: str
    page_start: int
    page_end: int
    token_count: int | None
