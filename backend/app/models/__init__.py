"""Import every model so Base.metadata is complete (Alembic autogenerate relies on this)."""

from app.models.conversation import Conversation, Message, MessageRole, conversation_documents
from app.models.document import Chunk, Document, DocumentStatus, IngestionJob, JobStatus
from app.models.user import User

__all__ = [
    "Chunk",
    "Conversation",
    "Document",
    "DocumentStatus",
    "IngestionJob",
    "JobStatus",
    "Message",
    "MessageRole",
    "User",
    "conversation_documents",
]
