import enum
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from sqlalchemy import CheckConstraint, Column, DateTime, ForeignKey, Index, String, Table, Text, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base, TimestampMixin, UUIDPrimaryKeyMixin, string_enum

if TYPE_CHECKING:
    from app.models.document import Chunk, Document
    from app.models.user import User


class MessageRole(enum.StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class AnswerStatus(enum.StrEnum):
    ANSWERED = "answered"
    INSUFFICIENT_CONTEXT = "insufficient_context"  # the documents don't contain the answer


# Which documents a conversation is about. Deleting either side removes the link.
conversation_documents = Table(
    "conversation_documents",
    Base.metadata,
    Column("conversation_id", ForeignKey("conversations.id", ondelete="CASCADE"), primary_key=True),
    Column("document_id", ForeignKey("documents.id", ondelete="CASCADE"), primary_key=True, index=True),
    Column("added_at", DateTime(timezone=True), server_default=func.now(), nullable=False),
)


class Conversation(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    __tablename__ = "conversations"
    __table_args__ = (Index("ix_conversations_owner_id_updated_at", "owner_id", "updated_at"),)

    owner_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    title: Mapped[str] = mapped_column(String(200))

    owner: Mapped["User"] = relationship(back_populates="conversations")
    documents: Mapped[list["Document"]] = relationship(secondary=conversation_documents, order_by="Document.created_at")
    messages: Mapped[list["Message"]] = relationship(
        back_populates="conversation",
        cascade="all, delete-orphan",
        passive_deletes=True,
        order_by="Message.created_at",
    )


class Message(UUIDPrimaryKeyMixin, Base):
    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("char_length(content) > 0", name="content_not_empty"),
        Index("ix_messages_conversation_id_created_at", "conversation_id", "created_at"),
    )

    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id", ondelete="CASCADE"))
    role: Mapped[MessageRole] = mapped_column(string_enum(MessageRole, "message_role"))
    content: Mapped[str] = mapped_column(Text)
    # clock_timestamp(), not now(): now() is fixed per transaction, so a question and its
    # answer saved together would tie and lose their order.
    created_at: Mapped[datetime] = mapped_column(server_default=func.clock_timestamp())

    # --- set on assistant messages only -------------------------------------------
    status: Mapped[AnswerStatus | None] = mapped_column(string_enum(AnswerStatus, "answer_status"))
    # The follow-up question rewritten to stand alone, as it was searched.
    rewritten_query: Mapped[str | None] = mapped_column(Text)
    model: Mapped[str | None] = mapped_column(String(100))
    latency_ms: Mapped[int | None]
    prompt_tokens: Mapped[int | None]
    completion_tokens: Mapped[int | None]
    # What retrieval returned (strategy, candidates with ranks and scores, timings): for
    # debugging an answer and for the evaluation phase.
    retrieval_trace: Mapped[dict | None] = mapped_column(JSONB)

    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    citations: Mapped[list["Citation"]] = relationship(
        back_populates="message", cascade="all, delete-orphan", passive_deletes=True, order_by="Citation.marker"
    )
    videos: Mapped[list["MessageVideo"]] = relationship(
        back_populates="message", cascade="all, delete-orphan", passive_deletes=True, order_by="MessageVideo.rank"
    )


class Citation(UUIDPrimaryKeyMixin, Base):
    """A source an answer cites as [marker].

    The document title and pages are copied here on purpose: if the document is later deleted,
    the chunk and document links become NULL but the conversation history still shows what was
    cited. That is the one deliberate duplication of document data.
    """

    __tablename__ = "citations"
    __table_args__ = (
        UniqueConstraint("message_id", "marker"),
        CheckConstraint("marker >= 1", name="marker_positive"),
        CheckConstraint("page_start >= 1 AND page_end >= page_start", name="page_range_valid"),
    )

    message_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"))
    marker: Mapped[int]
    chunk_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("chunks.id", ondelete="SET NULL"), index=True)
    document_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("documents.id", ondelete="SET NULL"), index=True)
    document_title: Mapped[str] = mapped_column(String(255))
    page_start: Mapped[int]
    page_end: Mapped[int]
    score: Mapped[float | None]

    message: Mapped[Message] = relationship(back_populates="citations")
    chunk: Mapped["Chunk | None"] = relationship()

    @property
    def text(self) -> str | None:
        """The cited passage, while its document still exists."""
        return self.chunk.text if self.chunk is not None else None


class MessageVideo(UUIDPrimaryKeyMixin, Base):
    """YouTube videos suggested for an answer (optional plugin). Stored so each answer's
    suggestions are fetched once, which also saves API quota."""

    __tablename__ = "message_videos"
    __table_args__ = (UniqueConstraint("message_id", "rank"), CheckConstraint("rank >= 1", name="rank_positive"))

    message_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("messages.id", ondelete="CASCADE"))
    rank: Mapped[int]
    video_id: Mapped[str] = mapped_column(String(32))
    title: Mapped[str] = mapped_column(String(300))
    channel: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())

    message: Mapped[Message] = relationship(back_populates="videos")

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video_id}"
