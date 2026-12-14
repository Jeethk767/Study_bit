import uuid
from datetime import datetime
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.models.conversation import Conversation, MessageRole

Title = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
MessageText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)]
DocumentIds = Annotated[list[uuid.UUID], Field(max_length=50)]


class ConversationCreate(BaseModel):
    title: Title | None = None
    document_ids: DocumentIds = Field(default_factory=list, description="Documents this conversation is about")


class ConversationRead(BaseModel):
    id: uuid.UUID
    title: str
    document_ids: list[uuid.UUID]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_model(cls, conversation: Conversation) -> "ConversationRead":
        return cls(
            id=conversation.id,
            title=conversation.title,
            document_ids=[doc.id for doc in conversation.documents],
            created_at=conversation.created_at,
            updated_at=conversation.updated_at,
        )


class MessageRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    role: MessageRole
    content: str
    created_at: datetime


class ChatRequest(BaseModel):
    message: MessageText
    conversation_id: uuid.UUID | None = Field(None, description="Continue this conversation. Omit to start a new one.")
    document_ids: DocumentIds | None = Field(
        None, description="Documents for a new conversation. Only allowed when conversation_id is omitted."
    )


class ChatResponse(BaseModel):
    conversation: ConversationRead
    user_message: MessageRead
    assistant_message: MessageRead


class ChatHistory(BaseModel):
    conversation: ConversationRead
    messages: list[MessageRead]
    total: int
    limit: int
    offset: int
