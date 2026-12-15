import uuid
from datetime import UTC, datetime

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.models import Citation, Conversation, Message


class ConversationRepository:
    def __init__(self, session: Session):
        self.session = session

    def get_for_owner(self, conversation_id: uuid.UUID, owner_id: uuid.UUID) -> Conversation | None:
        return self.session.scalar(
            select(Conversation)
            .where(Conversation.id == conversation_id, Conversation.owner_id == owner_id)
            .options(selectinload(Conversation.documents))
        )

    def list_for_owner(self, owner_id: uuid.UUID, *, limit: int, offset: int) -> tuple[list[Conversation], int]:
        total = (
            self.session.scalar(select(func.count()).select_from(Conversation).where(Conversation.owner_id == owner_id))
            or 0
        )
        items = self.session.scalars(
            select(Conversation)
            .where(Conversation.owner_id == owner_id)
            .options(selectinload(Conversation.documents))
            .order_by(Conversation.updated_at.desc(), Conversation.id)
            .limit(limit)
            .offset(offset)
        )
        return list(items), total

    def add(self, conversation: Conversation) -> Conversation:
        self.session.add(conversation)
        return conversation

    def delete(self, conversation: Conversation) -> None:
        self.session.delete(conversation)

    def touch(self, conversation: Conversation) -> None:
        conversation.updated_at = datetime.now(UTC)


class MessageRepository:
    def __init__(self, session: Session):
        self.session = session

    def add(self, message: Message) -> Message:
        self.session.add(message)
        self.session.flush()  # assigns created_at in order: question before answer
        self.session.refresh(message, ["created_at"])
        return message

    def list_for_conversation(
        self, conversation_id: uuid.UUID, *, limit: int, offset: int
    ) -> tuple[list[Message], int]:
        total = (
            self.session.scalar(
                select(func.count()).select_from(Message).where(Message.conversation_id == conversation_id)
            )
            or 0
        )
        items = self.session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .options(selectinload(Message.citations).selectinload(Citation.chunk))
            .order_by(Message.created_at, Message.id)
            .limit(limit)
            .offset(offset)
        )
        return list(items), total

    def recent(self, conversation_id: uuid.UUID, count: int) -> list[Message]:
        """The last `count` messages, oldest first: the history an answer generator sees."""
        rows = self.session.scalars(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.desc(), Message.id)
            .limit(count)
        )
        return list(reversed(list(rows)))
