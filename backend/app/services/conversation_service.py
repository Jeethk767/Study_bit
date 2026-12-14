import uuid
from collections.abc import Sequence

from sqlalchemy.orm import Session

from app.core.errors import NotFoundError
from app.models import Conversation, Document, Message, User
from app.repositories import ConversationRepository, DocumentRepository, MessageRepository

DEFAULT_TITLE = "New conversation"


class ConversationService:
    def __init__(self, session: Session):
        self.session = session
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)
        self.documents = DocumentRepository(session)

    def resolve_documents(self, owner: User, document_ids: Sequence[uuid.UUID]) -> list[Document]:
        """Load the requested documents, all of which must belong to the owner."""
        unique_ids = list(dict.fromkeys(document_ids))
        found = self.documents.get_many_for_owner(unique_ids, owner.id)
        missing = set(unique_ids) - {doc.id for doc in found}
        if missing:
            # Same 404 whether the document doesn't exist or belongs to someone else.
            raise NotFoundError("Document not found", details={"document_ids": sorted(str(i) for i in missing)})
        by_id = {doc.id: doc for doc in found}
        return [by_id[i] for i in unique_ids]

    def create(
        self, owner: User, *, title: str | None, document_ids: Sequence[uuid.UUID], commit: bool = True
    ) -> Conversation:
        documents = self.resolve_documents(owner, document_ids)
        conversation = Conversation(owner_id=owner.id, title=title or DEFAULT_TITLE, documents=documents)
        self.conversations.add(conversation)
        self.session.flush()
        if commit:
            self.session.commit()
        return conversation

    def get(self, owner: User, conversation_id: uuid.UUID) -> Conversation:
        conversation = self.conversations.get_for_owner(conversation_id, owner.id)
        if conversation is None:
            raise NotFoundError("Conversation not found")
        return conversation

    def list_conversations(self, owner: User, *, limit: int, offset: int) -> tuple[list[Conversation], int]:
        return self.conversations.list_for_owner(owner.id, limit=limit, offset=offset)

    def delete(self, owner: User, conversation_id: uuid.UUID) -> None:
        conversation = self.get(owner, conversation_id)
        self.conversations.delete(conversation)  # messages and document links cascade in the database
        self.session.commit()

    def history(
        self, owner: User, conversation_id: uuid.UUID, *, limit: int, offset: int
    ) -> tuple[Conversation, list[Message], int]:
        conversation = self.get(owner, conversation_id)
        messages, total = self.messages.list_for_conversation(conversation.id, limit=limit, offset=offset)
        return conversation, messages, total
