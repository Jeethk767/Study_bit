import logging
import re
from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.core.errors import InvalidInputError, ServiceUnavailableError
from app.models import Citation, Conversation, Message, MessageRole, User
from app.repositories import ConversationRepository, DocumentRepository, MessageRepository
from app.schemas.conversation import ChatRequest
from app.services.answer_service import AnswerGenerationError, AnswerRequest, AnswerService
from app.services.conversation_service import ConversationService

logger = logging.getLogger(__name__)

HISTORY_TURNS = 10  # messages passed to the answer generator for context
TITLE_LENGTH = 80


def title_from_message(message: str) -> str:
    text = re.sub(r"\s+", " ", message).strip()
    return text if len(text) <= TITLE_LENGTH else text[: TITLE_LENGTH - 1].rstrip() + "…"


@dataclass
class ChatTurn:
    conversation: Conversation
    user_message: Message
    assistant_message: Message


class ChatService:
    def __init__(self, session: Session, answer_service: AnswerService):
        self.session = session
        self.answer_service = answer_service
        self.conversation_service = ConversationService(session)
        self.conversations = ConversationRepository(session)
        self.messages = MessageRepository(session)

    def send(self, owner: User, request: ChatRequest) -> ChatTurn:
        if request.conversation_id is not None:
            if request.document_ids is not None:
                raise InvalidInputError(
                    "document_ids can only be set when starting a new conversation (omit conversation_id)"
                )
            conversation = self.conversation_service.get(owner, request.conversation_id)
        else:
            conversation = self.conversation_service.create(
                owner,
                title=title_from_message(request.message),
                document_ids=request.document_ids or [],
                commit=False,
            )

        history = self.messages.recent(conversation.id, HISTORY_TURNS)
        # A conversation with no documents attached searches all of the user's documents.
        scope = list(conversation.documents) or DocumentRepository(self.session).list_completed_for_owner(owner.id)
        user_message = self.messages.add(
            Message(conversation_id=conversation.id, role=MessageRole.USER, content=request.message)
        )

        try:
            answer = self.answer_service.generate(
                AnswerRequest(owner_id=owner.id, question=request.message, history=history, documents=scope)
            )
        except AnswerGenerationError as exc:
            # All or nothing: don't keep a question without its answer.
            self.session.rollback()
            logger.warning("Answer generation failed for conversation %s: %s", conversation.id, exc)
            raise ServiceUnavailableError("The answer couldn't be generated right now; please try again") from exc

        assistant = Message(
            conversation_id=conversation.id,
            role=MessageRole.ASSISTANT,
            content=answer.content,
            status=answer.status,
            rewritten_query=answer.rewritten_query,
            model=answer.model,
            latency_ms=answer.latency_ms,
            prompt_tokens=answer.prompt_tokens,
            completion_tokens=answer.completion_tokens,
            retrieval_trace=answer.retrieval_trace,
            citations=[
                Citation(
                    marker=c.marker,
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    document_title=c.document_title,
                    page_start=c.page_start,
                    page_end=c.page_end,
                    score=c.score,
                )
                for c in answer.citations
            ],
        )
        assistant_message = self.messages.add(assistant)
        self.conversations.touch(conversation)
        self.session.commit()
        return ChatTurn(conversation=conversation, user_message=user_message, assistant_message=assistant_message)
