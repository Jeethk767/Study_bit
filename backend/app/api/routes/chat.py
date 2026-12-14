import uuid
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ChatServiceDep, ConversationServiceDep, CurrentUser
from app.schemas.common import ErrorResponse
from app.schemas.conversation import ChatHistory, ChatRequest, ChatResponse, ConversationRead, MessageRead

router = APIRouter(prefix="/chat", tags=["chat"], responses={401: {"model": ErrorResponse}})


@router.post(
    "",
    response_model=ChatResponse,
    responses={
        404: {"model": ErrorResponse, "description": "Conversation or document not found"},
        503: {"model": ErrorResponse, "description": "Answer generation unavailable"},
    },
)
def send_message(payload: ChatRequest, user: CurrentUser, service: ChatServiceDep) -> ChatResponse:
    """Ask a question. Without `conversation_id` a new conversation is started (scoped to
    `document_ids`, titled from the question); with it, the question continues that conversation."""
    turn = service.send(user, payload)
    return ChatResponse(
        conversation=ConversationRead.from_model(turn.conversation),
        user_message=MessageRead.model_validate(turn.user_message),
        assistant_message=MessageRead.model_validate(turn.assistant_message),
    )


@router.get("/history/{conversation_id}", response_model=ChatHistory, responses={404: {"model": ErrorResponse}})
def chat_history(
    conversation_id: uuid.UUID,
    user: CurrentUser,
    service: ConversationServiceDep,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> ChatHistory:
    """Messages oldest first."""
    conversation, messages, total = service.history(user, conversation_id, limit=limit, offset=offset)
    return ChatHistory(
        conversation=ConversationRead.from_model(conversation),
        messages=[MessageRead.model_validate(m) for m in messages],
        total=total,
        limit=limit,
        offset=offset,
    )
