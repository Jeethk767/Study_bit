import uuid
from typing import Annotated

from fastapi import APIRouter, Query

from app.api.deps import ChatServiceDep, ConversationServiceDep, CurrentUser, VideoServiceDep
from app.schemas.common import ErrorResponse
from app.schemas.conversation import (
    ChatHistory,
    ChatRequest,
    ChatResponse,
    ConversationRead,
    MessageRead,
    VideoRead,
    VideoSuggestions,
)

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
    """Ask a question about your documents.

    Without `conversation_id` a new conversation is started (titled from the question, and
    limited to `document_ids` if given, otherwise covering all your documents); with it, the
    question continues that conversation, and follow-ups like "why is that?" are understood.

    The answer cites its sources as [1], [2]… listed in `assistant_message.citations` with
    their pages. When your documents don't contain the answer, `status` is
    `insufficient_context` and the reply says so instead of guessing."""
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


@router.get(
    "/messages/{message_id}/videos",
    response_model=VideoSuggestions,
    responses={404: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def message_videos(message_id: uuid.UUID, user: CurrentUser, service: VideoServiceDep) -> VideoSuggestions:
    """YouTube videos related to an answer (optional plugin; `enabled` is false when it's off).
    Fetched on first request and stored, so repeat requests don't use API quota."""
    videos = service.videos_for(user, message_id)
    return VideoSuggestions(enabled=service.enabled, videos=[VideoRead.model_validate(v) for v in videos])
