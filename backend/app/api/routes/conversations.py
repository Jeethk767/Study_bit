import uuid
from typing import Annotated

from fastapi import APIRouter, Query, Response, status

from app.api.deps import ConversationServiceDep, CurrentUser
from app.schemas.common import ErrorResponse, Page
from app.schemas.conversation import ConversationCreate, ConversationRead

router = APIRouter(prefix="/conversations", tags=["conversations"], responses={401: {"model": ErrorResponse}})


@router.get("", response_model=Page[ConversationRead])
def list_conversations(
    user: CurrentUser,
    service: ConversationServiceDep,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> Page[ConversationRead]:
    """Most recently active first."""
    items, total = service.list_conversations(user, limit=limit, offset=offset)
    return Page(items=[ConversationRead.from_model(c) for c in items], total=total, limit=limit, offset=offset)


@router.post(
    "",
    response_model=ConversationRead,
    status_code=status.HTTP_201_CREATED,
    responses={404: {"model": ErrorResponse, "description": "A document_id isn't one of yours"}},
)
def create_conversation(
    payload: ConversationCreate, user: CurrentUser, service: ConversationServiceDep
) -> ConversationRead:
    conversation = service.create(user, title=payload.title, document_ids=payload.document_ids)
    return ConversationRead.from_model(conversation)


@router.delete(
    "/{conversation_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    responses={404: {"model": ErrorResponse}},
)
def delete_conversation(conversation_id: uuid.UUID, user: CurrentUser, service: ConversationServiceDep) -> Response:
    service.delete(user, conversation_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
