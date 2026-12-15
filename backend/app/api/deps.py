"""FastAPI dependencies: database session per request, current user, and services.

Shared resources (engine, storage, vector store, answer service) are created once in
create_app() and kept on app.state; tests replace them by passing their own to create_app().
"""

from collections.abc import Iterator
from typing import Annotated

from fastapi import Depends, Request
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.errors import AuthenticationError
from app.models import User
from app.services.answer_service import AnswerService, RagAnswerService
from app.services.auth_service import AuthService
from app.services.chat_service import ChatService
from app.services.conversation_service import ConversationService
from app.services.document_service import DocumentService
from app.services.retrieval.retriever import Retriever, Strategy
from app.services.search_service import SearchService
from app.services.video_service import VideoService
from app.storage import FileStorage
from app.vectorstore import VectorStore

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/auth/login", auto_error=False)


def get_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_db(request: Request) -> Iterator[Session]:
    session: Session = request.app.state.session_factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


SettingsDep = Annotated[Settings, Depends(get_settings)]
DbSession = Annotated[Session, Depends(get_db)]


def get_storage(request: Request) -> FileStorage:
    return request.app.state.storage


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_auth_service(db: DbSession, settings: SettingsDep) -> AuthService:
    return AuthService(db, settings)


AuthServiceDep = Annotated[AuthService, Depends(get_auth_service)]


def get_current_user(token: Annotated[str | None, Depends(oauth2_scheme)], auth_service: AuthServiceDep) -> User:
    if not token:
        raise AuthenticationError("Not authenticated")
    return auth_service.user_from_token(token)


CurrentUser = Annotated[User, Depends(get_current_user)]


def get_document_service(
    db: DbSession,
    settings: SettingsDep,
    storage: Annotated[FileStorage, Depends(get_storage)],
    vector_store: Annotated[VectorStore, Depends(get_vector_store)],
) -> DocumentService:
    return DocumentService(db, storage, vector_store, settings)


def get_conversation_service(db: DbSession) -> ConversationService:
    return ConversationService(db)


def get_retriever(request: Request, db: DbSession) -> Retriever:
    state = request.app.state
    return Retriever(db, state.embedder, state.vector_store, state.bm25_index, state.reranker, state.retrieval_config)


def get_search_service(
    db: DbSession, settings: SettingsDep, retriever: Annotated[Retriever, Depends(get_retriever)]
) -> SearchService:
    return SearchService(db, retriever, Strategy(settings.retrieval_strategy))


def get_answer_service(
    request: Request, settings: SettingsDep, retriever: Annotated[Retriever, Depends(get_retriever)]
) -> AnswerService:
    state = request.app.state
    if state.answer_service is not None:  # supplied explicitly (tests)
        return state.answer_service
    return RagAnswerService(retriever, state.chat_model, state.rewrite_model, settings)


def get_chat_service(
    db: DbSession, answer_service: Annotated[AnswerService, Depends(get_answer_service)]
) -> ChatService:
    return ChatService(db, answer_service)


def get_video_service(request: Request, db: DbSession, settings: SettingsDep) -> VideoService:
    return VideoService(db, request.app.state.video_provider, settings)


DocumentServiceDep = Annotated[DocumentService, Depends(get_document_service)]
VideoServiceDep = Annotated[VideoService, Depends(get_video_service)]
SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]
ConversationServiceDep = Annotated[ConversationService, Depends(get_conversation_service)]
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]
