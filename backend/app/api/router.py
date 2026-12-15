from fastapi import APIRouter

from app.api.routes import auth, chat, conversations, documents, health, search
from app.schemas.common import ErrorResponse

# Every route documents the error shape the API really returns for invalid input
# (FastAPI's default 422 schema shows {"detail": [...]}, which this API never sends).
api_router = APIRouter(
    prefix="/api",
    responses={422: {"model": ErrorResponse, "description": "Invalid request"}},
)
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(documents.router)
api_router.include_router(conversations.router)
api_router.include_router(search.router)
api_router.include_router(chat.router)
