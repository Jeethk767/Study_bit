"""Application factory. Run with:

uvicorn app.main:create_app --factory --host 0.0.0.0 --port 8000
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app import __version__
from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.errors import register_exception_handlers
from app.core.logging import configure_logging
from app.core.middleware import RequestContextMiddleware, UploadSizeLimitMiddleware
from app.db.session import create_db_engine, create_session_factory
from app.services.answer_service import AnswerService, PlaceholderAnswerService
from app.storage import FileStorage, LocalFileStorage
from app.vectorstore import VectorStore, build_vector_store


def create_app(
    settings: Settings | None = None,
    *,
    storage: FileStorage | None = None,
    vector_store: VectorStore | None = None,
    answer_service: AnswerService | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level)

    engine = create_db_engine(settings)
    if storage is None:
        local = LocalFileStorage(settings.storage_dir)
        local.ensure_dirs()
        storage = local

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        yield
        engine.dispose()

    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        lifespan=lifespan,
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = create_session_factory(engine)
    app.state.storage = storage
    app.state.vector_store = vector_store or build_vector_store(settings)
    app.state.answer_service = answer_service or PlaceholderAnswerService()

    register_exception_handlers(app)
    app.add_middleware(
        UploadSizeLimitMiddleware, path="/api/documents/upload", max_file_bytes=settings.max_upload_size_bytes
    )
    app.add_middleware(RequestContextMiddleware)
    app.include_router(api_router)

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse("/api/docs")

    return app
