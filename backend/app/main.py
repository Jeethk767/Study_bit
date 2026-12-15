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
from app.services.ingestion.embedder import Embedder, build_embedder
from app.services.retrieval.bm25 import BM25Index
from app.services.retrieval.reranker import Reranker, build_reranker
from app.services.retrieval.retriever import RetrievalConfig
from app.storage import FileStorage, LocalFileStorage
from app.vectorstore import VectorStore, build_vector_store

_DEFAULT = object()  # distinguishes "not given" from an explicit reranker=None


def create_app(
    settings: Settings | None = None,
    *,
    storage: FileStorage | None = None,
    vector_store: VectorStore | None = None,
    answer_service: AnswerService | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None | object = _DEFAULT,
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
    # Models load lazily on the first search, so the API starts quickly.
    app.state.embedder = embedder or build_embedder(settings)
    app.state.reranker = build_reranker(settings) if reranker is _DEFAULT else reranker
    app.state.bm25_index = BM25Index(max_cached_documents=settings.bm25_cache_documents)
    app.state.retrieval_config = RetrievalConfig(
        candidates=settings.retrieval_candidates,
        rerank_candidates=settings.rerank_candidates,
        rrf_k=settings.rrf_k,
        mmr_lambda=settings.mmr_lambda,
    )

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
