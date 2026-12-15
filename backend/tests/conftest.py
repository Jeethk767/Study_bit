"""Tests run against a real PostgreSQL database (not SQLite), built by the Alembic migrations.

Set TEST_DATABASE_URL to point at an empty database you don't mind being wiped, e.g.
    postgresql+psycopg://studypal:studypal@localhost:5432/studypal_test
"""

import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Engine, text

from app.core.config import Settings
from app.db.session import create_db_engine, create_session_factory
from app.main import create_app
from app.services.ingestion.chunker import TokenChunker
from app.services.ingestion.embedder import HashingEmbedder
from app.services.ingestion.parser import PyMuPdfParser
from app.services.ingestion.pipeline import DocumentIngestionPipeline
from app.storage import LocalFileStorage
from app.worker.runner import IngestionWorker
from tests.helpers import user_headers

BACKEND_DIR = Path(__file__).resolve().parents[1]
TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://studypal:studypal@localhost:5432/studypal_test"
)
TABLES = "chunks, ingestion_jobs, messages, conversation_documents, conversations, documents, users"


def alembic_config(url: str) -> Config:
    cfg = Config(str(BACKEND_DIR / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    cfg.attributes["configure_logger"] = False
    return cfg


class InMemoryVectorStore:
    """Stands in for ChromaDB in fast tests: keeps vectors in a dict and can be told to fail."""

    def __init__(self) -> None:
        self.vectors: dict[uuid.UUID, tuple[uuid.UUID, uuid.UUID, list[float]]] = {}
        self.deleted: list[uuid.UUID] = []
        self.fail = False

    def _check(self) -> None:
        if self.fail:
            from app.vectorstore import VectorStoreError

            raise VectorStoreError("chroma unreachable")

    def upsert(self, records) -> None:
        self._check()
        for r in records:
            self.vectors[r.chunk_id] = (r.document_id, r.owner_id, r.embedding)

    def delete_document(self, document_id: uuid.UUID) -> None:
        self._check()
        self.deleted.append(document_id)
        self.vectors = {k: v for k, v in self.vectors.items() if v[0] != document_id}

    def count_document(self, document_id: uuid.UUID) -> int:
        return sum(1 for v in self.vectors.values() if v[0] == document_id)

    def query(self, embedding, *, owner_id, document_ids, limit, include_embeddings=False):
        from app.vectorstore import VectorHit

        self._check()
        allowed = set(document_ids)
        scored = [
            (cid, sum(a * b for a, b in zip(embedding, emb, strict=True)), emb)
            for cid, (doc, owner, emb) in self.vectors.items()
            if owner == owner_id and doc in allowed
        ]
        scored.sort(key=lambda x: x[1], reverse=True)
        return [VectorHit(cid, sim, emb if include_embeddings else None) for cid, sim, emb in scored[:limit]]

    def ids_for(self, document_id: uuid.UUID) -> set[uuid.UUID]:
        return {k for k, v in self.vectors.items() if v[0] == document_id}

    def check_ready(self) -> None:
        self._check()


@pytest.fixture(scope="session")
def settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return Settings(
        _env_file=None,  # ignore any developer .env
        database_url=TEST_DATABASE_URL,
        jwt_secret_key="test-secret-" + "x" * 40,
        environment="test",
        log_level="WARNING",
        storage_dir=tmp_path_factory.mktemp("uploads"),
        max_upload_size_mb=1,
        max_pdf_pages=50,
        ingestion_max_attempts=2,
        ingestion_retry_base_seconds=0,
        vector_store_backend="none",
        embedding_provider="hashing",
        chunk_size_tokens=120,
        chunk_overlap_tokens=20,
        reranker_provider="term-overlap",
        llm_provider="extractive",
    )


@pytest.fixture(scope="session")
def engine(settings: Settings) -> Iterator[Engine]:
    eng = create_db_engine(settings)
    with eng.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    command.upgrade(alembic_config(TEST_DATABASE_URL), "head")
    yield eng
    eng.dispose()


@pytest.fixture(autouse=True)
def clean_tables(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {TABLES} CASCADE"))


@pytest.fixture
def vector_store() -> InMemoryVectorStore:
    return InMemoryVectorStore()


@pytest.fixture
def storage(tmp_path: Path) -> LocalFileStorage:
    """A fresh upload directory per test."""
    return LocalFileStorage(tmp_path / "uploads")


@pytest.fixture
def client(
    settings: Settings, engine: Engine, storage: LocalFileStorage, vector_store: InMemoryVectorStore
) -> Iterator[TestClient]:
    app = create_app(settings, storage=storage, vector_store=vector_store)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def session_factory(engine: Engine):
    return create_session_factory(engine)


def make_pipeline(settings: Settings, vector_store) -> DocumentIngestionPipeline:
    embedder = HashingEmbedder()
    chunker = TokenChunker(
        embedder.count_tokens, chunk_size=settings.chunk_size_tokens, overlap=settings.chunk_overlap_tokens
    )
    return DocumentIngestionPipeline(PyMuPdfParser(), chunker, embedder, vector_store)


@pytest.fixture
def pipeline(settings: Settings, vector_store: InMemoryVectorStore) -> DocumentIngestionPipeline:
    return make_pipeline(settings, vector_store)


@pytest.fixture
def worker(session_factory, storage: LocalFileStorage, settings: Settings, pipeline) -> IngestionWorker:
    return IngestionWorker(session_factory, storage, pipeline, settings)


@pytest.fixture
def alice(client: TestClient) -> dict[str, str]:
    return user_headers(client, "alice@example.com")


@pytest.fixture
def bob(client: TestClient) -> dict[str, str]:
    return user_headers(client, "bob@example.com")
