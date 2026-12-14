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
from app.services.ingestion.pipeline import PlaceholderIngestionPipeline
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


class RecordingVectorStore:
    """Stands in for Chroma: records deletions and can be told to fail."""

    def __init__(self) -> None:
        self.deleted: list[uuid.UUID] = []
        self.fail = False

    def delete_document(self, document_id: uuid.UUID) -> None:
        from app.vectorstore import VectorStoreError

        if self.fail:
            raise VectorStoreError("chroma unreachable")
        self.deleted.append(document_id)

    def check_ready(self) -> None:
        return None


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
def vector_store() -> RecordingVectorStore:
    return RecordingVectorStore()


@pytest.fixture
def storage(tmp_path: Path) -> LocalFileStorage:
    """A fresh upload directory per test."""
    return LocalFileStorage(tmp_path / "uploads")


@pytest.fixture
def client(
    settings: Settings, engine: Engine, storage: LocalFileStorage, vector_store: RecordingVectorStore
) -> Iterator[TestClient]:
    app = create_app(settings, storage=storage, vector_store=vector_store)
    with TestClient(app) as c:
        yield c


@pytest.fixture
def session_factory(engine: Engine):
    return create_session_factory(engine)


@pytest.fixture
def worker(session_factory, storage: LocalFileStorage, settings: Settings) -> IngestionWorker:
    return IngestionWorker(session_factory, storage, PlaceholderIngestionPipeline(), settings)


@pytest.fixture
def alice(client: TestClient) -> dict[str, str]:
    return user_headers(client, "alice@example.com")


@pytest.fixture
def bob(client: TestClient) -> dict[str, str]:
    return user_headers(client, "bob@example.com")
