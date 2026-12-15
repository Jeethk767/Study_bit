"""Application configuration, read from environment variables (and an optional .env file).

Nothing secret has a default: DATABASE_URL and JWT_SECRET_KEY must be provided.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_DIR.parent

_PLACEHOLDER_SECRETS = {"change-me", "changeme", "secret", "your-secret-key"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        # One .env at the repository root serves both `docker compose` and local runs.
        env_file=REPO_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "StudyPal API"
    environment: Literal["development", "test", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Database -------------------------------------------------------------
    database_url: SecretStr = Field(
        ..., description="SQLAlchemy URL, e.g. postgresql+psycopg://user:pass@localhost:5432/studypal"
    )
    database_echo: bool = False
    database_pool_size: int = Field(5, ge=1, le=50)

    # --- Auth -----------------------------------------------------------------
    jwt_secret_key: SecretStr
    jwt_algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = Field(60, ge=1, le=60 * 24 * 7)

    # --- Uploads --------------------------------------------------------------
    storage_dir: Path = BACKEND_DIR / "var" / "uploads"
    max_upload_size_mb: int = Field(25, ge=1, le=500)
    max_pdf_pages: int = Field(2000, ge=1)

    # --- Vector store ---------------------------------------------------------
    vector_store_backend: Literal["chroma", "none"] = "chroma"
    chroma_host: str = "localhost"
    chroma_port: int = 8001  # 8001 locally so it doesn't clash with the API on 8000
    chroma_collection_prefix: str = "studypal"

    # --- Embeddings and chunking ---------------------------------------------
    # "hashing" is for tests/offline development only: no model download, no real meaning.
    embedding_provider: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "sentence-transformers/all-mpnet-base-v2"
    embedding_device: str = "cpu"
    embedding_batch_size: int = Field(32, ge=1, le=512)
    chunk_size_tokens: int = Field(300, ge=32, le=8192)
    chunk_overlap_tokens: int = Field(50, ge=0)

    # --- Retrieval ---------------------------------------------------------------
    retrieval_strategy: Literal["dense", "dense_mmr", "bm25", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    retrieval_candidates: int = Field(30, ge=1, le=200)  # from each of dense and BM25
    rerank_candidates: int = Field(20, ge=1, le=100)
    rrf_k: int = Field(60, ge=1)
    mmr_lambda: float = Field(0.5, ge=0, le=1)
    # "term-overlap" is for tests/offline development only; "none" disables reranking.
    reranker_provider: Literal["cross-encoder", "term-overlap", "none"] = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # "onnx" runs the reranker with ONNX Runtime instead of PyTorch (same model, same scores).
    reranker_backend: Literal["torch", "onnx"] = "torch"
    bm25_cache_documents: int = Field(256, ge=1)

    # --- Answers (Groq) ----------------------------------------------------------
    # "extractive" is a stand-in for tests/offline development only (no network, no real model).
    llm_provider: Literal["groq", "extractive"] = "groq"
    groq_api_key: SecretStr | None = None
    llm_model: str = "openai/gpt-oss-120b"
    llm_rewrite_model: str | None = None  # defaults to llm_model
    llm_temperature: float = Field(0.0, ge=0, le=2)
    llm_max_tokens: int = Field(1500, ge=64, le=32768)
    llm_timeout_seconds: float = Field(60, gt=0)
    llm_max_retries: int = Field(2, ge=0, le=10)
    answer_top_k: int = Field(5, ge=1, le=20)  # passages given to the model
    # Minimum cross-encoder score (0–1) of the best passage before the model is asked at all.
    # 0.005 chosen by the evaluation (eval/README.md): 0.05 wrongly refused 12% of answerable questions.
    answer_min_relevance: float = Field(0.005, ge=0, le=1)
    answer_history_messages: int = Field(6, ge=0, le=50)

    # --- YouTube suggestions (optional plugin) -------------------------------------
    youtube_enabled: bool = False
    youtube_api_key: SecretStr | None = None
    youtube_max_results: int = Field(3, ge=1, le=10)

    # --- Ingestion worker -----------------------------------------------------
    worker_poll_interval_seconds: float = Field(2.0, gt=0)
    ingestion_max_attempts: int = Field(3, ge=1, le=10)
    ingestion_retry_base_seconds: int = Field(30, ge=0)
    ingestion_job_timeout_seconds: int = Field(900, ge=30)

    @field_validator("database_url")
    @classmethod
    def _require_postgres(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value().startswith("postgresql"):
            raise ValueError("DATABASE_URL must be a PostgreSQL URL (postgresql+psycopg://...)")
        return value

    @field_validator("jwt_secret_key")
    @classmethod
    def _strong_secret(cls, value: SecretStr) -> SecretStr:
        secret = value.get_secret_value()
        if secret.lower() in _PLACEHOLDER_SECRETS or len(secret) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be at least 32 characters; generate one with "
                'python -c "import secrets; print(secrets.token_urlsafe(48))"'
            )
        return value

    @property
    def embedding_model_label(self) -> str:
        """The name recorded with each document and used to pick the Chroma collection."""
        return "hashing-256" if self.embedding_provider == "hashing" else self.embedding_model

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment
