"""Run the ingestion worker:  python -m app.worker"""

import logging
import signal
import threading

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.services.ingestion.chunker import TokenChunker
from app.services.ingestion.embedder import build_embedder
from app.services.ingestion.parser import PyMuPdfParser
from app.services.ingestion.pipeline import DocumentIngestionPipeline
from app.storage import LocalFileStorage
from app.vectorstore import build_vector_store
from app.worker.runner import IngestionWorker

logger = logging.getLogger("app.worker")


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings)
    storage = LocalFileStorage(settings.storage_dir)
    storage.ensure_dirs()
    embedder = build_embedder(settings)
    chunker = TokenChunker(
        embedder.count_tokens, chunk_size=settings.chunk_size_tokens, overlap=settings.chunk_overlap_tokens
    )
    pipeline = DocumentIngestionPipeline(PyMuPdfParser(), chunker, embedder, build_vector_store(settings))
    # Load the model now rather than on the first document, so problems show up at startup.
    logger.info("Embedding model %s ready (max %d tokens per chunk)", embedder.model_name, embedder.max_tokens)
    worker = IngestionWorker(create_session_factory(engine), storage, pipeline, settings)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())  # finish the current job, then exit
    try:
        worker.run_forever(stop)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
