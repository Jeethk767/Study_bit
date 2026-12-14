"""Run the ingestion worker:  python -m app.worker"""

import signal
import threading

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.db.session import create_db_engine, create_session_factory
from app.services.ingestion.pipeline import PlaceholderIngestionPipeline
from app.storage import LocalFileStorage
from app.worker.runner import IngestionWorker


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    engine = create_db_engine(settings)
    storage = LocalFileStorage(settings.storage_dir)
    storage.ensure_dirs()
    worker = IngestionWorker(create_session_factory(engine), storage, PlaceholderIngestionPipeline(), settings)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())  # finish the current job, then exit
    try:
        worker.run_forever(stop)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
