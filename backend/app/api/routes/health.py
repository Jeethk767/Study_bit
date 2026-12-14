import logging

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text

router = APIRouter(prefix="/health", tags=["health"])
logger = logging.getLogger(__name__)


@router.get("")
def liveness() -> dict[str, str]:
    """The process is up. Checks nothing else."""
    return {"status": "ok"}


@router.get("/ready")
def readiness(request: Request) -> JSONResponse:
    """Database, file storage and vector store are all usable."""
    state = request.app.state
    checks: dict[str, str] = {}

    try:
        with state.session_factory() as session:
            session.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as exc:
        logger.warning("Readiness: database check failed: %s", exc)
        checks["database"] = "unavailable"

    for name, probe in (("storage", state.storage.check_writable), ("vector_store", state.vector_store.check_ready)):
        try:
            probe()
            checks[name] = "ok"
        except Exception as exc:
            logger.warning("Readiness: %s check failed: %s", name, exc)
            checks[name] = "unavailable"

    ready = all(v == "ok" for v in checks.values())
    return JSONResponse(
        status_code=200 if ready else 503, content={"status": "ok" if ready else "unavailable", "checks": checks}
    )
