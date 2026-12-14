import logging
import sys


def configure_logging(level: str = "INFO") -> None:
    """Plain, single-line log format suitable for containers."""
    root = logging.getLogger()
    if getattr(root, "_studypal_configured", False):
        root.setLevel(level)
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S%z"))
    root.handlers = [handler]
    root.setLevel(level)
    root._studypal_configured = True  # type: ignore[attr-defined]
