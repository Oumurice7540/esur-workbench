"""Privacy-safe rotating local logging for the ESUR Electron Python bridge."""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import traceback


def setup_backend_logger(log_dir: Path) -> logging.Logger:
    """Attach a bounded rotating file logger under the local workspace."""
    logger = logging.getLogger("esur.backend")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = (log_dir / "backend.log").resolve()
        for existing in logger.handlers:
            if isinstance(existing, RotatingFileHandler) and Path(existing.baseFilename).resolve() == log_path:
                return logger
        for existing in list(logger.handlers):
            logger.removeHandler(existing)
            try:
                existing.close()
            except OSError:
                pass
        handler = RotatingFileHandler(
            str(log_path), maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    except OSError:
        if not logger.handlers:
            logger.addHandler(logging.NullHandler())
    return logger


def log_unhandled_command_error(logger: logging.Logger, method: str, exc: BaseException) -> None:
    """Record exception type and stack locations without writing raw user/patient payload data."""
    frames = traceback.extract_tb(exc.__traceback__)
    trace_lines = [f"  at {frame.filename}:{frame.lineno} in {frame.name}" for frame in frames[-12:]]
    detail = "\n".join(trace_lines)
    logger.error("Unhandled %s in command '%s'\n%s", type(exc).__name__, method, detail)
