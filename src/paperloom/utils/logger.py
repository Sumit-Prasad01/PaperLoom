"""Lazy structured logging with TimedRotatingFileHandler & basic secret/email redaction."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import UTC, datetime
from logging.handlers import TimedRotatingFileHandler
from typing import Any

from src.paperloom.utils.observability import get_log_context

_SECRET_RE = re.compile(
    r"(Bearer\s+[A-Za-z0-9._\-]+|eyJ[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+\.[A-Za-z0-9_\-]+)"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")


def _redact(text: str) -> str:
    text = _SECRET_RE.sub("[REDACTED_TOKEN]", text)
    return _EMAIL_RE.sub("[REDACTED_EMAIL]", text)


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": _redact(record.getMessage()),
        }
        payload.update(get_log_context())
        if record.exc_info:
            payload["exception"] = _redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


class _TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = f"{datetime.now(UTC).isoformat()} | {record.levelname} | {record.name} | {record.getMessage()}"
        return _redact(base)


_configured = False


def configure_logging() -> None:
    """Configure root logger lazily (stdout always; rotating file if writable)."""
    global _configured
    if _configured:
        return
    _configured = True

    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    use_json = os.environ.get("LOG_FORMAT", "json").lower() != "text"
    formatter: logging.Formatter = _JsonFormatter() if use_json else _TextFormatter()

    root = logging.getLogger()
    root.setLevel(level)
    if not any(isinstance(h, logging.StreamHandler) for h in root.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(formatter)
        root.addHandler(sh)

    if os.environ.get("LOG_TO_FILE", "0") == "1":
        try:
            os.makedirs("logs", exist_ok=True)
            fh = TimedRotatingFileHandler(
                os.path.join("logs", "paperloom.log"),
                when="midnight",
                backupCount=7,
                encoding="utf-8",
            )
            fh.setFormatter(formatter)
            root.addHandler(fh)
        except OSError as exc:
            root.warning("File logging disabled (logs/paperloom.log): %s", exc)


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
