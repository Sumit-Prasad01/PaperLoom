"""Pure frontend string helpers (keeps frontend/ decoupled from backend src/)."""

from __future__ import annotations

import os
import re

_UUID_PREFIX_RE = re.compile(r"^[0-9a-f]{32}_", re.IGNORECASE)


def clean_paper_title(filename: str, default: str = "Untitled Paper") -> str:
    """Strip directory components, 32-hex upload prefix, and .pdf suffix."""
    raw = os.path.basename((filename or "").replace("\\", "/")).strip()
    if not raw:
        return default
    raw = _UUID_PREFIX_RE.sub("", raw)
    if raw.lower().endswith(".pdf"):
        raw = raw[:-4]
    cleaned = " ".join(raw.replace("_", " ").replace("-", " ").split()).strip()
    return cleaned or default
