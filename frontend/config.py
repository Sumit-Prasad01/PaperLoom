"""Pure Streamlit client configuration (zero imports from backend src/)."""

from __future__ import annotations

import os

BACKEND_ORIGIN_URL: str = os.getenv("BACKEND_ORIGIN_URL", "http://127.0.0.1:8000/api/v1").rstrip(
    "/"
)
DEFAULT_LLM_MODEL: str = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
DEFAULT_LLM_OPTIONS: list[str] = [DEFAULT_LLM_MODEL]
