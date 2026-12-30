"""Local-first Hugging Face artifact loader respecting `HF_HUB_OFFLINE=1`."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import Any, TypeVar

from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")


def load_with_local_fallback(loader: Callable[..., T], *args: Any, **kwargs: Any) -> T:
    """Load a Hugging Face artifact from local cache first, falling back to Hub unless offline."""
    try:
        return loader(*args, local_files_only=True, **kwargs)
    except (OSError, ValueError) as exc:
        if os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes"):
            raise RuntimeError(
                f"Local HF cache missing artifact and HF_HUB_OFFLINE=1 is set: {exc}"
            ) from exc
        target = args[0] if args else kwargs.get("pretrained_model_name_or_path", "model")
        logger.info(f"Model {target!r} not in local cache; downloading from Hugging Face Hub …")
        return loader(*args, local_files_only=False, **kwargs)
