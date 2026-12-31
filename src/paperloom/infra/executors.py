"""Single managed thread pool executor closed during FastAPI/worker lifespan shutdown."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

T = TypeVar("T")

_lock = threading.Lock()
_executor: ThreadPoolExecutor | None = None


def get_io_executor(max_workers: int = 8) -> ThreadPoolExecutor:
    """Return the shared managed executor, creating it lazily."""
    global _executor
    if _executor is None:
        with _lock:
            if _executor is None:
                _executor = ThreadPoolExecutor(
                    max_workers=max_workers, thread_name_prefix="paperloom-io"
                )
    return _executor


async def run_in_executor(fn: Callable[..., T], *args: Any) -> T:
    """Offload blocking sync work onto the shared managed executor."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(get_io_executor(), fn, *args)


def shutdown_executors(wait: bool = True) -> None:
    """Shut down the shared executor cleanly (idempotent)."""
    global _executor
    with _lock:
        pool = _executor
        _executor = None
    if pool is not None:
        pool.shutdown(wait=wait)
