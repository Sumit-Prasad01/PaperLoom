"""Unified ResourceCoordinator for RTX 3050 (4 GB VRAM).

Coordinates BOTH local Ollama calls (`qwen3.5:4b`, `embeddinggemma-2:740m`)
and PyTorch models (`BAAI/bge-reranker-v2-m3`) through one priority-ordered
serialized GPU lane (`QA=0 < INGEST=1 < ANALYSIS=2`) without blocking
Python's default threadpool executor while async callers wait (F-04).
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.infra.gpu_utils import (
    Priority as Priority,
)
from src.paperloom.infra.gpu_utils import (
    PriorityGPUSemaphore as PriorityGPUSemaphore,
)
from src.paperloom.infra.gpu_utils import (
    _AsyncWaiter as _AsyncWaiter,
)
from src.paperloom.infra.gpu_utils import (
    _is_cuda_oom as _is_cuda_oom,
)
from src.paperloom.infra.gpu_utils import (
    _SyncWaiter as _SyncWaiter,
)
from src.paperloom.infra.gpu_utils import (
    _torch_module as _torch_module,
)
from src.paperloom.infra.gpu_utils import (
    clear_cuda_cache as clear_cuda_cache,
)
from src.paperloom.infra.gpu_utils import (
    cuda_available as cuda_available,
)
from src.paperloom.infra.gpu_utils import (
    get_gpu_memory_info as get_gpu_memory_info,
)
from src.paperloom.infra.gpu_utils import (
    resolve_device as resolve_device,
)
from src.paperloom.infra.gpu_utils import (
    restore_order as restore_order,
)
from src.paperloom.infra.gpu_utils import (
    run_with_oom_retry as run_with_oom_retry,
)
from src.paperloom.infra.gpu_utils import (
    sort_by_length_batches as sort_by_length_batches,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

__all__ = [
    "ModelSpec",
    "Priority",
    "PriorityGPUSemaphore",
    "ResourceCoordinator",
    "clear_cuda_cache",
    "coordinator",
    "cuda_available",
    "get_gpu_memory_info",
    "resolve_device",
    "restore_order",
    "run_with_oom_retry",
    "sort_by_length_batches",
]


@dataclass
class ModelSpec:
    name: str
    loader: Callable[[str], Any]
    approx_gb: float = 0.6
    policy: str = "stage"  # resident | stage
    unloader: Callable[[Any], None] | None = None
    dtype: str = "float16"
    instance: Any = None
    device: str = "cpu"
    in_use: int = 0
    last_used: float = 0.0
    load_lock: threading.Lock = field(default_factory=threading.Lock)


class ResourceCoordinator:
    """Single GPU/Ollama execution coordinator preventing 4 GB VRAM contention."""

    def __init__(self, budget_gb: float | None = None, max_concurrent: int = 1) -> None:
        self._budget_gb = float(budget_gb if budget_gb is not None else settings.GPU_BUDGET_GB)
        self._lock = threading.RLock()
        self._specs: dict[str, ModelSpec] = {}
        self.semaphore = PriorityGPUSemaphore(max_concurrent=max_concurrent)

    def register(
        self,
        name: str,
        loader: Callable[[str], Any],
        approx_gb: float = 0.6,
        policy: str = "stage",
        unloader: Callable[[Any], None] | None = None,
        dtype: str = "float16",
    ) -> None:
        with self._lock:
            existing = self._specs.get(name)
            if existing is not None:
                if existing.instance is not None:
                    logger.debug(
                        f"[RESOURCE] '{name}' already loaded; keeping active instance/loader"
                    )
                else:
                    existing.loader = loader
                    existing.approx_gb = approx_gb
                    existing.policy = policy
                    existing.unloader = unloader
                    existing.dtype = dtype
                return
            self._specs[name] = ModelSpec(
                name=name,
                loader=loader,
                approx_gb=approx_gb,
                policy=policy,
                unloader=unloader,
                dtype=dtype,
            )

    def set_device(self, name: str, device: str) -> None:
        with self._lock:
            spec = self._specs.get(name)
            if spec is not None:
                spec.device = device

    def _free_vram_gb(self) -> float | None:
        info = get_gpu_memory_info()
        if not info.get("cuda_enabled") or info.get("total_mb", 0.0) <= 0:
            return None
        return float(info["free_mb"]) / 1024.0

    def _unload_spec(self, spec: ModelSpec) -> None:
        obj = spec.instance
        if obj is None:
            return
        try:
            if spec.unloader is not None:
                spec.unloader(obj)
            elif hasattr(obj, "to"):
                obj.to("cpu")
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[RESOURCE] unloader warning for '{spec.name}': {exc}")
        spec.instance = None
        spec.device = "cpu"
        clear_cuda_cache()

    def _choose_device(self, spec: ModelSpec, prefer_gpu: bool) -> str:
        target = resolve_device(prefer_gpu=prefer_gpu)
        if target != "cuda":
            return "cpu"
        free_gb = self._free_vram_gb()
        if free_gb is not None and free_gb < spec.approx_gb + 0.25:
            logger.warning(
                f"[RESOURCE] only {free_gb:.2f} GB free VRAM for '{spec.name}' "
                f"(~{spec.approx_gb:.2f} GB) — loading on CPU to avoid OOM"
            )
            return "cpu"
        return "cuda"

    def get(self, name: str, prefer_gpu: bool = True) -> Any:
        with self._lock:
            spec = self._specs.get(name)
            if spec is None:
                raise KeyError(f"Model '{name}' is not registered with ResourceCoordinator.")
            if spec.instance is not None:
                spec.last_used = time.monotonic()
                return spec.instance
            load_lock = spec.load_lock

        with load_lock:
            with self._lock:
                if spec.instance is not None:
                    spec.last_used = time.monotonic()
                    return spec.instance
                target_device = self._choose_device(spec, prefer_gpu=prefer_gpu)
                loader = spec.loader
            logger.info(
                f"[RESOURCE] loading '{name}' device={target_device} (~{spec.approx_gb:.2f} GB)"
            )
            instance = loader(target_device)
            with self._lock:
                spec.instance = instance
                spec.device = target_device
                spec.last_used = time.monotonic()
            return instance

    def release(self, name: str, force: bool = False) -> None:
        with self._lock:
            spec = self._specs.get(name)
            if spec is None or spec.instance is None:
                return
            if spec.policy == "resident" and not force:
                return
            if spec.in_use > 0 and not force:
                return
            self._unload_spec(spec)
            logger.info(f"[RESOURCE] released '{name}'")

    @contextmanager
    def acquire(
        self,
        name: str,
        priority: Priority = Priority.ANALYSIS,
        prefer_gpu: bool = True,
        release_on_exit: bool | None = None,
    ) -> Iterator[Any]:
        with self.semaphore.slot(priority=priority):
            model = self.get(name, prefer_gpu=prefer_gpu)
            with self._lock:
                spec = self._specs[name]
                spec.in_use += 1
            try:
                yield model
            finally:
                should_release = False
                with self._lock:
                    spec.in_use = max(0, spec.in_use - 1)
                    if release_on_exit is True or (
                        release_on_exit is None and spec.policy == "stage"
                    ):
                        should_release = spec.in_use == 0
                if should_release:
                    self.release(name, force=False)

    @asynccontextmanager
    async def ollama_slot(self, priority: Priority = Priority.ANALYSIS) -> AsyncIterator[None]:
        async with self.semaphore.async_slot(priority=priority):
            yield

    def status(self) -> dict[str, Any]:
        with self._lock:
            models = {
                n: {
                    "loaded": s.instance is not None,
                    "device": s.device,
                    "policy": s.policy,
                    "approx_gb": s.approx_gb,
                    "in_use": s.in_use,
                }
                for n, s in self._specs.items()
            }
        return {"budget_gb": self._budget_gb, "models": models, "gpu": get_gpu_memory_info()}


coordinator = ResourceCoordinator()
