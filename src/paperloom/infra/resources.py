"""Unified ResourceCoordinator for RTX 3050 (4 GB VRAM).

Coordinates BOTH local Ollama calls (`qwen3.5:4b`, `embeddinggemma-2:740m`)
and PyTorch models (`BAAI/bge-reranker-v2-m3`) through one priority-ordered
serialized GPU lane (`QA=0 < INGEST=1 < ANALYSIS=2`) without blocking
Python's default threadpool executor while async callers wait (F-04).
"""

from __future__ import annotations

import asyncio
import gc
import heapq
import itertools
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, TypeVar

from src.paperloom.config.settings import settings
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

T = TypeVar("T")
R = TypeVar("R")


class Priority(IntEnum):
    QA = 0
    INGEST = 1
    ANALYSIS = 2


@dataclass(order=True)
class _AsyncWaiter:
    priority: int
    ticket: int
    loop: asyncio.AbstractEventLoop = field(compare=False)
    future: asyncio.Future[None] = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


@dataclass(order=True)
class _SyncWaiter:
    priority: int
    ticket: int
    event: threading.Event = field(compare=False)
    cancelled: bool = field(default=False, compare=False)


class PriorityGPUSemaphore:
    """Hybrid sync+async priority semaphore that NEVER blocks threadpool workers for async waits."""

    def __init__(self, max_concurrent: int = 1) -> None:
        self._max = max(1, int(max_concurrent))
        self._active = 0
        self._lock = threading.Lock()
        self._waiters: list[_AsyncWaiter | _SyncWaiter] = []
        self._counter = itertools.count()
        self._local = threading.local()

    def _wake_next_locked(self) -> None:
        while self._active < self._max and self._waiters:
            waiter = heapq.heappop(self._waiters)
            if waiter.cancelled:
                continue
            if isinstance(waiter, _AsyncWaiter):
                if waiter.future.done() or waiter.loop.is_closed():
                    continue
                self._active += 1
                try:
                    waiter.loop.call_soon_threadsafe(self._resolve_async_waiter, waiter)
                except RuntimeError:
                    self._active = max(0, self._active - 1)
                    continue
            else:
                self._active += 1
                waiter.event.set()

    def _resolve_async_waiter(self, waiter: _AsyncWaiter) -> None:
        if waiter.future.done() or waiter.cancelled:
            self._release(track_thread=False)
            return
        waiter.future.set_result(None)

    def _acquire_sync(self, priority: Priority, *, track_thread: bool = True) -> None:
        if track_thread and getattr(self._local, "depth", 0) > 0:
            raise RuntimeError("Re-entrant GPU slot acquisition detected on same thread.")
        waiter = _SyncWaiter(
            priority=int(priority),
            ticket=next(self._counter),
            event=threading.Event(),
        )
        with self._lock:
            if self._active < self._max and not self._waiters:
                self._active += 1
                acquired = True
            else:
                heapq.heappush(self._waiters, waiter)
                acquired = False
        if not acquired:
            waiter.event.wait()
        if track_thread:
            self._local.depth = getattr(self._local, "depth", 0) + 1

    async def _acquire_async(self, priority: Priority) -> None:
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        waiter = _AsyncWaiter(
            priority=int(priority),
            ticket=next(self._counter),
            loop=loop,
            future=fut,
        )
        with self._lock:
            if self._active < self._max and not self._waiters:
                self._active += 1
                return
            heapq.heappush(self._waiters, waiter)
        try:
            await fut
        except BaseException:
            waiter.cancelled = True
            if fut.done() and not fut.cancelled():
                self._release(track_thread=False)
            raise

    def _release(self, *, track_thread: bool = True) -> None:
        if track_thread:
            self._local.depth = max(0, getattr(self._local, "depth", 1) - 1)
        with self._lock:
            self._active = max(0, self._active - 1)
            self._wake_next_locked()

    @contextmanager
    def slot(self, priority: Priority = Priority.ANALYSIS) -> Iterator[None]:
        self._acquire_sync(priority, track_thread=True)
        try:
            yield
        finally:
            self._release(track_thread=True)

    @asynccontextmanager
    async def async_slot(self, priority: Priority = Priority.ANALYSIS) -> AsyncIterator[None]:
        await self._acquire_async(priority)
        try:
            yield
        finally:
            self._release(track_thread=False)


def _torch_module() -> Any:
    try:
        import torch

        return torch
    except ImportError:
        return None


def cuda_available() -> bool:
    if settings.FORCE_CPU:
        return False
    torch = _torch_module()
    return bool(torch is not None and torch.cuda.is_available())


def resolve_device(prefer_gpu: bool = True) -> str:
    if not prefer_gpu or settings.FORCE_CPU:
        return "cpu"
    return "cuda" if cuda_available() else "cpu"


def get_gpu_memory_info() -> dict[str, Any]:
    """Return informational VRAM telemetry safe on CPU-only machines."""
    torch = _torch_module()
    force_cpu = bool(settings.FORCE_CPU)
    budget_gb = float(settings.GPU_BUDGET_GB)
    hw_cuda = bool(torch is not None and torch.cuda.is_available())
    if not hw_cuda:
        return {
            "cuda_available": False,
            "cuda_enabled": False,
            "force_cpu": force_cpu,
            "device": "cpu",
            "budget_gb": budget_gb,
            "allocated_mb": 0.0,
            "max_allocated_mb": 0.0,
            "free_mb": 0.0,
            "total_mb": 0.0,
        }
    try:
        free_b, total_b = torch.cuda.mem_get_info()
        return {
            "cuda_available": True,
            "cuda_enabled": not force_cpu,
            "force_cpu": force_cpu,
            "device": torch.cuda.get_device_name(0),
            "budget_gb": budget_gb,
            "allocated_mb": round(torch.cuda.memory_allocated() / (1024**2), 2),
            "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024**2), 2),
            "free_mb": round(free_b / (1024**2), 2),
            "total_mb": round(total_b / (1024**2), 2),
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GPU] mem_get_info failed: {exc}")
        return {
            "cuda_available": True,
            "cuda_enabled": not force_cpu,
            "force_cpu": force_cpu,
            "device": "cuda",
            "budget_gb": budget_gb,
            "allocated_mb": 0.0,
            "max_allocated_mb": 0.0,
            "free_mb": 0.0,
            "total_mb": 0.0,
        }


def clear_cuda_cache() -> None:
    gc.collect()
    torch = _torch_module()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[GPU] empty_cache skipped: {exc}")


def _is_cuda_oom(exc: BaseException) -> bool:
    torch = _torch_module()
    if torch is not None:
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        if oom_cls is not None and isinstance(exc, oom_cls):
            return True
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "cuda out of memory",
            "cuda oom",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
        )
    )


def sort_by_length_batches(
    items: Sequence[T],
    batch_size: int,
    key: Callable[[T], int] | None = None,
) -> tuple[list[int], list[list[T]]]:
    if not items:
        return [], []
    bs = max(1, int(batch_size))
    len_fn = key or (lambda x: len(x))  # type: ignore[arg-type]
    order = sorted(range(len(items)), key=lambda i: len_fn(items[i]))
    batches = [[items[i] for i in order[start : start + bs]] for start in range(0, len(order), bs)]
    return order, batches


def restore_order(sorted_indices: Sequence[int], outputs: Sequence[R]) -> list[R]:
    if len(sorted_indices) != len(outputs):
        raise ValueError(
            f"restore_order length mismatch: indices={len(sorted_indices)} outputs={len(outputs)}"
        )
    restored: list[Any] = [None] * len(sorted_indices)
    for orig_idx, val in zip(sorted_indices, outputs, strict=True):
        restored[orig_idx] = val
    return restored


def run_with_oom_retry(
    fn: Callable[[list[T], str], list[R]],
    items: Sequence[T],
    batch_size: int,
    device: str | None = None,
    min_batch_size: int = 1,
    on_cpu_fallback: Callable[[], None] | None = None,
) -> list[R]:
    """Run batched GPU work; on CUDA OOM halve batch down to 1, then fall back to CPU."""
    if not items:
        return []
    active_device = device or resolve_device()
    current_bs = max(1, int(batch_size))
    item_list = list(items)

    while True:
        try:
            outputs: list[R] = []
            for start in range(0, len(item_list), current_bs):
                outputs.extend(fn(item_list[start : start + current_bs], active_device))
            return outputs
        except Exception as exc:
            if not _is_cuda_oom(exc):
                raise
            clear_cuda_cache()
            if active_device == "cuda" and current_bs > min_batch_size:
                next_bs = max(min_batch_size, current_bs // 2)
                logger.warning(f"[GPU OOM] halving batch {current_bs} -> {next_bs} on CUDA")
                current_bs = next_bs
                continue
            if active_device != "cpu":
                logger.warning("[GPU OOM] falling back to CPU after min batch size")
                if on_cpu_fallback is not None:
                    on_cpu_fallback()
                active_device = "cpu"
                current_bs = max(1, min(current_bs, 8))
                continue
            raise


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
