"""Local cross-encoder reranker (`BAAI/bge-reranker-v2-m3` fp16 via ResourceCoordinator).

Fixes:
- Single shared accessor used by both retrieval AND faithfulness verification.
- SHA-256 cache key hashes ALL candidate docs (not just `docs[:5]`).
- Never skips scoring or fabricates `score=1.0` when `len(docs) <= top_k`.
- GPU-serialized via `ResourceCoordinator` with safe OOM retry + device tracking.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.infra.resources import (
    Priority,
    coordinator,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)
from src.research_intelligence_system.utils.hf_loader import load_with_local_fallback
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_MODEL_KEY = "reranker"
_CACHE_TTL = 120.0
_MAX_CACHE_SIZE = 256
_cache: dict[str, tuple[list[tuple[int, str, float]], float]] = {}
_cache_lock = threading.Lock()


def _cache_key(query: str, docs: list[str], top_k: int) -> str:
    h = hashlib.sha256()
    h.update(f"{settings.RERANKER_MODEL_NAME}|{top_k}|{len(docs)}|".encode())
    h.update((query or "").encode("utf-8"))
    for d in docs:
        encoded = (d or "").encode("utf-8")
        h.update(f"|{len(encoded)}:".encode("ascii"))
        h.update(encoded)
    return h.hexdigest()


def _load_reranker(device: str) -> Any:
    import torch
    from sentence_transformers import CrossEncoder

    model_name = (settings.RERANKER_MODEL_NAME or "BAAI/bge-reranker-v2-m3").strip()
    kwargs: dict[str, Any] = {"device": device}
    if device == "cuda":
        kwargs["model_kwargs"] = {"dtype": torch.float16}
    try:
        model = load_with_local_fallback(CrossEncoder, model_name, **kwargs)
    except TypeError:
        if device == "cuda":
            kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
        model = load_with_local_fallback(CrossEncoder, model_name, **kwargs)
    logger.info(f"[RERANKER] loaded {model_name} on {device.upper()}")
    return model


def _unload_reranker(model: Any) -> None:
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "to"):
        inner.to("cpu")


def get_reranker(prefer_gpu: bool = True) -> Any:
    """Register (if needed) and return the shared `BAAI/bge-reranker-v2-m3` model."""
    approx_gb = 1.15 if "v2-m3" in (settings.RERANKER_MODEL_NAME or "").lower() else 0.60
    coordinator.register(
        _MODEL_KEY,
        loader=_load_reranker,
        approx_gb=approx_gb,
        policy="resident",
        unloader=_unload_reranker,
        dtype="float16",
    )
    return coordinator.get(_MODEL_KEY, prefer_gpu=prefer_gpu)


def score_pairs(
    pairs: list[tuple[str, str]],
    *,
    priority: Priority = Priority.QA,
    model: Any | None = None,
    batch_size: int | None = None,
) -> list[float]:
    """Score `(query, text)` pairs in length-sorted batches on the serialized GPU lane."""
    if not pairs:
        return []
    bs = max(1, int(batch_size or settings.RERANKER_BATCH_SIZE or 8))
    order, _ = sort_by_length_batches(pairs, bs, key=lambda p: len(p[0]) + len(p[1]))
    sorted_pairs = [pairs[i] for i in order]

    def _run(target_model: Any, active_device: str) -> list[float]:
        import torch

        dev_state = {"device": active_device}

        def _predict(batch: list[tuple[str, str]], dev: str) -> list[float]:
            if dev == "cpu" and dev_state["device"] != "cpu":
                inner = getattr(target_model, "model", None)
                if inner is not None and hasattr(inner, "to"):
                    inner.to("cpu").float()
                if hasattr(target_model, "_target_device"):
                    target_model._target_device = "cpu"
                coordinator.set_device(_MODEL_KEY, "cpu")
                dev_state["device"] = "cpu"
            with torch.inference_mode():
                raw = target_model.predict(batch)
            return [float(s) for s in raw]

        sorted_scores = run_with_oom_retry(
            _predict,
            sorted_pairs,
            batch_size=bs,
            device=active_device,
        )
        return restore_order(order, sorted_scores)

    if model is not None:
        return _run(model, "cpu")

    approx_gb = 1.15 if "v2-m3" in (settings.RERANKER_MODEL_NAME or "").lower() else 0.60
    coordinator.register(
        _MODEL_KEY,
        loader=_load_reranker,
        approx_gb=approx_gb,
        policy="resident",
        unloader=_unload_reranker,
        dtype="float16",
    )
    with coordinator.acquire(_MODEL_KEY, priority=priority, release_on_exit=False) as active_model:
        dev = coordinator.status()["models"][_MODEL_KEY]["device"]
        return _run(active_model, dev)


def rerank_documents_with_scores(
    query: str,
    docs: list[str],
    top_k: int = 5,
    *,
    model: Any | None = None,
) -> list[tuple[int, str, float]]:
    """Rerank ALL docs and return top-k `(orig_idx, doc_text, real_logit_score)`."""
    if not docs or top_k <= 0:
        return []

    now = time.monotonic()
    key = _cache_key(query, docs, top_k)
    if model is None:
        with _cache_lock:
            entry = _cache.get(key)
            if entry and now - entry[1] < _CACHE_TTL:
                return list(entry[0])

    pairs = [(query, d) for d in docs]
    scores = score_pairs(pairs, priority=Priority.QA, model=model)
    ranked = sorted(
        [(idx, docs[idx], scores[idx]) for idx in range(len(docs))],
        key=lambda item: item[2],
        reverse=True,
    )[:top_k]

    if model is None:
        with _cache_lock:
            if len(_cache) >= _MAX_CACHE_SIZE:
                expired = [k for k, (_, ts) in _cache.items() if now - ts >= _CACHE_TTL]
                for k in expired:
                    del _cache[k]
                if len(_cache) >= _MAX_CACHE_SIZE:
                    oldest = min(_cache, key=lambda k: _cache[k][1])
                    del _cache[oldest]
            _cache[key] = (ranked, now)
    return list(ranked)


def clear_rerank_cache() -> None:
    with _cache_lock:
        _cache.clear()
