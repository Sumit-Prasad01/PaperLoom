"""Sync Ollama embedding wrapper plus Qdrant connection, sync ops, and async/health helpers."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from src.paperloom.config.settings import settings
from src.paperloom.domain.text_chunks import Document, EmbeddingsProtocol
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.rag.chunking import prepend_contextual_header
from src.paperloom.rag.vs_cache import (
    _cache_key,
    _chat_filter,
    _copy_results,
    _extract_collection_dim,
    _paper_filter,
    active_embedding_dim,
    active_embedding_model,
    upsert_community_points,
    upsert_embedded_points,
)
from src.paperloom.utils.custom_exception import CustomException
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


class OllamaEmbeddings(EmbeddingsProtocol):
    """Sync embedding wrapper for CLI and eval scripts."""

    def __init__(
        self,
        model_name: str | None = None,
        base_url: str | None = None,
        batch_size: int = 16,
    ) -> None:
        self.model_name = (model_name or active_embedding_model()).strip()
        self.base_url = (
            (base_url or settings.OLLAMA_BASE_URL or "http://127.0.0.1:11434").strip().rstrip("/")
        )
        self.batch_size = max(1, int(batch_size))
        self.target_dim = active_embedding_dim()

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        timeout_s = max(30.0, float(settings.OLLAMA_TIMEOUT_SECONDS or 180))
        with httpx.Client(timeout=timeout_s) as client:
            resp = client.post(
                f"{self.base_url}/api/embed",
                json={
                    "model": self.model_name,
                    "input": texts,
                    "keep_alive": settings.OLLAMA_KEEP_ALIVE,
                },
            )
        if resp.status_code != 200:
            raise CustomException(
                f"Ollama /api/embed HTTP {resp.status_code} ({self.model_name}): {resp.text[:200]}"
            )
        raw_vecs = (resp.json() or {}).get("embeddings") or []
        if len(raw_vecs) != len(texts):
            raise CustomException(
                f"Ollama /api/embed returned {len(raw_vecs)} vectors for {len(texts)} inputs"
            )
        out: list[list[float]] = []
        for row in raw_vecs:
            if len(row) < self.target_dim:
                raise CustomException(
                    f"Embedding dim {len(row)} < expected {self.target_dim} for {self.model_name}"
                )
            sliced = row[: self.target_dim]
            norm = math.sqrt(sum(float(x) * float(x) for x in sliced)) or 1e-12
            out.append([float(x) / norm for x in sliced])
        return out

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        out: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            out.extend(self._embed_batch(texts[start : start + self.batch_size]))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]


def connect_with_retry(
    client_cls: type[QdrantClient],
    max_retries: int = 3,
    retry_delay: float = 1.0,
) -> QdrantClient:
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        client: QdrantClient | None = None
        try:
            logger.info(f"Connecting to Qdrant [{attempt}/{max_retries}] …")
            client = client_cls(url=settings.QDRANT_URL, timeout=10)
            client.get_collections()
            logger.info("Qdrant connected.")
            return client
        except Exception as exc:
            last_err = exc
            if client is not None:
                try:
                    client.close()
                except Exception as close_exc:  # noqa: BLE001
                    logger.debug(f"[VS] failed client close error: {close_exc}")
            if attempt == max_retries:
                raise CustomException("Qdrant connection failed", exc) from exc
            time.sleep(retry_delay * attempt)
    raise CustomException("Qdrant connection failed", last_err)


def ensure_collection(client: QdrantClient, col: str, dim: int) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if col not in existing:
        logger.info(f"Creating collection '{col}' (dim={dim}) …")
        client.create_collection(
            collection_name=col,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
    else:
        info = client.get_collection(col)
        actual_dim = _extract_collection_dim(info)
        if actual_dim is not None and actual_dim != dim:
            raise CustomException(
                f"Qdrant collection '{col}' dimension mismatch: expected {dim}, found {actual_dim}."
            )
    for field_name in ("metadata.chat_id", "metadata.paper_id"):
        try:
            client.create_payload_index(
                collection_name=col,
                field_name=field_name,
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[VS] payload index {field_name}: {exc}")


def prepare_chunk_texts(chunks: list[Document], chat_id: str) -> list[str]:
    return [
        prepend_contextual_header(c.page_content, {**(c.metadata or {}), "chat_id": str(chat_id)})
        if settings.CONTEXTUAL_CHUNK_HEADERS
        else c.page_content
        for c in chunks
    ]


def delete_chat_vectors(
    client: QdrantClient,
    col: str,
    chat_id: str,
    invalidate_fn: Callable[[str | None], None],
) -> None:
    q_filter = _chat_filter(chat_id)
    if q_filter is not None:
        client.delete(collection_name=col, points_selector=q_filter)
    invalidate_fn(chat_id)
    logger.info(f"Deleted vectors [chat_id={chat_id}, col={col}]")


def delete_paper_vectors(
    client: QdrantClient,
    col: str,
    paper_id: str,
    chat_id: str | None,
    invalidate_fn: Callable[[str | None], None],
) -> None:
    client.delete(collection_name=col, points_selector=_paper_filter(paper_id, chat_id=chat_id))
    invalidate_fn(chat_id)
    logger.info(f"Deleted vectors [paper_id={paper_id}, chat_id={chat_id}, col={col}]")


def delete_community_vectors(
    client: QdrantClient,
    col: str,
    chat_id: str,
    invalidate_fn: Callable[[str | None], None],
) -> None:
    q_filter = _chat_filter(chat_id, doc_type="community")
    if q_filter is not None:
        client.delete(collection_name=col, points_selector=q_filter)
    invalidate_fn(chat_id)
    logger.info(f"Deleted community summaries [chat_id={chat_id}, col={col}]")


def upsert_embedded_sync(
    client: QdrantClient,
    col: str,
    model_name: str,
    chunks: list[Document],
    embeddings: list[list[float]],
    chat_id: str,
    paper_id: str | None,
    invalidate_fn: Callable[[str | None], None],
) -> None:
    upsert_embedded_points(client, col, model_name, chunks, embeddings, chat_id, paper_id)
    invalidate_fn(chat_id)
    logger.info(f"Indexed {len(chunks)} chunks [chat_id={chat_id}, col={col}]")


def upsert_community_summaries_sync(
    client: QdrantClient,
    col: str,
    model_name: str,
    communities: list[dict[str, Any]],
    embeddings: list[list[float]],
    chat_id: str,
    invalidate_fn: Callable[[str | None], None],
) -> None:
    if not communities:
        delete_community_vectors(client, col, chat_id, invalidate_fn)
        return
    if len(communities) != len(embeddings):
        raise CustomException(
            f"Community/embedding count mismatch: {len(communities)} vs {len(embeddings)}"
        )
    delete_community_vectors(client, col, chat_id, invalidate_fn)
    count = upsert_community_points(client, col, model_name, communities, embeddings, chat_id)
    invalidate_fn(chat_id)
    logger.info(f"Indexed {count} community summaries [chat_id={chat_id}, col={col}]")


async def _offload(fn: Any, *args: Any) -> Any:
    return await run_in_executor(fn, *args)


async def add_documents_async(
    store: Any,
    chunks: list[Document],
    chat_id: str,
    paper_id: str | None = None,
) -> None:
    if not chunks:
        raise CustomException("No chunks provided.")
    texts = prepare_chunk_texts(chunks, chat_id)
    embeddings = await ollama_client.embed_batch(texts, priority=Priority.INGEST)
    await _offload(store.upsert_embedded, chunks, embeddings, chat_id, paper_id)


async def upsert_community_summaries_async(
    store: Any,
    communities: list[dict[str, Any]],
    chat_id: str,
) -> None:
    if not communities:
        await _offload(store.delete_communities, chat_id)
        return
    texts = [str(c.get("summary") or "") for c in communities]
    embeddings = await ollama_client.embed_batch(texts, priority=Priority.ANALYSIS)
    await _offload(store.upsert_community_summaries, communities, embeddings, chat_id)


async def search_with_score_async(
    store: Any,
    query: str,
    k: int = 5,
    chat_id: str | None = None,
    paper_ids: list[str] | None = None,
    doc_type: str | None = None,
    *,
    get_version_fn: Callable[[str], Any],
    cache_get: Callable[[str], list[tuple[Document, float]] | None],
    cache_set: Callable[[str, list[tuple[Document, float]]], None],
) -> list[tuple[Document, float]]:
    version = await get_version_fn(chat_id) if chat_id else 0
    key = _cache_key(query, k, chat_id, paper_ids, version=version, doc_type=doc_type)
    cached = cache_get(key)
    if cached is not None:
        return cached
    vecs = await ollama_client.embed_batch([query], batch_size=1, priority=Priority.QA)
    result = await _offload(store.query_with_vector, vecs[0], k, chat_id, paper_ids, doc_type)
    cache_set(key, result)
    return _copy_results(result)


def _ping_qdrant(timeout_s: float, client_cls: type[QdrantClient] = QdrantClient) -> bool:
    client = client_cls(url=settings.QDRANT_URL, timeout=int(max(1, math.ceil(timeout_s))))
    try:
        client.get_collections()
        return True
    finally:
        client.close()


async def check_qdrant_health_impl(
    timeout_s: float = 2.0,
    client_cls: type[QdrantClient] = QdrantClient,
) -> bool:
    """Health check — returns True if Qdrant is reachable."""
    try:
        return await asyncio.wait_for(
            _offload(_ping_qdrant, timeout_s, client_cls), timeout=timeout_s + 0.5
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Qdrant health check failed: {exc}")
        return False
