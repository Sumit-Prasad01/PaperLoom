"""Qdrant vector store backed exclusively by Ollama `embeddinggemma-2:740m` (768d).

Fixes:
- Single embedding path routed through shared `ollama_client` (C-04, H-15).
- Collection dimension validation on connect (H-19).
- Deterministic `uuid5(paper_id:chunk_id)` point IDs (prevents duplicates on retry).
- `chat_id` scoping in `delete_by_paper`.
- Redis `chat_version` keyed search cache + shallow-copied `Document` returns.
- Clean client shutdown + `+0.5s` slack on health checks.
"""

from __future__ import annotations

import os
import threading
import time
from typing import Any

import httpx
from qdrant_client import QdrantClient

from src.paperloom.constants import COLLECTION_NAME
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.rag.vs_async import (
    OllamaEmbeddings,
    _offload,
    _ping_qdrant,
    add_documents_async,
    check_qdrant_health_impl,
    connect_with_retry,
    delete_chat_vectors,
    delete_community_vectors,
    delete_paper_vectors,
    ensure_collection,
    prepare_chunk_texts,
    search_with_score_async,
    upsert_community_summaries_async,
    upsert_community_summaries_sync,
    upsert_embedded_sync,
)
from src.paperloom.rag.vs_cache import (
    _cache_key,
    _chat_filter,
    _copy_results,
    _extract_collection_dim,
    _paper_filter,
    _point_id,
    active_collection_name,
    active_embedding_dim,
    active_embedding_model,
    collection_name_for_model,
    get_cached,
    invalidate_cache,
    query_points_from_client,
    scroll_chunks_from_client,
    scroll_communities_from_client,
    set_cache,
)
from src.paperloom.services.redis_service import get_chat_version
from src.paperloom.utils.custom_exception import CustomException
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_TTL = 60
_MAX_CACHE_SIZE = 256
_MAX_RETRIES = 3
_RETRY_DELAY = 1.0
_search_cache: dict[str, tuple[list[tuple[Document, float]], float]] = {}
_cache_lock = threading.Lock()


def _get_cached(key: str) -> list[tuple[Document, float]] | None:
    return get_cached(_search_cache, _cache_lock, key, ttl=_CACHE_TTL)


def _set_cache(key: str, value: list[tuple[Document, float]]) -> None:
    set_cache(_search_cache, _cache_lock, key, value, ttl=_CACHE_TTL, max_size=_MAX_CACHE_SIZE)


def invalidate_search_cache(chat_id: str | None = None) -> None:
    invalidate_cache(_search_cache, _cache_lock, chat_id)


class VectorStoreManager:
    _instance: VectorStoreManager | None = None
    _init_lock = threading.Lock()

    def __new__(cls) -> VectorStoreManager:
        if cls._instance is None:
            with cls._init_lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._setup()
        return cls._instance

    def _setup(self) -> None:
        logger.info(f"[VS] init PID={os.getpid()} thread={threading.current_thread().name}")
        self._client: QdrantClient | None = None
        self._ensured_collections: dict[str, int] = {}
        self._embeddings: OllamaEmbeddings | None = None
        self._lock = threading.Lock()

    @property
    def embeddings(self) -> OllamaEmbeddings:
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    self._embeddings = OllamaEmbeddings()
        return self._embeddings

    @property
    def client(self) -> QdrantClient:
        col = active_collection_name()
        with self._lock:
            if self._client is None:
                self._client = self._connect_with_retry()
            if self._ensured_collections.get(col) != active_embedding_dim():
                self._ensure_collection(col)
        return self._client

    def close(self) -> None:
        with self._lock:
            if self._client is not None:
                try:
                    self._client.close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[VS] close error: {exc}")
                self._client = None
            self._ensured_collections.clear()

    def _connect_with_retry(self) -> QdrantClient:
        return connect_with_retry(QdrantClient, max_retries=_MAX_RETRIES, retry_delay=_RETRY_DELAY)

    def _ensure_collection(self, col: str) -> None:
        assert self._client is not None
        dim = active_embedding_dim()
        ensure_collection(self._client, col, dim)
        self._ensured_collections[col] = dim

    def upsert_embedded(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
        chat_id: str,
        paper_id: str | None = None,
    ) -> None:
        upsert_embedded_sync(
            self.client,
            active_collection_name(),
            active_embedding_model(),
            chunks,
            embeddings,
            chat_id,
            paper_id,
            invalidate_search_cache,
        )

    def add(self, chunks: list[Document], chat_id: str, paper_id: str | None = None) -> None:
        """Sync helper for CLI scripts."""
        vecs = self.embeddings.embed_documents(prepare_chunk_texts(chunks, chat_id))
        self.upsert_embedded(chunks, vecs, chat_id, paper_id=paper_id)

    def delete(self, chat_id: str) -> None:
        delete_chat_vectors(self.client, active_collection_name(), chat_id, invalidate_search_cache)

    def delete_by_paper(self, paper_id: str, chat_id: str | None = None) -> None:
        delete_paper_vectors(
            self.client, active_collection_name(), paper_id, chat_id, invalidate_search_cache
        )

    def delete_communities(self, chat_id: str) -> None:
        delete_community_vectors(
            self.client, active_collection_name(), chat_id, invalidate_search_cache
        )

    def upsert_community_summaries(
        self,
        communities: list[dict[str, Any]],
        embeddings: list[list[float]],
        chat_id: str,
    ) -> None:
        upsert_community_summaries_sync(
            self.client,
            active_collection_name(),
            active_embedding_model(),
            communities,
            embeddings,
            chat_id,
            invalidate_search_cache,
        )

    def scroll_chunks(
        self,
        chat_id: str,
        *,
        paper_id: str | None = None,
        exclude_community: bool = True,
        max_docs: int = 10000,
        batch_size: int = 256,
    ) -> list[Document]:
        """Public paginated chunk scroll keeping Qdrant client encapsulated (F-18)."""
        return scroll_chunks_from_client(
            self.client,
            active_collection_name(),
            chat_id,
            paper_id=paper_id,
            exclude_community=exclude_community,
            max_docs=max_docs,
            batch_size=batch_size,
        )

    def scroll_communities(self, chat_id: str, limit: int = 6) -> list[Document]:
        return scroll_communities_from_client(
            self.client, active_collection_name(), chat_id, limit=limit
        )

    def query_with_vector(
        self,
        vector: list[float],
        k: int = 5,
        chat_id: str | None = None,
        paper_ids: list[str] | None = None,
        doc_type: str | None = None,
    ) -> list[tuple[Document, float]]:
        return query_points_from_client(
            self.client, active_collection_name(), vector, k, chat_id, paper_ids, doc_type
        )

    def search_with_score(
        self,
        query: str,
        k: int = 5,
        chat_id: str | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Sync search helper for CLI/eval tools."""
        return self.query_with_vector(self.embeddings.embed_query(query), k, chat_id, paper_ids)


_store = VectorStoreManager()


def scroll_chunks(
    chat_id: str,
    *,
    paper_id: str | None = None,
    exclude_community: bool = True,
    max_docs: int = 10000,
    batch_size: int = 256,
) -> list[Document]:
    """Module-level public chunk scroll encapsulating the underlying Qdrant client."""
    return _store.scroll_chunks(
        chat_id,
        paper_id=paper_id,
        exclude_community=exclude_community,
        max_docs=max_docs,
        batch_size=batch_size,
    )


async def async_scroll_chunks(
    chat_id: str,
    *,
    paper_id: str | None = None,
    exclude_community: bool = True,
    max_docs: int = 10000,
    batch_size: int = 256,
) -> list[Document]:
    return await run_in_executor(
        lambda: _store.scroll_chunks(
            chat_id,
            paper_id=paper_id,
            exclude_community=exclude_community,
            max_docs=max_docs,
            batch_size=batch_size,
        )
    )


async def async_add_documents(
    chunks: list[Document], chat_id: str, paper_id: str | None = None
) -> None:
    await add_documents_async(_store, chunks, chat_id, paper_id=paper_id)


async def async_delete_by_chat(chat_id: str) -> None:
    await _offload(_store.delete, chat_id)


async def async_delete_by_paper(paper_id: str, chat_id: str | None = None) -> None:
    await _offload(_store.delete_by_paper, paper_id, chat_id)


async def async_upsert_community_summaries(communities: list[dict[str, Any]], chat_id: str) -> None:
    await upsert_community_summaries_async(_store, communities, chat_id)


async def async_delete_communities(chat_id: str) -> None:
    await _offload(_store.delete_communities, chat_id)


async def async_scroll_communities(chat_id: str, limit: int = 6) -> list[Document]:
    return await _offload(_store.scroll_communities, chat_id, limit)


async def async_search_with_score(
    query: str,
    k: int = 5,
    chat_id: str | None = None,
    paper_ids: list[str] | None = None,
    doc_type: str | None = None,
) -> list[tuple[Document, float]]:
    return await search_with_score_async(
        _store,
        query,
        k=k,
        chat_id=chat_id,
        paper_ids=paper_ids,
        doc_type=doc_type,
        get_version_fn=get_chat_version,
        cache_get=_get_cached,
        cache_set=_set_cache,
    )


def close_qdrant_client() -> None:
    _store.close()


async def check_qdrant_health(timeout_s: float = 2.0) -> bool:
    """Health check — returns True if Qdrant is reachable."""
    return await check_qdrant_health_impl(timeout_s=timeout_s, client_cls=QdrantClient)


__all__ = [
    "COLLECTION_NAME",
    "CustomException",
    "OllamaEmbeddings",
    "QdrantClient",
    "VectorStoreManager",
    "_CACHE_TTL",
    "_MAX_CACHE_SIZE",
    "_cache_key",
    "_chat_filter",
    "_copy_results",
    "_extract_collection_dim",
    "_get_cached",
    "_offload",
    "_paper_filter",
    "_ping_qdrant",
    "_point_id",
    "_search_cache",
    "_set_cache",
    "_store",
    "active_collection_name",
    "active_embedding_dim",
    "active_embedding_model",
    "async_add_documents",
    "async_delete_by_chat",
    "async_delete_by_paper",
    "async_delete_communities",
    "async_scroll_chunks",
    "async_scroll_communities",
    "async_search_with_score",
    "async_upsert_community_summaries",
    "check_qdrant_health",
    "close_qdrant_client",
    "collection_name_for_model",
    "get_chat_version",
    "httpx",
    "invalidate_search_cache",
    "ollama_client",
    "scroll_chunks",
    "time",
]
