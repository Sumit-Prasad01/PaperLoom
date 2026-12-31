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

import asyncio
import hashlib
import math
import os
import re
import threading
import time
import uuid
from typing import Any

import httpx
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    VectorParams,
)

from src.paperloom.config.settings import settings
from src.paperloom.constants import COLLECTION_NAME, VECTOR_DIM
from src.paperloom.domain.text_chunks import Document, EmbeddingsProtocol
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.rag.chunking import prepend_contextual_header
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


def _cache_key(
    query: str,
    k: int,
    chat_id: str | None,
    paper_ids: list[str] | None = None,
    version: int = 0,
    doc_type: str | None = None,
) -> str:
    pids = ",".join(sorted(str(p) for p in paper_ids)) if paper_ids else ""
    digest = hashlib.sha256(f"{query}:{k}:{pids}:{version}:{doc_type or ''}".encode()).hexdigest()[
        :24
    ]
    return f"{chat_id or 'global'}:{digest}"


def _copy_results(items: list[tuple[Document, float]]) -> list[tuple[Document, float]]:
    return [
        (Document(page_content=d.page_content, metadata=dict(d.metadata or {})), float(score))
        for d, score in items
    ]


def _get_cached(key: str) -> list[tuple[Document, float]] | None:
    with _cache_lock:
        entry = _search_cache.get(key)
        if entry and time.monotonic() - entry[1] < _CACHE_TTL:
            return _copy_results(entry[0])
        _search_cache.pop(key, None)
        return None


def _set_cache(key: str, value: list[tuple[Document, float]]) -> None:
    now = time.monotonic()
    with _cache_lock:
        if len(_search_cache) >= _MAX_CACHE_SIZE:
            expired = [k for k, (_, ts) in _search_cache.items() if now - ts >= _CACHE_TTL]
            for k in expired:
                del _search_cache[k]
            if len(_search_cache) >= _MAX_CACHE_SIZE:
                oldest = min(_search_cache, key=lambda k: _search_cache[k][1])
                del _search_cache[oldest]
        _search_cache[key] = (_copy_results(value), now)


def invalidate_search_cache(chat_id: str | None = None) -> None:
    with _cache_lock:
        if chat_id:
            prefix = f"{chat_id}:"
            for k in [k for k in _search_cache if k.startswith(prefix)]:
                del _search_cache[k]
        else:
            _search_cache.clear()


def active_embedding_model() -> str:
    return (
        getattr(settings, "OLLAMA_EMBEDDING_MODEL", None)
        or getattr(settings, "EMBEDDING_MODEL_NAME", "")
        or "embeddinggemma-2:740m"
    ).strip()


def active_embedding_dim() -> int:
    return int(getattr(settings, "EMBEDDING_DIM", VECTOR_DIM) or VECTOR_DIM)


def collection_name_for_model(
    base_name: str = COLLECTION_NAME,
    model_name: str | None = None,
) -> str:
    """Build a Qdrant collection name scoped to an embedding model so swaps never mix dims."""
    if not model_name:
        return base_name
    slug = re.sub(r"[^a-z0-9]+", "_", model_name.lower()).strip("_")[:48]
    return f"{base_name}__{slug}" if slug else base_name


def active_collection_name() -> str:
    if getattr(settings, "QDRANT_COLLECTION_PER_MODEL", True):
        return collection_name_for_model(COLLECTION_NAME, active_embedding_model())
    return COLLECTION_NAME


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


def _chat_filter(
    chat_id: str | None = None,
    paper_ids: list[str] | None = None,
    doc_type: str | None = None,
) -> Filter | None:
    conditions: list[Any] = []
    must_not: list[Any] = []
    if chat_id:
        conditions.append(
            FieldCondition(key="metadata.chat_id", match=MatchValue(value=str(chat_id)))
        )
    if paper_ids:
        conditions.append(
            FieldCondition(key="metadata.paper_id", match=MatchAny(any=[str(p) for p in paper_ids]))
        )
    if doc_type == "community":
        conditions.append(FieldCondition(key="metadata.type", match=MatchValue(value="community")))
    elif doc_type == "chunk":
        must_not.append(FieldCondition(key="metadata.type", match=MatchValue(value="community")))
    if not conditions and not must_not:
        return None
    return Filter(must=conditions or None, must_not=must_not or None)


def _paper_filter(paper_id: str, chat_id: str | None = None) -> Filter:
    conditions: list[Any] = [
        FieldCondition(key="metadata.paper_id", match=MatchValue(value=str(paper_id)))
    ]
    if chat_id:
        conditions.append(
            FieldCondition(key="metadata.chat_id", match=MatchValue(value=str(chat_id)))
        )
    return Filter(must=conditions)


def _point_id(paper_id: str | None, meta: dict[str, Any], idx: int) -> str:
    chunk_id = str(meta.get("chunk_id") or "")
    pid = str(paper_id or meta.get("paper_id") or "")
    if pid and chunk_id:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"paperloom:{pid}:{chunk_id}"))
    if pid:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"paperloom:{pid}:idx:{idx}"))
    return str(uuid.uuid4())


def _extract_collection_dim(info: Any) -> int | None:
    vectors_cfg = getattr(getattr(getattr(info, "config", None), "params", None), "vectors", None)
    if vectors_cfg is None:
        return None
    size = getattr(vectors_cfg, "size", None)
    if isinstance(size, int):
        return size
    if isinstance(vectors_cfg, dict) and vectors_cfg:
        first = next(iter(vectors_cfg.values()))
        first_size = getattr(first, "size", None)
        if isinstance(first_size, int):
            return first_size
    return None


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
        last_err: Exception | None = None
        for attempt in range(1, _MAX_RETRIES + 1):
            client: QdrantClient | None = None
            try:
                logger.info(f"Connecting to Qdrant [{attempt}/{_MAX_RETRIES}] …")
                client = QdrantClient(url=settings.QDRANT_URL, timeout=10)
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
                if attempt == _MAX_RETRIES:
                    raise CustomException("Qdrant connection failed", exc) from exc
                time.sleep(_RETRY_DELAY * attempt)
        raise CustomException("Qdrant connection failed", last_err)

    def _ensure_collection(self, col: str) -> None:
        assert self._client is not None
        dim = active_embedding_dim()
        existing = [c.name for c in self._client.get_collections().collections]
        if col not in existing:
            logger.info(f"Creating collection '{col}' (dim={dim}) …")
            self._client.create_collection(
                collection_name=col,
                vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
            )
        else:
            info = self._client.get_collection(col)
            actual_dim = _extract_collection_dim(info)
            if actual_dim is not None and actual_dim != dim:
                raise CustomException(
                    f"Qdrant collection '{col}' dimension mismatch: expected {dim}, found {actual_dim}."
                )
        for field_name in ("metadata.chat_id", "metadata.paper_id"):
            try:
                self._client.create_payload_index(
                    collection_name=col,
                    field_name=field_name,
                    field_schema=PayloadSchemaType.KEYWORD,
                )
            except Exception as exc:  # noqa: BLE001
                logger.debug(f"[VS] payload index {field_name}: {exc}")
        self._ensured_collections[col] = dim

    def upsert_embedded(
        self,
        chunks: list[Document],
        embeddings: list[list[float]],
        chat_id: str,
        paper_id: str | None = None,
    ) -> None:
        if not chunks:
            raise CustomException("No chunks provided.")
        if len(chunks) != len(embeddings):
            raise CustomException(
                f"Chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}"
            )
        col = active_collection_name()
        model_name = active_embedding_model()
        points: list[PointStruct] = []
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings, strict=True)):
            meta = dict(chunk.metadata or {})
            meta["chat_id"] = str(chat_id)
            if paper_id is not None:
                meta["paper_id"] = str(paper_id)
            meta["embedding_model"] = model_name
            points.append(
                PointStruct(
                    id=_point_id(paper_id, meta, idx),
                    vector=emb,
                    payload={"page_content": chunk.page_content, "metadata": meta},
                )
            )
        for i in range(0, len(points), 500):
            self.client.upsert(collection_name=col, points=points[i : i + 500])
        invalidate_search_cache(chat_id)
        logger.info(f"Indexed {len(chunks)} chunks [chat_id={chat_id}, col={col}]")

    def add(self, chunks: list[Document], chat_id: str, paper_id: str | None = None) -> None:
        """Sync helper for CLI scripts."""
        texts = [
            prepend_contextual_header(
                c.page_content, {**(c.metadata or {}), "chat_id": str(chat_id)}
            )
            if settings.CONTEXTUAL_CHUNK_HEADERS
            else c.page_content
            for c in chunks
        ]
        vecs = self.embeddings.embed_documents(texts)
        self.upsert_embedded(chunks, vecs, chat_id, paper_id=paper_id)

    def delete(self, chat_id: str) -> None:
        col = active_collection_name()
        q_filter = _chat_filter(chat_id)
        if q_filter is not None:
            self.client.delete(collection_name=col, points_selector=q_filter)
        invalidate_search_cache(chat_id)
        logger.info(f"Deleted vectors [chat_id={chat_id}, col={col}]")

    def delete_by_paper(self, paper_id: str, chat_id: str | None = None) -> None:
        col = active_collection_name()
        self.client.delete(
            collection_name=col,
            points_selector=_paper_filter(paper_id, chat_id=chat_id),
        )
        invalidate_search_cache(chat_id)
        logger.info(f"Deleted vectors [paper_id={paper_id}, chat_id={chat_id}, col={col}]")

    def delete_communities(self, chat_id: str) -> None:
        col = active_collection_name()
        q_filter = _chat_filter(chat_id, doc_type="community")
        if q_filter is not None:
            self.client.delete(collection_name=col, points_selector=q_filter)
        invalidate_search_cache(chat_id)
        logger.info(f"Deleted community summaries [chat_id={chat_id}, col={col}]")

    def upsert_community_summaries(
        self,
        communities: list[dict[str, Any]],
        embeddings: list[list[float]],
        chat_id: str,
    ) -> None:
        if not communities:
            self.delete_communities(chat_id)
            return
        if len(communities) != len(embeddings):
            raise CustomException(
                f"Community/embedding count mismatch: {len(communities)} vs {len(embeddings)}"
            )
        col = active_collection_name()
        model_name = active_embedding_model()
        self.delete_communities(chat_id)
        points: list[PointStruct] = []
        for comm, emb in zip(communities, embeddings, strict=True):
            cid = str(comm.get("community_id") or "comm_0")
            meta: dict[str, Any] = {
                "chat_id": str(chat_id),
                "type": "community",
                "community_id": cid,
                "paper_ids": list(comm.get("paper_ids") or []),
                "entities": list(comm.get("entities") or [])[:40],
                "size": int(comm.get("size") or len(comm.get("entities") or [])),
                "embedding_model": model_name,
            }
            points.append(
                PointStruct(
                    id=str(uuid.uuid5(uuid.NAMESPACE_URL, f"paperloom:{chat_id}:community:{cid}")),
                    vector=emb,
                    payload={"page_content": str(comm.get("summary") or ""), "metadata": meta},
                )
            )
        for i in range(0, len(points), 200):
            self.client.upsert(collection_name=col, points=points[i : i + 200])
        invalidate_search_cache(chat_id)
        logger.info(f"Indexed {len(points)} community summaries [chat_id={chat_id}, col={col}]")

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
        col = active_collection_name()
        q_filter = (
            _paper_filter(paper_id, chat_id=chat_id)
            if paper_id
            else _chat_filter(chat_id, doc_type="chunk" if exclude_community else None)
        )
        docs: list[Document] = []
        offset: Any = None
        while True:
            batch, offset = self.client.scroll(
                collection_name=col,
                scroll_filter=q_filter,
                limit=max(1, min(int(batch_size), 512)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for pt in batch:
                payload = pt.payload or {}
                content = str(payload.get("page_content") or "")
                meta = dict(payload.get("metadata") or {})
                if exclude_community and meta.get("type") == "community":
                    continue
                if content:
                    docs.append(Document(page_content=content, metadata=meta))
            if offset is None:
                break
            if len(docs) >= max_docs:
                logger.warning(
                    f"[VS] scroll_chunks reached cap={max_docs} chat_id={chat_id} paper_id={paper_id}"
                )
                break
        return docs[:max_docs]

    def scroll_communities(self, chat_id: str, limit: int = 6) -> list[Document]:
        col = active_collection_name()
        q_filter = _chat_filter(chat_id, doc_type="community")
        batch, _offset = self.client.scroll(
            collection_name=col,
            scroll_filter=q_filter,
            limit=max(1, min(int(limit) * 2, 24)),
            with_payload=True,
            with_vectors=False,
        )
        docs: list[Document] = []
        for pt in batch:
            payload = pt.payload or {}
            content = str(payload.get("page_content") or "")
            meta = dict(payload.get("metadata") or {})
            if content:
                docs.append(Document(page_content=content, metadata=meta))
        docs.sort(key=lambda d: -int((d.metadata or {}).get("size") or 0))
        return docs[: max(1, int(limit))]

    def query_with_vector(
        self,
        vector: list[float],
        k: int = 5,
        chat_id: str | None = None,
        paper_ids: list[str] | None = None,
        doc_type: str | None = None,
    ) -> list[tuple[Document, float]]:
        col = active_collection_name()
        q_filter = _chat_filter(chat_id, paper_ids, doc_type=doc_type)
        resp = self.client.query_points(
            collection_name=col,
            query=vector,
            query_filter=q_filter,
            limit=k,
            with_payload=True,
        )
        out: list[tuple[Document, float]] = []
        for pt in resp.points or []:
            payload = pt.payload or {}
            content = str(payload.get("page_content") or "")
            meta = dict(payload.get("metadata") or {})
            out.append((Document(page_content=content, metadata=meta), float(pt.score or 0.0)))
        return out

    def search_with_score(
        self,
        query: str,
        k: int = 5,
        chat_id: str | None = None,
        paper_ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """Sync search helper for CLI/eval tools."""
        vec = self.embeddings.embed_query(query)
        return self.query_with_vector(vec, k=k, chat_id=chat_id, paper_ids=paper_ids)


_store = VectorStoreManager()


async def _offload(fn: Any, *args: Any) -> Any:
    return await run_in_executor(fn, *args)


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
    chunks: list[Document],
    chat_id: str,
    paper_id: str | None = None,
) -> None:
    if not chunks:
        raise CustomException("No chunks provided.")
    texts = [
        prepend_contextual_header(c.page_content, {**(c.metadata or {}), "chat_id": str(chat_id)})
        if settings.CONTEXTUAL_CHUNK_HEADERS
        else c.page_content
        for c in chunks
    ]
    embeddings = await ollama_client.embed_batch(texts, priority=Priority.INGEST)
    await _offload(_store.upsert_embedded, chunks, embeddings, chat_id, paper_id)


async def async_delete_by_chat(chat_id: str) -> None:
    await _offload(_store.delete, chat_id)


async def async_delete_by_paper(paper_id: str, chat_id: str | None = None) -> None:
    await _offload(_store.delete_by_paper, paper_id, chat_id)


async def async_upsert_community_summaries(
    communities: list[dict[str, Any]],
    chat_id: str,
) -> None:
    if not communities:
        await _offload(_store.delete_communities, chat_id)
        return
    texts = [str(c.get("summary") or "") for c in communities]
    embeddings = await ollama_client.embed_batch(texts, priority=Priority.ANALYSIS)
    await _offload(_store.upsert_community_summaries, communities, embeddings, chat_id)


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
    version = await get_chat_version(chat_id) if chat_id else 0
    key = _cache_key(query, k, chat_id, paper_ids, version=version, doc_type=doc_type)
    cached = _get_cached(key)
    if cached is not None:
        return cached
    vecs = await ollama_client.embed_batch([query], batch_size=1, priority=Priority.QA)
    result = await _offload(_store.query_with_vector, vecs[0], k, chat_id, paper_ids, doc_type)
    _set_cache(key, result)
    return _copy_results(result)


def close_qdrant_client() -> None:
    _store.close()


def _ping_qdrant(timeout_s: float) -> bool:
    client = QdrantClient(url=settings.QDRANT_URL, timeout=int(max(1, math.ceil(timeout_s))))
    try:
        client.get_collections()
        return True
    finally:
        client.close()


async def check_qdrant_health(timeout_s: float = 2.0) -> bool:
    """Health check — returns True if Qdrant is reachable."""
    try:
        return await asyncio.wait_for(_offload(_ping_qdrant, timeout_s), timeout=timeout_s + 0.5)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Qdrant health check failed: {exc}")
        return False
