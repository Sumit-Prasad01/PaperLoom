"""Qdrant search cache, collection/filter/point-ID helpers, and sync client operations."""

from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, PointStruct

from src.paperloom.config.settings import settings
from src.paperloom.constants import COLLECTION_NAME, VECTOR_DIM
from src.paperloom.domain.text_chunks import Document
from src.paperloom.utils.custom_exception import CustomException
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_TTL = 60
_MAX_CACHE_SIZE = 256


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


def get_cached(
    cache: dict[str, tuple[list[tuple[Document, float]], float]],
    lock: threading.Lock,
    key: str,
    ttl: float = _CACHE_TTL,
) -> list[tuple[Document, float]] | None:
    with lock:
        entry = cache.get(key)
        if entry and time.monotonic() - entry[1] < ttl:
            return _copy_results(entry[0])
        cache.pop(key, None)
        return None


def set_cache(
    cache: dict[str, tuple[list[tuple[Document, float]], float]],
    lock: threading.Lock,
    key: str,
    value: list[tuple[Document, float]],
    *,
    ttl: float = _CACHE_TTL,
    max_size: int = _MAX_CACHE_SIZE,
) -> None:
    now = time.monotonic()
    with lock:
        if len(cache) >= max_size:
            expired = [k for k, (_, ts) in cache.items() if now - ts >= ttl]
            for k in expired:
                del cache[k]
            if len(cache) >= max_size:
                oldest = min(cache, key=lambda k: cache[k][1])
                del cache[oldest]
        cache[key] = (_copy_results(value), now)


def invalidate_cache(
    cache: dict[str, tuple[list[tuple[Document, float]], float]],
    lock: threading.Lock,
    chat_id: str | None = None,
) -> None:
    with lock:
        if chat_id:
            prefix = f"{chat_id}:"
            for k in [k for k in cache if k.startswith(prefix)]:
                del cache[k]
        else:
            cache.clear()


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


def upsert_embedded_points(
    client: QdrantClient,
    col: str,
    model_name: str,
    chunks: list[Document],
    embeddings: list[list[float]],
    chat_id: str,
    paper_id: str | None = None,
) -> None:
    if not chunks:
        raise CustomException("No chunks provided.")
    if len(chunks) != len(embeddings):
        raise CustomException(f"Chunk/embedding count mismatch: {len(chunks)} vs {len(embeddings)}")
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
        client.upsert(collection_name=col, points=points[i : i + 500])


def upsert_community_points(
    client: QdrantClient,
    col: str,
    model_name: str,
    communities: list[dict[str, Any]],
    embeddings: list[list[float]],
    chat_id: str,
) -> int:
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
        client.upsert(collection_name=col, points=points[i : i + 200])
    return len(points)


def scroll_chunks_from_client(
    client: QdrantClient,
    col: str,
    chat_id: str,
    *,
    paper_id: str | None = None,
    exclude_community: bool = True,
    max_docs: int = 10000,
    batch_size: int = 256,
) -> list[Document]:
    q_filter = (
        _paper_filter(paper_id, chat_id=chat_id)
        if paper_id
        else _chat_filter(chat_id, doc_type="chunk" if exclude_community else None)
    )
    docs: list[Document] = []
    offset: Any = None
    while True:
        batch, offset = client.scroll(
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


def scroll_communities_from_client(
    client: QdrantClient,
    col: str,
    chat_id: str,
    limit: int = 6,
) -> list[Document]:
    q_filter = _chat_filter(chat_id, doc_type="community")
    batch, _offset = client.scroll(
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


def query_points_from_client(
    client: QdrantClient,
    col: str,
    vector: list[float],
    k: int = 5,
    chat_id: str | None = None,
    paper_ids: list[str] | None = None,
    doc_type: str | None = None,
) -> list[tuple[Document, float]]:
    q_filter = _chat_filter(chat_id, paper_ids, doc_type=doc_type)
    resp = client.query_points(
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
