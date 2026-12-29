"""Hybrid GraphRAG retriever: Dense (Qdrant) + BM25 (local Okapi) + RRF + Reranker + Neo4j.

Fixes:
- Zero `langchain_community` dependency (built-in exact BM25Okapi scorer).
- Paginated Qdrant scroll for BM25 corpus (H-19).
- Thread-safe LRU + TTL + Redis `chat_version` validated BM25 cache.
- Pre-scoring `paper_ids` filtering on BM25.
- `chunk_id`-keyed RRF fusion (fixes silent collisions when headers repeat).
- True parallel multi-query RRF fusion when `ENABLE_MULTI_QUERY=True` (H-19).
- Stopword-clean query entity extraction for GraphRAG Neo4j lookup.
"""

from __future__ import annotations

import asyncio
import math
import re
import threading
import time
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence, Tuple

from langchain_core.documents import Document

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    BM25_FETCH_K,
    DENSE_FETCH_K,
    FINAL_TOP_K,
    RRF_K,
)
from src.research_intelligence_system.rag.chunking import (
    dedupe_and_mmr_diversify,
    multi_query_variants,
)
from src.research_intelligence_system.rag.reranker import rerank_documents_with_scores
from src.research_intelligence_system.rag.vector_store import (
    _store,
    active_collection_name,
    async_search_with_score,
)
from src.research_intelligence_system.services.redis_service import get_chat_version
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="retriever")
_BM25_TTL = 300.0
_BM25_MAX_CHATS = 32
_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_LEADING_STOPWORDS = frozenset(
    {
        "What",
        "How",
        "Why",
        "Which",
        "Who",
        "When",
        "Where",
        "Does",
        "Did",
        "Do",
        "Is",
        "Are",
        "Was",
        "Were",
        "Can",
        "Could",
        "Should",
        "Would",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "Compare",
        "Explain",
        "Describe",
        "Summarize",
        "List",
        "Tell",
    }
)


class _BM25Index:
    """Compact deterministic BM25Okapi index with optional `paper_ids` pre-filtering."""

    def __init__(self, docs: List[Document], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.k1 = k1
        self.b = b
        self._tf: List[Counter[str]] = []
        self._lengths: List[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = _TOKEN_RE.findall((doc.page_content or "").lower())
            tf = Counter(toks)
            self._tf.append(tf)
            self._lengths.append(len(toks))
            for tok in tf:
                df[tok] += 1
        n = max(1, len(docs))
        self._avgdl = (sum(self._lengths) / n) if docs else 1.0
        self._idf = {
            tok: math.log((n - freq + 0.5) / (freq + 0.5) + 1.0) for tok, freq in df.items()
        }

    def search(
        self,
        query: str,
        k: int = BM25_FETCH_K,
        paper_ids: Optional[List[str]] = None,
    ) -> List[Document]:
        q_toks = _TOKEN_RE.findall((query or "").lower())
        if not q_toks or not self.docs:
            return []
        allowed = {str(p) for p in paper_ids} if paper_ids else None
        scored: List[Tuple[float, int]] = []
        for idx, doc in enumerate(self.docs):
            if (
                allowed is not None
                and str((doc.metadata or {}).get("paper_id") or "") not in allowed
            ):
                continue
            tf = self._tf[idx]
            dl = self._lengths[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avgdl, 1e-6)))
            score = 0.0
            for tok in q_toks:
                freq = tf.get(tok, 0)
                if freq:
                    idf = self._idf.get(tok, 0.0)
                    score += idf * (freq * (self.k1 + 1.0)) / (freq + denom_base)
            if score > 0.0:
                scored.append((score, idx))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            Document(
                page_content=self.docs[idx].page_content,
                metadata=dict(self.docs[idx].metadata or {}),
            )
            for _score, idx in scored[:k]
        ]


class _BM25Cache:
    def __init__(self, max_size: int = _BM25_MAX_CHATS, ttl_s: float = _BM25_TTL) -> None:
        self._cache: OrderedDict[str, Tuple[_BM25Index, int, float]] = OrderedDict()
        self._max_size = max_size
        self._ttl_s = ttl_s
        self._lock = threading.Lock()

    def get(self, chat_id: str, version: int) -> Optional[_BM25Index]:
        now = time.time()
        with self._lock:
            entry = self._cache.get(chat_id)
            if not entry:
                return None
            index, cached_ver, ts = entry
            if cached_ver != version or (now - ts) >= self._ttl_s:
                self._cache.pop(chat_id, None)
                return None
            self._cache.move_to_end(chat_id)
            return index

    def set(self, chat_id: str, index: _BM25Index, version: int) -> None:
        with self._lock:
            self._cache[chat_id] = (index, version, time.time())
            self._cache.move_to_end(chat_id)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

    def invalidate(self, chat_id: str) -> None:
        with self._lock:
            self._cache.pop(chat_id, None)

    def invalidate_all(self) -> None:
        with self._lock:
            self._cache.clear()


_bm25_cache = _BM25Cache()


def _build_bm25(chat_id: str) -> _BM25Index:
    from qdrant_client.models import FieldCondition, Filter, MatchValue

    q_filter = Filter(
        must=[FieldCondition(key="metadata.chat_id", match=MatchValue(value=str(chat_id)))]
    )
    col = active_collection_name()
    docs: List[Document] = []
    offset: Any = None
    while True:
        batch, offset = _store.client.scroll(
            collection_name=col,
            scroll_filter=q_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in batch:
            payload = point.payload or {}
            content = str(payload.get("page_content") or "")
            metadata = dict(payload.get("metadata") or {})
            if content:
                docs.append(Document(page_content=content, metadata=metadata))
        if offset is None or len(docs) >= 10000:
            break

    if not docs:
        raise CustomException(f"No documents for chat_id={chat_id}")
    logger.info(f"[BM25] {len(docs)} docs indexed [chat_id={chat_id}]")
    return _BM25Index(docs)


async def _get_bm25(chat_id: str) -> _BM25Index:
    version = await get_chat_version(chat_id)
    cached = _bm25_cache.get(chat_id, version)
    if cached is not None:
        return cached
    loop = asyncio.get_running_loop()
    index = await loop.run_in_executor(_POOL, _build_bm25, chat_id)
    _bm25_cache.set(chat_id, index, version)
    return index


def _doc_key(doc: Document) -> str:
    cid = str((doc.metadata or {}).get("chunk_id") or "").strip()
    if cid:
        return cid
    pid = str((doc.metadata or {}).get("paper_id") or "")
    pg = str((doc.metadata or {}).get("page_number") or (doc.metadata or {}).get("page") or "")
    return f"{pid}:{pg}:{doc.page_content[:120]}"


def _rrf_fuse_lists(ranked_lists: Sequence[Sequence[Document]]) -> List[Document]:
    scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
            doc_map.setdefault(key, doc)
    return [doc_map[k] for k in sorted(scores, key=lambda k: scores[k], reverse=True)]


def _rrf_fuse(dense: List[Tuple[Document, float]], bm25: List[Document]) -> List[Document]:
    return _rrf_fuse_lists([[d for d, _ in dense], bm25])


def _extract_query_entities(query: str) -> List[str]:
    """Extract likely entity names from query while excluding leading sentence stopwords."""
    raw_words = query.split()
    cleaned_words = [w.strip("?.,!:;\"'()") for w in raw_words]
    entities: List[str] = []
    for i, w in enumerate(cleaned_words):
        if not w or w in _LEADING_STOPWORDS:
            continue
        if w[0].isupper() or any(ch.isdigit() for ch in w) or "-" in w:
            entities.append(w)
            if i + 1 < len(cleaned_words) and cleaned_words[i + 1]:
                nxt = cleaned_words[i + 1]
                if nxt[0].isupper() and nxt not in _LEADING_STOPWORDS:
                    entities.append(f"{w} {nxt}")
    return list(dict.fromkeys(entities))[:10]


def _get_graph_context(chat_id: str, query: str) -> str:
    try:
        from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService

        entities = _extract_query_entities(query)
        if not entities:
            return ""
        context = Neo4jService().get_subgraph_text(chat_id, entities)
        if context:
            logger.info(f"[GRAPHRAG] got {len(context.splitlines())} triples from Neo4j")
        return context
    except Exception as exc:
        logger.debug(f"[GRAPHRAG] Neo4j context failed (non-fatal): {exc}")
        return ""


async def _hybrid_fetch(
    query: str,
    chat_id: str,
    paper_ids: Optional[List[str]] = None,
) -> Tuple[List[Document], str]:
    loop = asyncio.get_running_loop()
    try:
        bm25_obj = await _get_bm25(chat_id)
        dense_task = async_search_with_score(
            query, k=DENSE_FETCH_K, chat_id=chat_id, paper_ids=paper_ids
        )
        bm25_task = loop.run_in_executor(_POOL, bm25_obj.search, query, BM25_FETCH_K, paper_ids)
        graph_task = loop.run_in_executor(_POOL, _get_graph_context, chat_id, query)
        dense_results, bm25_results, graph_context = await asyncio.gather(
            dense_task, bm25_task, graph_task
        )
    except CustomException:
        logger.warning("[RETRIEVER] BM25 unavailable — falling back to dense + graph")
        dense_results, graph_context = await asyncio.gather(
            async_search_with_score(query, k=DENSE_FETCH_K, chat_id=chat_id, paper_ids=paper_ids),
            loop.run_in_executor(_POOL, _get_graph_context, chat_id, query),
        )
        bm25_results = []

    logger.info(
        f"[RETRIEVER] dense={len(dense_results)} bm25={len(bm25_results)} "
        f"graph_triples={len(graph_context.splitlines()) if graph_context else 0} "
        f"paper_ids={paper_ids}"
    )
    return _rrf_fuse(dense_results, bm25_results), graph_context or ""


def _resolve_page_number(meta: Dict[str, Any]) -> int:
    if meta.get("page_number") is not None:
        try:
            return max(1, int(meta["page_number"]))
        except (TypeError, ValueError):
            pass
    if meta.get("page") is not None:
        try:
            return max(1, int(meta["page"]) + 1)
        except (TypeError, ValueError):
            pass
    return 1


def _build_sources_and_context(
    ranked_items: List[Tuple[int, str, float]],
    fused: List[Document],
    graph_context: str,
) -> Tuple[str, List[Dict[str, Any]]]:
    sources: List[Dict[str, Any]] = []
    formatted_chunks: List[str] = []

    for cite_idx, (doc_idx, text, score) in enumerate(ranked_items, start=1):
        meta = dict(fused[doc_idx].metadata or {}) if 0 <= doc_idx < len(fused) else {}
        page_num = _resolve_page_number(meta)
        filename = str(meta.get("source_filename") or meta.get("filename") or "")
        paper_id = str(meta.get("paper_id") or "")
        chunk_id = str(meta.get("chunk_id") or f"{paper_id or 'paper'}:p{page_num}:c{cite_idx}")
        snippet = " ".join(text.split())[:280]
        sources.append(
            {
                "index": cite_idx,
                "paper_id": paper_id,
                "filename": filename,
                "page": page_num,
                "chunk_id": chunk_id,
                "snippet": snippet,
                "score": round(float(score), 4),
            }
        )
        label = f"{filename}, p. {page_num}" if filename else f"p. {page_num}"
        formatted_chunks.append(f"[{cite_idx}] ({label})\n{text}")

    parts = []
    if formatted_chunks:
        parts.append("### Retrieved Chunks\n" + "\n\n".join(formatted_chunks))
    if graph_context:
        parts.append("### Knowledge Graph Context\n" + graph_context)
    return "\n\n".join(parts), sources


async def retrieve_context_with_sources(
    query: str,
    chat_id: str,
    top_k: int = FINAL_TOP_K,
    paper_ids: Optional[List[str]] = None,
) -> Tuple[str, List[Dict[str, Any]]]:
    """Retrieve context string plus structured per-chunk source provenance."""
    logger.info(f"[RETRIEVER] query={query!r} chat_id={chat_id} paper_ids={paper_ids}")

    if getattr(settings, "ENABLE_MULTI_QUERY", False):
        variants = multi_query_variants(query)
        bundles = await asyncio.gather(
            *[_hybrid_fetch(v, chat_id, paper_ids=paper_ids) for v in variants]
        )
        ranked_lists = [docs for docs, _ in bundles if docs]
        graph_context = next((g for _, g in bundles if g), "")
        fused = _rrf_fuse_lists(ranked_lists)
    else:
        fused, graph_context = await _hybrid_fetch(query, chat_id, paper_ids=paper_ids)

    if not fused and not graph_context:
        logger.warning("[RETRIEVER] no documents found")
        return "", []

    loop = asyncio.get_running_loop()
    texts = [d.page_content for d in fused]
    overfetch_k = max(top_k * 2, top_k) if settings.ENABLE_MMR_DIVERSIFY else top_k
    ranked_items = await loop.run_in_executor(
        _POOL, rerank_documents_with_scores, query, texts, overfetch_k
    )
    if settings.ENABLE_MMR_DIVERSIFY and len(ranked_items) > top_k:
        ranked_items = dedupe_and_mmr_diversify(
            ranked_items,
            top_k=top_k,
            lambda_mult=float(settings.MMR_LAMBDA),
        )
    else:
        ranked_items = ranked_items[:top_k]
    logger.info(f"[RETRIEVER] {len(ranked_items)} chunks after rerank/MMR")
    return _build_sources_and_context(ranked_items, fused, graph_context)


async def retrieve_documents_async(
    query: str,
    chat_id: str,
    top_k: int = FINAL_TOP_K,
    paper_ids: Optional[List[str]] = None,
) -> str:
    context, _ = await retrieve_context_with_sources(
        query=query,
        chat_id=chat_id,
        top_k=top_k,
        paper_ids=paper_ids,
    )
    return context


def invalidate_retriever_cache(chat_id: Optional[str] = None) -> None:
    if chat_id:
        _bm25_cache.invalidate(chat_id)
    else:
        _bm25_cache.invalidate_all()
