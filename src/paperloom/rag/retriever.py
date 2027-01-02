"""Hybrid GraphRAG retriever: Dense (Qdrant) + BM25 (local Okapi) + RRF + Reranker + Neo4j.

Fixes:
- Built-in exact BM25Okapi scorer (zero external community packages).
- Paginated Qdrant scroll for BM25 corpus (H-19).
- Thread-safe LRU + TTL + Redis `chat_version` validated BM25 cache.
- Pre-scoring `paper_ids` filtering on BM25.
- `chunk_id`-keyed RRF fusion (fixes silent collisions when headers repeat).
- True parallel multi-query RRF fusion when `ENABLE_MULTI_QUERY=True` (H-19).
- Stopword-clean query entity extraction for GraphRAG Neo4j lookup.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.constants import (
    BM25_FETCH_K,
    DENSE_FETCH_K,
    FINAL_TOP_K,
    RRF_K,
)
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.rag.bm25_index import (
    _BM25_MAX_CHATS,
    _BM25_TTL,
    _TOKEN_RE,
    _BM25Cache,
    _BM25Index,
    build_bm25_index,
    get_bm25_index,
)
from src.paperloom.rag.chunking import (
    dedupe_and_mmr_diversify,
    multi_query_variants,
)
from src.paperloom.rag.reranker import rerank_documents_with_scores
from src.paperloom.rag.retriever_graph import (
    _LEADING_STOPWORDS,
    _extract_query_entities,
    apply_ppr_boosts,
    balance_comparative_chunks,
    get_graph_context_and_boosts_impl,
    get_graph_context_impl,
    get_ppr_paper_boosts_impl,
    retrieve_community_summaries,
)
from src.paperloom.rag.vector_store import (
    async_search_with_score,
    scroll_chunks,
)
from src.paperloom.services.redis_service import get_chat_version
from src.paperloom.utils.custom_exception import CustomException
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_bm25_cache = _BM25Cache()


def _build_bm25(chat_id: str) -> _BM25Index:
    return build_bm25_index(chat_id, scroll_chunks)


async def _get_bm25(chat_id: str) -> _BM25Index:
    return await get_bm25_index(
        chat_id,
        cache=_bm25_cache,
        get_version_fn=get_chat_version,
        build_fn=_build_bm25,
    )


def _doc_key(doc: Document) -> str:
    cid = str((doc.metadata or {}).get("chunk_id") or "").strip()
    if cid:
        return cid
    pid = str((doc.metadata or {}).get("paper_id") or "")
    pg = str((doc.metadata or {}).get("page_number") or (doc.metadata or {}).get("page") or "")
    return f"{pid}:{pg}:{doc.page_content[:120]}"


def _rrf_fuse_lists(ranked_lists: Sequence[Sequence[Document]]) -> list[Document]:
    scores: dict[str, float] = {}
    doc_map: dict[str, Document] = {}
    for lst in ranked_lists:
        for rank, doc in enumerate(lst):
            key = _doc_key(doc)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_K + rank + 1)
            doc_map.setdefault(key, doc)
    return [doc_map[k] for k in sorted(scores, key=lambda k: scores[k], reverse=True)]


def _rrf_fuse(dense: list[tuple[Document, float]], bm25: list[Document]) -> list[Document]:
    return _rrf_fuse_lists([[d for d, _ in dense], bm25])


def _get_graph_context_and_boosts(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
) -> tuple[str, dict[str, float]]:
    return get_graph_context_and_boosts_impl(
        chat_id,
        query,
        alias_map=alias_map,
        extract_entities_fn=_extract_query_entities,
    )


def _get_graph_context(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
) -> str:
    return get_graph_context_impl(
        chat_id,
        query,
        alias_map=alias_map,
        extract_entities_fn=_extract_query_entities,
    )


def _get_ppr_paper_boosts(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Compute per-paper PPR boost scores `[0, 0.25]` aligning live retrieval with eval."""
    return get_ppr_paper_boosts_impl(
        chat_id,
        query,
        alias_map=alias_map,
        extract_entities_fn=_extract_query_entities,
    )


async def _hybrid_fetch(
    query: str,
    chat_id: str,
    paper_ids: list[str] | None = None,
    *,
    include_graph: bool = True,
    alias_map: dict[str, str] | None = None,
) -> tuple[list[Document], str]:
    try:
        bm25_obj = await _get_bm25(chat_id)
        dense_task = async_search_with_score(
            query, k=DENSE_FETCH_K, chat_id=chat_id, paper_ids=paper_ids, doc_type="chunk"
        )
        bm25_task = run_in_executor(bm25_obj.search, query, BM25_FETCH_K, paper_ids)
        if include_graph:
            graph_task = run_in_executor(
                lambda: _get_graph_context_and_boosts(chat_id, query, alias_map=alias_map)
            )
            dense_results, bm25_results, (graph_context, _boosts) = await asyncio.gather(
                dense_task, bm25_task, graph_task
            )
        else:
            dense_results, bm25_results = await asyncio.gather(dense_task, bm25_task)
            graph_context = ""
    except CustomException:
        logger.warning("[RETRIEVER] BM25 unavailable — falling back to dense + graph")
        dense_task = async_search_with_score(
            query, k=DENSE_FETCH_K, chat_id=chat_id, paper_ids=paper_ids, doc_type="chunk"
        )
        if include_graph:
            dense_results, (graph_context, _boosts) = await asyncio.gather(
                dense_task,
                run_in_executor(
                    lambda: _get_graph_context_and_boosts(chat_id, query, alias_map=alias_map)
                ),
            )
        else:
            dense_results = await dense_task
            graph_context = ""
        bm25_results = []

    logger.info(
        f"[RETRIEVER] dense={len(dense_results)} bm25={len(bm25_results)} "
        f"graph_triples={len(graph_context.splitlines()) if graph_context else 0} "
        f"paper_ids={paper_ids}"
    )
    return _rrf_fuse(dense_results, bm25_results), graph_context or ""


def _resolve_page_number(meta: dict[str, Any]) -> int:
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
    ranked_items: list[tuple[int, str, float]],
    fused: list[Document],
    graph_context: str,
) -> tuple[str, list[dict[str, Any]]]:
    sources: list[dict[str, Any]] = []
    formatted_chunks: list[str] = []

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


async def retrieve_graphrag_parts(
    query: str,
    chat_id: str,
    top_k: int = FINAL_TOP_K,
    paper_ids: list[str] | None = None,
    *,
    query_type: str = "factual",
    alias_map: dict[str, str] | None = None,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Return `(formatted_chunks_text, graph_context_text, sources)` with PPR chunk boost."""
    logger.info(f"[RETRIEVER] query={query!r} chat_id={chat_id} paper_ids={paper_ids}")

    graph_task = run_in_executor(
        lambda: _get_graph_context_and_boosts(chat_id, query, alias_map=alias_map)
    )
    if getattr(settings, "ENABLE_MULTI_QUERY", False):
        variants = multi_query_variants(query)
        bundles, (graph_context, ppr_boosts) = await asyncio.gather(
            asyncio.gather(
                *[
                    _hybrid_fetch(
                        v, chat_id, paper_ids=paper_ids, include_graph=False, alias_map=alias_map
                    )
                    for v in variants
                ]
            ),
            graph_task,
        )
        fused = _rrf_fuse_lists([docs for docs, _ in bundles if docs])
    else:
        (fused, _), (graph_context, ppr_boosts) = await asyncio.gather(
            _hybrid_fetch(
                query, chat_id, paper_ids=paper_ids, include_graph=False, alias_map=alias_map
            ),
            graph_task,
        )

    if not fused and not graph_context:
        logger.warning("[RETRIEVER] no documents found")
        return "", "", []

    texts = [d.page_content for d in fused]
    overfetch_k = max(top_k * 2, top_k) if settings.ENABLE_MMR_DIVERSIFY else top_k
    ranked_items = await run_in_executor(rerank_documents_with_scores, query, texts, overfetch_k)
    if graph_context and ranked_items and query_type != "factual" and ppr_boosts:
        ranked_items = apply_ppr_boosts(ranked_items, fused, ppr_boosts)

    if query_type == "comparative" and len(ranked_items) > top_k:
        ranked_items = balance_comparative_chunks(ranked_items, fused, top_k)
    elif settings.ENABLE_MMR_DIVERSIFY and len(ranked_items) > top_k:
        ranked_items = dedupe_and_mmr_diversify(
            ranked_items,
            top_k=top_k,
            lambda_mult=float(settings.MMR_LAMBDA),
        )
    else:
        ranked_items = ranked_items[:top_k]
    logger.info(f"[RETRIEVER] {len(ranked_items)} chunks after rerank/PPR/MMR")
    combined, sources = _build_sources_and_context(ranked_items, fused, "")
    return combined, graph_context, sources


async def retrieve_context_with_sources(
    query: str,
    chat_id: str,
    top_k: int = FINAL_TOP_K,
    paper_ids: list[str] | None = None,
    *,
    query_type: str = "factual",
    alias_map: dict[str, str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Retrieve context string plus structured per-chunk source provenance."""
    chunks_text, graph_context, sources = await retrieve_graphrag_parts(
        query,
        chat_id,
        top_k=top_k,
        paper_ids=paper_ids,
        query_type=query_type,
        alias_map=alias_map,
    )
    parts = [
        p
        for p in (
            chunks_text,
            f"### Knowledge Graph Context\n{graph_context}" if graph_context else "",
        )
        if p
    ]
    return "\n\n".join(parts), sources


async def retrieve_documents_async(
    query: str,
    chat_id: str,
    top_k: int = FINAL_TOP_K,
    paper_ids: list[str] | None = None,
) -> str:
    context, _ = await retrieve_context_with_sources(
        query=query,
        chat_id=chat_id,
        top_k=top_k,
        paper_ids=paper_ids,
    )
    return context


def invalidate_retriever_cache(chat_id: str | None = None) -> None:
    if chat_id:
        _bm25_cache.invalidate(chat_id)
    else:
        _bm25_cache.invalidate_all()


__all__ = [
    "CustomException",
    "_BM25Cache",
    "_BM25Index",
    "_BM25_MAX_CHATS",
    "_BM25_TTL",
    "_LEADING_STOPWORDS",
    "_TOKEN_RE",
    "_bm25_cache",
    "_build_bm25",
    "_build_sources_and_context",
    "_doc_key",
    "_extract_query_entities",
    "_get_bm25",
    "_get_graph_context",
    "_get_graph_context_and_boosts",
    "_get_ppr_paper_boosts",
    "_hybrid_fetch",
    "_resolve_page_number",
    "_rrf_fuse",
    "_rrf_fuse_lists",
    "apply_ppr_boosts",
    "async_search_with_score",
    "balance_comparative_chunks",
    "get_chat_version",
    "invalidate_retriever_cache",
    "rerank_documents_with_scores",
    "retrieve_community_summaries",
    "retrieve_context_with_sources",
    "retrieve_documents_async",
    "retrieve_graphrag_parts",
    "scroll_chunks",
    "time",
]
