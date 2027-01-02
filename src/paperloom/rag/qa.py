"""PDF-only RAG QA system with incremental Ollama streaming and honest confidence."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.constants import RAG_TIMEOUT
from src.paperloom.infra.ollama_client import ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.rag import retriever as _retriever
from src.paperloom.rag.qa_context import (
    _BUDGET_ALLOCATIONS,
    _GRAPH_SECTION_MARKER,
    ABSTENTION_MESSAGE,
    QA_ERROR_MESSAGE,
    _build_prompt,
    _cache_key,
    _clip_chunk_blocks,
    _compute_confidence,
    _dedupe_lines,
    _format_answer,
    _format_gap_item,
    _get_chat_entities_for_routing,
    _get_paper_context,
    _norm_dedupe_line,
    _split_rag_and_graph,
    assemble_budgeted_context,
    sanitize_citations,
    should_abstain,
)
from src.paperloom.rag.retriever import (
    retrieve_community_summaries,
    retrieve_context_with_sources,
)
from src.paperloom.rag.router import route_query
from src.paperloom.services.redis_service import get_chat_version
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_CACHE_TTL = 300.0
_MAX_CACHE_SIZE = 256
_answer_cache: dict[str, tuple[dict[str, Any], float]] = {}


async def _gather_context(
    retrieval_query: str,
    chat_id: str,
    paper_ids: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]], str]:
    try:
        rag_task = asyncio.wait_for(
            retrieve_context_with_sources(retrieval_query, chat_id, paper_ids=paper_ids),
            timeout=RAG_TIMEOUT,
        )
        ctx_task = asyncio.wait_for(_get_paper_context(chat_id), timeout=5.0)
        rag_res, paper_ctx = await asyncio.gather(rag_task, ctx_task, return_exceptions=True)
        if isinstance(rag_res, BaseException):
            logger.warning(f"[QA] retrieval error: {rag_res}")
            rag_text, sources = "", []
        else:
            rag_text, sources = rag_res
        if isinstance(paper_ctx, BaseException):
            logger.warning(f"[QA] paper context error: {paper_ctx}")
            paper_ctx = ""
        return rag_text or "", list(sources or []), str(paper_ctx or "")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[QA] gather failed: {exc}")
        return "", [], ""


async def _gather_graphrag_context(
    retrieval_query: str,
    chat_id: str,
    *,
    paper_ids: list[str] | None = None,
    query_type: str = "factual",
    alias_map: dict[str, str] | None = None,
) -> tuple[str, str, list[dict[str, Any]], str]:
    """Fetch `(chunks_text, graph_context, sources, paper_context)` directly."""
    try:
        rag_task = asyncio.wait_for(
            _retriever.retrieve_graphrag_parts(
                retrieval_query,
                chat_id,
                paper_ids=paper_ids,
                query_type=query_type,
                alias_map=alias_map,
            ),
            timeout=RAG_TIMEOUT,
        )
        ctx_task = asyncio.wait_for(_get_paper_context(chat_id), timeout=5.0)
        rag_res, paper_ctx = await asyncio.gather(rag_task, ctx_task, return_exceptions=True)
        if isinstance(rag_res, BaseException):
            logger.warning(f"[QA] retrieval error: {rag_res}")
            chunks_text, graph_ctx, sources = "", "", []
        else:
            chunks_text, graph_ctx, sources = rag_res
        if isinstance(paper_ctx, BaseException):
            logger.warning(f"[QA] paper context error: {paper_ctx}")
            paper_ctx = ""
        return chunks_text or "", graph_ctx or "", list(sources or []), str(paper_ctx or "")
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[QA] gather failed: {exc}")
        return "", "", [], ""


async def _fetch_optional_communities(query: str, chat_id: str, query_type: str) -> str:
    if query_type not in ("thematic", "comparative", "summary_or_gap"):
        return ""
    try:
        return await asyncio.wait_for(
            retrieve_community_summaries(
                query,
                chat_id,
                top_k=4,
                fetch_all=(query_type == "thematic"),
            ),
            timeout=8.0,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[QA] community retrieval error: {exc}")
        return ""


async def run_qa_system(
    query: str,
    chat_id: str,
    llm_id: str | None = None,
    *,
    raw_user_message: str | None = None,
    history_context: str = "",
    paper_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Answer a question strictly from the chat's uploaded PDFs with GraphRAG routing."""
    question = (raw_user_message or query or "").strip()
    known_entities, alias_map = await _get_chat_entities_for_routing(chat_id)
    decision = route_query(question, known_entities=known_entities)
    model = (llm_id or settings.OLLAMA_MODEL).strip()
    version = await get_chat_version(chat_id)
    key = _cache_key(
        chat_id,
        version,
        model,
        f"{decision.query_type}:{question}|{history_context}|{paper_ids or ''}",
    )

    now = time.monotonic()
    entry = _answer_cache.get(key)
    if entry and (now - entry[1]) < _CACHE_TTL:
        logger.info("[QA] cache hit")
        return {**entry[0], "cached": True}

    (chunks_text, graph_ctx, sources, paper_context), comm_ctx = await asyncio.gather(
        _gather_graphrag_context(
            question,
            chat_id,
            paper_ids=paper_ids,
            query_type=decision.query_type,
            alias_map=alias_map,
        ),
        _fetch_optional_communities(question, chat_id, decision.query_type),
    )
    if not chunks_text and not paper_context and not graph_ctx and not comm_ctx:
        return {
            "answer": "No relevant information found in the uploaded PDFs.",
            "source": "none",
            "confidence": 0.1,
            "sources": [],
            "abstained": False,
            "query_type": decision.query_type,
        }

    buckets = assemble_budgeted_context(
        query_type=decision.query_type,
        chunks_text=chunks_text,
        graph_context=graph_ctx,
        community_context=comm_ctx,
        paper_context=paper_context,
    )
    prompt = _build_prompt(
        question,
        buckets["chunks"],
        buckets["analysis"],
        history_context=history_context,
        graph_context=buckets["graph"],
        community_context=buckets["communities"],
        query_type=decision.query_type,
    )
    try:
        msg = await ollama_client.chat(prompt, model=model, priority=Priority.QA)
        answer = sanitize_citations(_format_answer(msg.content), len(sources))
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[QA] Ollama chat failed: {exc}")
        return {
            "answer": QA_ERROR_MESSAGE,
            "source": "error",
            "confidence": 0.0,
            "sources": sources,
            "abstained": False,
            "query_type": decision.query_type,
            "generation_failed": True,
        }

    confidence = _compute_confidence(
        question,
        f"{buckets['chunks']} {buckets['graph']} {buckets['communities']}".strip(),
        buckets["analysis"],
        sources=sources,
    )
    abstained = False
    if should_abstain(confidence):
        answer = ABSTENTION_MESSAGE
        abstained = True

    result: dict[str, Any] = {
        "answer": answer,
        "source": (
            "rag" if chunks_text else ("graphrag" if (graph_ctx or comm_ctx) else "paper_analysis")
        ),
        "confidence": confidence,
        "sources": sources,
        "abstained": abstained,
        "query_type": decision.query_type,
    }

    if not abstained and len(answer) > 80:
        if len(_answer_cache) >= _MAX_CACHE_SIZE:
            expired = [k for k, (_, ts) in _answer_cache.items() if now - ts >= _CACHE_TTL]
            for k in expired:
                del _answer_cache[k]
            if len(_answer_cache) >= _MAX_CACHE_SIZE:
                oldest = min(_answer_cache, key=lambda k: _answer_cache[k][1])
                del _answer_cache[oldest]
        _answer_cache[key] = (result, now)
    return result


async def stream_qa_with_sources(
    query: str,
    chat_id: str,
    llm_id: str | None = None,
    *,
    raw_user_message: str | None = None,
    history_context: str = "",
    paper_ids: list[str] | None = None,
) -> AsyncIterator[str | dict[str, Any]]:
    """Yield incremental tokens from Ollama and finish with `{"type": "sources", ...}`."""
    question = (raw_user_message or query or "").strip()
    known_entities, alias_map = await _get_chat_entities_for_routing(chat_id)
    decision = route_query(question, known_entities=known_entities)
    model = (llm_id or settings.OLLAMA_MODEL).strip()
    (chunks_text, graph_ctx, sources, paper_context), comm_ctx = await asyncio.gather(
        _gather_graphrag_context(
            question,
            chat_id,
            paper_ids=paper_ids,
            query_type=decision.query_type,
            alias_map=alias_map,
        ),
        _fetch_optional_communities(question, chat_id, decision.query_type),
    )

    if not chunks_text and not paper_context and not graph_ctx and not comm_ctx:
        yield "No relevant information found in the uploaded PDFs."
        yield {
            "type": "sources",
            "sources": [],
            "confidence": 0.1,
            "abstained": False,
            "query_type": decision.query_type,
        }
        return

    buckets = assemble_budgeted_context(
        query_type=decision.query_type,
        chunks_text=chunks_text,
        graph_context=graph_ctx,
        community_context=comm_ctx,
        paper_context=paper_context,
    )
    confidence = _compute_confidence(
        question,
        f"{buckets['chunks']} {buckets['graph']} {buckets['communities']}".strip(),
        buckets["analysis"],
        sources=sources,
    )
    if should_abstain(confidence):
        yield ABSTENTION_MESSAGE
        yield {
            "type": "sources",
            "sources": sources,
            "confidence": confidence,
            "abstained": True,
            "query_type": decision.query_type,
        }
        return

    prompt = _build_prompt(
        question,
        buckets["chunks"],
        buckets["analysis"],
        history_context=history_context,
        graph_context=buckets["graph"],
        community_context=buckets["communities"],
        query_type=decision.query_type,
    )
    try:
        async for chunk in ollama_client.stream_chat(prompt, model=model, priority=Priority.QA):
            if chunk.content:
                yield chunk.content
    except Exception as exc:  # noqa: BLE001
        logger.error(f"[QA] stream failed: {exc}")
        yield {"type": "error", "detail": QA_ERROR_MESSAGE, "query_type": decision.query_type}
        return

    yield {
        "type": "sources",
        "sources": sources,
        "confidence": confidence,
        "abstained": False,
        "query_type": decision.query_type,
    }


async def stream_qa(
    query: str,
    chat_id: str,
    llm_id: str | None = None,
    *,
    raw_user_message: str | None = None,
    history_context: str = "",
    paper_ids: list[str] | None = None,
) -> AsyncIterator[str]:
    async for item in stream_qa_with_sources(
        query,
        chat_id,
        llm_id=llm_id,
        raw_user_message=raw_user_message,
        history_context=history_context,
        paper_ids=paper_ids,
    ):
        if isinstance(item, str):
            yield item


def invalidate_qa_cache(chat_id: str | None = None) -> None:
    if chat_id:
        prefix = f"{chat_id}:"
        for k in [k for k in _answer_cache if k.startswith(prefix)]:
            del _answer_cache[k]
    else:
        _answer_cache.clear()


__all__ = [
    "ABSTENTION_MESSAGE",
    "QA_ERROR_MESSAGE",
    "_BUDGET_ALLOCATIONS",
    "_CACHE_TTL",
    "_GRAPH_SECTION_MARKER",
    "_MAX_CACHE_SIZE",
    "_answer_cache",
    "_build_prompt",
    "_cache_key",
    "_clip_chunk_blocks",
    "_compute_confidence",
    "_dedupe_lines",
    "_fetch_optional_communities",
    "_format_answer",
    "_format_gap_item",
    "_gather_context",
    "_gather_graphrag_context",
    "_get_chat_entities_for_routing",
    "_get_paper_context",
    "_norm_dedupe_line",
    "_split_rag_and_graph",
    "assemble_budgeted_context",
    "asyncio",
    "get_chat_version",
    "invalidate_qa_cache",
    "ollama_client",
    "retrieve_community_summaries",
    "retrieve_context_with_sources",
    "run_qa_system",
    "sanitize_citations",
    "should_abstain",
    "stream_qa",
    "stream_qa_with_sources",
    "time",
]
