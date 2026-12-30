"""Chat service: history assembly, PDF-only QA orchestration, streaming, and full cleanup."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.constants import BASE_DIR, MAX_HISTORY, MAX_Q_CHARS
from src.research_intelligence_system.database.chat_repository import (
    get_chat_messages,
    save_message,
)
from src.research_intelligence_system.rag.qa import (
    invalidate_qa_cache,
    run_qa_system,
    sanitize_citations,
    stream_qa_with_sources,
)
from src.research_intelligence_system.rag.retriever import invalidate_retriever_cache
from src.research_intelligence_system.rag.vector_store import async_delete_by_chat
from src.research_intelligence_system.services.redis_service import (
    bump_chat_version,
    clear_memory,
    get_memory,
    push_message,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)


def _build_history(messages: list[dict[str, Any]]) -> str:
    """Keep the most recent QA turns trimmed to avoid token bloat."""
    recent = messages[-MAX_HISTORY:]
    parts: list[str] = []
    for m in recent:
        content = str(m.get("content") or "").strip()
        if not content:
            continue
        role = str(m.get("role") or "").upper()
        if role == "ASSISTANT" and len(content) > 300:
            content = content[:300] + "…"
        parts.append(f"{role}: {content}")
    return "\n".join(parts)


async def process_chat(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession,
) -> dict[str, Any]:
    clean_msg = user_message.strip()[:MAX_Q_CHARS]
    memory = await get_memory(chat_id)
    history = _build_history(memory)

    logger.info(f"[CHAT] chat_id={chat_id} query={clean_msg!r}")

    await asyncio.gather(
        push_message(chat_id, "user", clean_msg),
        save_message(db, chat_id, "user", clean_msg),
    )

    try:
        result = await run_qa_system(
            query=clean_msg,
            chat_id=chat_id,
            llm_id=llm_id,
            raw_user_message=clean_msg,
            history_context=history,
        )
    except Exception:
        logger.exception("[CHAT] QA failed")
        result = {
            "answer": "Something went wrong.",
            "source": "error",
            "confidence": 0.0,
            "sources": [],
            "abstained": False,
        }

    answer = str(result.get("answer") or "")
    sources = list(result.get("sources") or [])

    await asyncio.gather(
        push_message(chat_id, "assistant", answer),
        save_message(
            db,
            chat_id,
            "assistant",
            answer,
            source=str(result.get("source") or ""),
            confidence=float(result.get("confidence") or 0.0),
            sources=sources,
        ),
    )
    return result


async def stream_chat_events(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession,
) -> AsyncIterator[str | dict[str, Any]]:
    """Persist user message, stream tokens incrementally, persist reply, emit sources payload."""
    clean_msg = user_message.strip()[:MAX_Q_CHARS]
    memory = await get_memory(chat_id)
    history = _build_history(memory)

    await asyncio.gather(
        push_message(chat_id, "user", clean_msg),
        save_message(db, chat_id, "user", clean_msg),
    )

    full = ""
    sources: list[dict[str, Any]] = []
    confidence = 0.0
    abstained = False
    query_type = ""
    try:
        async for item in stream_qa_with_sources(
            query=clean_msg,
            chat_id=chat_id,
            llm_id=llm_id,
            raw_user_message=clean_msg,
            history_context=history,
        ):
            if isinstance(item, dict) and item.get("type") == "sources":
                sources = list(item.get("sources") or [])
                confidence = float(item.get("confidence") or 0.0)
                abstained = bool(item.get("abstained", False))
                query_type = str(item.get("query_type") or "")
            elif isinstance(item, str) and item:
                full += item
                yield item
    except Exception:
        logger.exception("[CHAT STREAM] failed")
        yield "Something went wrong."

    if full:
        full = sanitize_citations(full.strip(), len(sources))
        await asyncio.gather(
            push_message(chat_id, "assistant", full),
            save_message(
                db,
                chat_id,
                "assistant",
                full,
                source="stream",
                confidence=float(confidence),
                sources=sources,
            ),
        )
    yield {
        "type": "sources",
        "sources": sources,
        "answer": full,
        "confidence": confidence,
        "abstained": abstained,
        "query_type": query_type,
    }


async def stream_chat(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession,
) -> AsyncIterator[str]:
    async for item in stream_chat_events(
        chat_id=chat_id,
        user_message=user_message,
        llm_id=llm_id,
        db=db,
    ):
        if isinstance(item, str):
            yield item


async def load_chat_history(chat_id: str, db: AsyncSession) -> list[dict[str, Any]]:
    msgs = await get_chat_messages(db, chat_id)
    return [
        {
            "role": m.role,
            "content": m.content,
            "source": m.source,
            "confidence": m.confidence,
            "sources": getattr(m, "sources", None) or [],
        }
        for m in msgs
    ]


async def delete_chat_session(chat_id: str) -> None:
    from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder

    async def _safe_delete_graph() -> None:
        try:
            ok = await GraphBuilder().delete_chat_graph(chat_id)
            if not ok:
                logger.warning(f"[CHAT DELETE] Neo4j reported failure for chat_id={chat_id}")
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[CHAT DELETE] Neo4j cleanup failed for chat_id={chat_id}: {exc}")

    await asyncio.gather(
        bump_chat_version(chat_id),
        clear_memory(chat_id),
        asyncio.to_thread(invalidate_qa_cache, chat_id),
        asyncio.to_thread(invalidate_retriever_cache, chat_id),
        async_delete_by_chat(chat_id),
        _safe_delete_graph(),
    )
    chat_dir = os.path.join(BASE_DIR, str(chat_id))
    if await asyncio.to_thread(os.path.exists, chat_dir):
        await asyncio.to_thread(shutil.rmtree, chat_dir)
