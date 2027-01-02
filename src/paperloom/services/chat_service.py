"""Chat service: PG-backed history, PDF-only QA orchestration, streaming, and idempotent cleanup."""

from __future__ import annotations

import asyncio
import os
import shutil
from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.config.settings import settings
from src.paperloom.constants import BASE_DIR, MAX_HISTORY, MAX_Q_CHARS
from src.paperloom.database.repos.workspaces import get_chat_messages, save_message
from src.paperloom.rag.qa import (
    invalidate_qa_cache,
    run_qa_system,
    sanitize_citations,
    stream_qa_with_sources,
)
from src.paperloom.rag.retriever import invalidate_retriever_cache
from src.paperloom.rag.vector_store import async_delete_by_chat
from src.paperloom.services.redis_service import bump_chat_version
from src.paperloom.utils.logger import get_logger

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


async def _load_history_context(db: AsyncSession, chat_id: str) -> str:
    rows = await get_chat_messages(db, chat_id)
    return _build_history([{"role": m.role, "content": m.content} for m in rows])


async def process_chat(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession | None = None,
) -> dict[str, Any]:
    from src.paperloom.database.engine import AsyncSessionLocal

    clean_msg = user_message.strip()[:MAX_Q_CHARS]
    if db is not None:
        history = await _load_history_context(db, chat_id)
        await save_message(db, chat_id, "user", clean_msg)
    else:
        async with AsyncSessionLocal() as pre_db:
            history = await _load_history_context(pre_db, chat_id)
            await save_message(pre_db, chat_id, "user", clean_msg)
    logger.info(f"[CHAT] chat_id={chat_id} query={clean_msg!r}")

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
        return {
            "answer": "Unable to generate an answer right now.",
            "source": "error",
            "confidence": 0.0,
            "sources": [],
            "abstained": False,
        }

    answer = str(result.get("answer") or "")
    sources = list(result.get("sources") or [])
    qtype = str(result.get("query_type") or "") or None
    if db is not None:
        await save_message(
            db,
            chat_id,
            "assistant",
            answer,
            source=str(result.get("source") or ""),
            confidence=float(result.get("confidence") or 0.0),
            sources=sources,
            query_type=qtype,
        )
    else:
        async with AsyncSessionLocal() as post_db:
            await save_message(
                post_db,
                chat_id,
                "assistant",
                answer,
                source=str(result.get("source") or ""),
                confidence=float(result.get("confidence") or 0.0),
                sources=sources,
                query_type=qtype,
            )
    return result


async def stream_chat_events(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession | None = None,
) -> AsyncIterator[str | dict[str, Any]]:
    """Persist user message, stream tokens incrementally, persist reply with query_type.

    When ``db`` is ``None`` (default for SSE routes, F-15), short-lived sessions are opened only
    around the initial history load/user-message write and final assistant write so no DB pool
    connection is held idle while tokens stream.
    """
    from src.paperloom.database.engine import AsyncSessionLocal

    clean_msg = user_message.strip()[:MAX_Q_CHARS]
    if db is not None:
        history = await _load_history_context(db, chat_id)
        await save_message(db, chat_id, "user", clean_msg)
    else:
        async with AsyncSessionLocal() as pre_db:
            history = await _load_history_context(pre_db, chat_id)
            await save_message(pre_db, chat_id, "user", clean_msg)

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
            if isinstance(item, dict) and item.get("type") == "error":
                raw_detail = str(item.get("detail") or item.get("error") or "Stream error.")
                logger.warning(f"[CHAT STREAM] upstream error event: {raw_detail}")
                yield {"type": "error", "detail": "Stream error."}
                return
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
        yield {"type": "error", "detail": "Stream error."}
        return

    if full:
        full = sanitize_citations(full.strip(), len(sources))
        if db is not None:
            await save_message(
                db,
                chat_id,
                "assistant",
                full,
                source="stream",
                confidence=float(confidence),
                sources=sources,
                query_type=query_type or None,
            )
        else:
            async with AsyncSessionLocal() as post_db:
                await save_message(
                    post_db,
                    chat_id,
                    "assistant",
                    full,
                    source="stream",
                    confidence=float(confidence),
                    sources=sources,
                    query_type=query_type or None,
                )
    yield {
        "type": "sources",
        "sources": sources,
        "answer": full,
        "confidence": confidence,
        "abstained": abstained,
        "query_type": query_type,
    }


async def load_chat_history(chat_id: str, db: AsyncSession) -> list[dict[str, Any]]:
    msgs = await get_chat_messages(db, chat_id)
    return [
        {
            "id": str(m.id),
            "role": m.role,
            "content": m.content,
            "source": m.source,
            "query_type": m.query_type,
            "confidence": m.confidence,
            "sources": list(m.sources or []),
        }
        for m in msgs
    ]


def _safe_chat_dir(chat_id: str) -> str | None:
    raw = str(chat_id or "")
    if not raw or "\x00" in raw or os.path.basename(raw.replace("\\", "/")) != raw:
        return None
    base_real = os.path.realpath(BASE_DIR)
    chat_dir = os.path.realpath(os.path.join(base_real, raw))
    try:
        in_base = os.path.commonpath([base_real, chat_dir]) == base_real
    except ValueError:
        return None
    if not in_base or chat_dir == base_real:
        return None
    return chat_dir


async def delete_chat_session(chat_id: str) -> dict[str, list[str]]:
    """Best-effort idempotent cleanup across Redis, caches, Qdrant, Neo4j, and local files."""
    from src.paperloom.knowledge_graph.store import Neo4jService

    failures: list[str] = []

    async def _safe_qdrant() -> None:
        try:
            await async_delete_by_chat(chat_id)
        except Exception as exc:  # noqa: BLE001
            failures.append("qdrant:error" if settings.is_production else f"qdrant:{exc}")
            logger.warning(f"[CHAT DELETE] Qdrant cleanup failed for chat_id={chat_id}: {exc}")

    async def _safe_graph() -> None:
        try:
            ok = await asyncio.to_thread(Neo4jService().delete_chat_graph, chat_id)
            if not ok:
                failures.append("neo4j:returned_false")
                logger.warning(f"[CHAT DELETE] Neo4j reported failure for chat_id={chat_id}")
        except Exception as exc:  # noqa: BLE001
            failures.append("neo4j:error" if settings.is_production else f"neo4j:{exc}")
            logger.warning(f"[CHAT DELETE] Neo4j cleanup failed for chat_id={chat_id}: {exc}")

    await asyncio.gather(
        bump_chat_version(chat_id),
        asyncio.to_thread(invalidate_qa_cache, chat_id),
        asyncio.to_thread(invalidate_retriever_cache, chat_id),
        _safe_qdrant(),
        _safe_graph(),
    )
    chat_dir = _safe_chat_dir(chat_id)
    if chat_dir is None:
        failures.append("disk:invalid_chat_dir")
        logger.warning(f"[CHAT DELETE] Refused unsafe chat_dir for chat_id={chat_id}")
        return {"failures": failures}
    try:
        if await asyncio.to_thread(os.path.exists, chat_dir):
            await asyncio.to_thread(shutil.rmtree, chat_dir)
    except OSError as exc:
        failures.append("disk:error" if settings.is_production else f"disk:{exc}")
        logger.warning(f"[CHAT DELETE] Disk cleanup failed for chat_id={chat_id}: {exc}")
    return {"failures": failures}
