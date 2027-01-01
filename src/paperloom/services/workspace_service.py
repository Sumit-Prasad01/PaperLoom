"""Thin workspace service facade for CRUD, settings updates, and job status listing."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.repos.jobs import get_latest_jobs_for_chats
from src.paperloom.database.repos.workspaces import (
    create_chat,
    delete_chat,
    get_user_chats,
    update_chat_settings,
)
from src.paperloom.services.chat_service import delete_chat_session


async def create_workspace(
    db: AsyncSession,
    user_id: str,
    title: str,
    llm_id: str,
) -> dict[str, Any]:
    chat = await create_chat(db, user_id, title, llm_id)
    return {
        "id": str(chat.id),
        "title": chat.title,
        "llm_id": chat.llm_id,
        "created_at": str(chat.created_at),
    }


async def list_workspaces_with_status(
    db: AsyncSession,
    user_id: str,
) -> list[dict[str, Any]]:
    chats = await get_user_chats(db, user_id)
    chat_ids = [str(c.id) for c in chats]
    ingest_jobs = await get_latest_jobs_for_chats(db, chat_ids, "ingest")
    analyze_jobs = await get_latest_jobs_for_chats(db, chat_ids, "analyze")
    out: list[dict[str, Any]] = []
    for c in chats:
        cid = str(c.id)
        ij = ingest_jobs.get(cid)
        aj = analyze_jobs.get(cid)
        out.append(
            {
                "id": cid,
                "title": c.title,
                "llm_id": c.llm_id,
                "updated_at": str(c.updated_at),
                "ingest_status": ij.status if ij else None,
                "analysis_status": aj.status if aj else None,
            }
        )
    return out


async def update_workspace(
    db: AsyncSession,
    chat_id: str,
    user_id: str,
    *,
    title: str | None = None,
    llm_id: str | None = None,
) -> dict[str, Any] | None:
    updated = await update_chat_settings(db, chat_id, title=title, llm_id=llm_id, user_id=user_id)
    if not updated:
        return None
    return {
        "message": "Updated.",
        "id": str(updated.id),
        "title": updated.title,
        "llm_id": updated.llm_id,
        "updated_at": str(updated.updated_at),
    }


async def delete_workspace(
    db: AsyncSession,
    chat_id: str,
    user_id: str,
) -> tuple[bool, list[str]]:
    ok = await delete_chat(db, chat_id, user_id)
    if not ok:
        return False, []
    cleanup = await delete_chat_session(chat_id)
    return True, list(cleanup.get("failures") or [])
