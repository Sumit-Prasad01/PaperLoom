"""Chat CRUD + PDF-only QA messaging & incremental SSE streaming endpoints."""

from __future__ import annotations

import json
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import enforce_rate_limit, get_current_user, get_owned_chat
from api.schemas import ChatCreateRequest, ChatMessageRequest, ChatUpdateRequest
from src.paperloom.database.engine import AsyncSessionLocal, get_db
from src.paperloom.database.repos.jobs import get_latest_jobs_for_chats
from src.paperloom.database.repos.workspaces import (
    create_chat,
    delete_chat,
    get_user_chats,
    update_chat_settings,
)
from src.paperloom.services.chat_service import (
    delete_chat_session,
    load_chat_history,
    process_chat,
    stream_chat_events,
)
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.observability import chat_id_var

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["chats"])


@router.post("", status_code=201)
async def create_new_chat(
    req: ChatCreateRequest,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chat = await create_chat(db, str(user["sub"]), req.title, req.llm_id)
    return {
        "id": str(chat.id),
        "title": chat.title,
        "llm_id": chat.llm_id,
        "created_at": str(chat.created_at),
    }


@router.get("")
async def list_chats(
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chats = await get_user_chats(db, str(user["sub"]))
    chat_ids = [str(c.id) for c in chats]
    ingest_jobs = await get_latest_jobs_for_chats(db, chat_ids, "ingest")
    analyze_jobs = await get_latest_jobs_for_chats(db, chat_ids, "analyze")
    out = []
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


@router.get("/{chat_id}/history")
async def get_history(
    chat_id: uuid.UUID,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    return await load_chat_history(str(chat_id), db)


@router.patch("/{chat_id}")
async def update_chat_route(
    chat_id: uuid.UUID,
    req: ChatUpdateRequest,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    updated = await update_chat_settings(
        db,
        str(chat_id),
        title=req.title,
        llm_id=req.llm_id,
        user_id=str(user["sub"]),
    )
    if not updated:
        raise HTTPException(404, "Chat not found.")
    return {
        "message": "Updated.",
        "id": str(updated.id),
        "title": updated.title,
        "llm_id": updated.llm_id,
        "updated_at": str(updated.updated_at),
    }


@router.delete("/{chat_id}")
async def remove_chat(
    chat_id: uuid.UUID,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    cid = str(chat_id)
    chat_id_var.set(cid)
    ok = await delete_chat(db, cid, str(user["sub"]))
    if not ok:
        raise HTTPException(404, "Chat not found.")
    cleanup = await delete_chat_session(cid)
    return {"message": "Deleted.", "cleanup_warnings": cleanup.get("failures") or []}


@router.post("/{chat_id}/message")
async def send_message(
    chat_id: uuid.UUID,
    req: ChatMessageRequest,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(
        request, "chat_message", limit=20, window_seconds=60, subject=str(user.get("sub") or "")
    )
    await get_owned_chat(db, chat_id, user)
    return await process_chat(
        chat_id=str(chat_id),
        user_message=req.message,
        llm_id=req.llm_id,
        db=db,
    )


@router.post("/{chat_id}/stream")
async def stream_message(
    chat_id: uuid.UUID,
    req: ChatMessageRequest,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
):
    await enforce_rate_limit(
        request, "chat_message", limit=20, window_seconds=60, subject=str(user.get("sub") or "")
    )
    cid = str(chat_id)
    async with AsyncSessionLocal() as check_db:
        await get_owned_chat(check_db, chat_id, user)

    async def _events():
        try:
            async with AsyncSessionLocal() as stream_db:
                async for item in stream_chat_events(
                    chat_id=cid,
                    user_message=req.message,
                    llm_id=req.llm_id,
                    db=stream_db,
                ):
                    if isinstance(item, dict):
                        yield f"event: {item.get('type', 'sources')}\ndata: {json.dumps(item)}\n\n"
                    elif item:
                        yield f"data: {json.dumps({'delta': item})}\n\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception(f"[STREAM] error for chat_id={cid}: {exc}")
            yield f"event: error\ndata: {json.dumps({'detail': 'Stream error.'})}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
