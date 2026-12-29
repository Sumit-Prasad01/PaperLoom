"""Scoped async repository for chats and messages (no eager message load on polls)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, List, Optional

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.database.models import Chat, Message


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


async def create_chat(
    db: AsyncSession,
    user_id: str,
    title: str = "New Chat",
    llm_id: str = "qwen3.5:4b",
    allow_search: bool = False,
) -> Chat:
    chat = Chat(
        user_id=uuid.UUID(str(user_id)),
        title=(title or "New Chat").strip()[:255],
        llm_id=llm_id or "qwen3.5:4b",
        allow_search=bool(allow_search),
    )
    db.add(chat)
    await db.commit()
    await db.refresh(chat)
    return chat


async def get_user_chats(db: AsyncSession, user_id: str) -> List[Chat]:
    stmt = (
        select(Chat)
        .where(Chat.user_id == uuid.UUID(str(user_id)), Chat.is_deleted.is_(False))
        .order_by(Chat.updated_at.desc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def get_chat(
    db: AsyncSession,
    chat_id: str,
    user_id: Optional[str] = None,
) -> Optional[Chat]:
    """Fetch a single non-deleted chat without eagerly loading all messages (fixes M-06)."""
    conditions: List[Any] = [Chat.id == uuid.UUID(str(chat_id)), Chat.is_deleted.is_(False)]
    if user_id is not None:
        conditions.append(Chat.user_id == uuid.UUID(str(user_id)))
    stmt = select(Chat).where(*conditions)
    return (await db.execute(stmt)).scalar_one_or_none()


async def update_chat_title(
    db: AsyncSession,
    chat_id: str,
    title: str,
    user_id: Optional[str] = None,
) -> None:
    conditions: List[Any] = [Chat.id == uuid.UUID(str(chat_id)), Chat.is_deleted.is_(False)]
    if user_id is not None:
        conditions.append(Chat.user_id == uuid.UUID(str(user_id)))
    await db.execute(
        update(Chat).where(*conditions).values(title=title[:255], updated_at=_utcnow())
    )
    await db.commit()


async def update_chat_settings(
    db: AsyncSession,
    chat_id: str,
    *,
    title: Optional[str] = None,
    llm_id: Optional[str] = None,
    allow_search: Optional[bool] = None,
    user_id: Optional[str] = None,
) -> Optional[Chat]:
    values: dict[str, Any] = {"updated_at": _utcnow()}
    if title is not None:
        values["title"] = title.strip()[:255] or "New Chat"
    if llm_id is not None:
        values["llm_id"] = llm_id
    if allow_search is not None:
        values["allow_search"] = bool(allow_search)

    conditions: List[Any] = [Chat.id == uuid.UUID(str(chat_id)), Chat.is_deleted.is_(False)]
    if user_id is not None:
        conditions.append(Chat.user_id == uuid.UUID(str(user_id)))
    await db.execute(update(Chat).where(*conditions).values(**values))
    await db.commit()
    return await get_chat(db, chat_id, user_id=user_id)


async def delete_chat(db: AsyncSession, chat_id: str, user_id: str) -> bool:
    """Hard-delete chat row (cascades all messages/papers/jobs cleanly — matches store purge)."""
    chat = await get_chat(db, chat_id, user_id=user_id)
    if not chat:
        return False
    await db.delete(chat)
    await db.commit()
    return True


async def save_message(
    db: AsyncSession,
    chat_id: str,
    role: str,
    content: str,
    confidence: Optional[float] = None,
    source: Optional[str] = None,
    sources: Optional[List[dict]] = None,
) -> Message:
    msg = Message(
        chat_id=uuid.UUID(str(chat_id)),
        role=role,
        content=content,
        confidence=confidence,
        source=source,
        sources=list(sources or []),
    )
    db.add(msg)
    await db.execute(
        update(Chat).where(Chat.id == uuid.UUID(str(chat_id))).values(updated_at=_utcnow())
    )
    await db.commit()
    await db.refresh(msg)
    return msg


async def get_chat_messages(db: AsyncSession, chat_id: str) -> List[Message]:
    stmt = (
        select(Message)
        .where(Message.chat_id == uuid.UUID(str(chat_id)))
        .order_by(Message.created_at.asc())
    )
    return list((await db.execute(stmt)).scalars().all())
