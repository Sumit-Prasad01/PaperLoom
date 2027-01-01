"""Thin QA and streaming service facade delegating to chat_service."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.services.chat_service import (
    load_chat_history,
    process_chat,
    stream_chat_events,
)


async def answer_question(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession,
) -> dict[str, Any]:
    return await process_chat(chat_id=chat_id, user_message=user_message, llm_id=llm_id, db=db)


async def stream_answer_events(
    chat_id: str,
    user_message: str,
    llm_id: str,
    db: AsyncSession | None = None,
) -> AsyncIterator[str | dict[str, Any]]:
    async for event in stream_chat_events(
        chat_id=chat_id,
        user_message=user_message,
        llm_id=llm_id,
        db=db,
    ):
        yield event


async def get_history(chat_id: str, db: AsyncSession) -> list[dict[str, Any]]:
    return await load_chat_history(chat_id, db)
