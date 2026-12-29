"""Shared FastAPI dependencies: proxy-safe IP, rate limiting, JWT auth, chat ownership."""

from __future__ import annotations

import hashlib
import uuid
from typing import Optional

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.database.chat_repository import get_chat
from src.research_intelligence_system.database.models import Chat
from src.research_intelligence_system.services.auth_service import decode_token
from src.research_intelligence_system.services.redis_service import check_rate_limit
from src.research_intelligence_system.utils.observability import chat_id_var, user_id_var

security = HTTPBearer()


def get_client_ip(request: Request) -> str:
    """Only trust `X-Forwarded-For` when the immediate peer is in `TRUSTED_PROXIES` (H-07)."""
    peer = request.client.host if request.client else "unknown"
    trusted = settings.trusted_proxy_set
    if trusted and peer in trusted:
        fwd = request.headers.get("x-forwarded-for")
        if fwd:
            return fwd.split(",")[0].strip() or peer
    return peer


def get_ua_hash(request: Request) -> str:
    ua = request.headers.get("user-agent") or ""
    return hashlib.sha256(ua.encode("utf-8")).hexdigest()[:16]


async def enforce_rate_limit(
    request: Request,
    scope: str,
    limit: int,
    window_seconds: int = 60,
    subject: Optional[str] = None,
) -> None:
    ident = subject or get_client_ip(request)
    allowed, retry_after = await check_rate_limit(scope, ident, limit, window_seconds)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please try again later.",
            headers={"Retry-After": str(retry_after)},
        )


async def get_current_user(
    creds: HTTPAuthorizationCredentials = Depends(security),
) -> dict:
    try:
        payload = await decode_token(creds.credentials)
    except ValueError as exc:
        raise HTTPException(401, str(exc))
    if payload.get("sub"):
        user_id_var.set(str(payload["sub"]))
    return payload


async def get_owned_chat(
    db: AsyncSession,
    chat_id: uuid.UUID | str,
    user: dict,
) -> Chat:
    """Shared chat ownership check across routers (fixes L-05 duplication)."""
    cid = str(chat_id)
    chat_id_var.set(cid)
    chat = await get_chat(db, cid, str(user["sub"]))
    if not chat:
        raise HTTPException(404, "Chat not found.")
    return chat
