"""Authentication, rotating refresh token (HttpOnly cookie + JSON), and session endpoints."""

from __future__ import annotations

import asyncio
import hashlib
from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, HTTPException, Path, Request, Response
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import enforce_rate_limit, get_client_ip, get_current_user, security
from api.schemas import LoginRequest, LogoutRequest, RefreshRequest, RegisterRequest
from src.paperloom.config.settings import settings
from src.paperloom.constants import (
    LOGIN_FAIL_LIMIT,
    LOGIN_LOCKOUT_SECONDS,
    REFRESH_TTL,
)
from src.paperloom.database.engine import get_db
from src.paperloom.services.auth_service import (
    create_session,
    login_user,
    logout_user,
    register_user,
    rotate_refresh_token,
)
from src.paperloom.services.auth_service import remove_session as revoke_session
from src.paperloom.services.auth_service import restore_session as load_session
from src.paperloom.services.redis_service import (
    clear_login_failures,
    get_login_failures,
    record_login_failure,
)

router = APIRouter(prefix="/auth", tags=["auth"])
_REFRESH_COOKIE = "paperloom_refresh"


def _set_refresh_cookie(response: Response, refresh_token: str) -> None:
    response.set_cookie(
        key=_REFRESH_COOKIE,
        value=refresh_token,
        httponly=True,
        samesite="lax",
        secure=bool(settings.COOKIE_SECURE),
        max_age=REFRESH_TTL * 60,
        path="/api/v1/auth",
    )


def _clear_refresh_cookie(response: Response) -> None:
    response.delete_cookie(
        key=_REFRESH_COOKIE,
        path="/api/v1/auth",
        httponly=True,
        samesite="lax",
        secure=bool(settings.COOKIE_SECURE),
    )


@router.post("/register", status_code=201)
async def register(
    req: RegisterRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(request, "auth_register", limit=5, window_seconds=60)
    try:
        user = await register_user(db, str(req.email), req.username, req.password)
        return {"id": str(user.id), "email": user.email, "username": user.username}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@router.post("/login")
async def login(
    req: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(request, "auth_login", limit=10, window_seconds=60)
    norm_email = str(req.email).strip().lower()
    fail_key = hashlib.sha256(f"{norm_email}:{get_client_ip(request)}".encode()).hexdigest()[:24]

    fails, retry_after = await get_login_failures(fail_key)
    if fails >= LOGIN_FAIL_LIMIT:
        raise HTTPException(
            status_code=429,
            detail="Too many failed login attempts. Try again later.",
            headers={"Retry-After": str(max(1, retry_after))},
        )

    try:
        tokens = await login_user(db, norm_email, req.password)
    except ValueError as exc:
        fails = await record_login_failure(fail_key, LOGIN_LOCKOUT_SECONDS)
        if fails >= LOGIN_FAIL_LIMIT:
            raise HTTPException(
                status_code=429,
                detail="Too many failed login attempts. Try again later.",
                headers={"Retry-After": str(LOGIN_LOCKOUT_SECONDS)},
            ) from exc
        if fails > 0:
            await asyncio.sleep(min(0.5, 0.05 * (2 ** max(0, fails - 1))))
        raise HTTPException(401, "Invalid credentials.") from exc

    await clear_login_failures(fail_key)
    _set_refresh_cookie(response, tokens["refresh_token"])

    user_agent = request.headers.get("user-agent") or ""
    session_id = await create_session(
        tokens["access_token"],
        tokens["user"],
        refresh_token=tokens["refresh_token"],
        user_agent=user_agent,
    )
    return {
        "access_token": tokens["access_token"],
        "refresh_token": tokens["refresh_token"],
        "token_type": "bearer",
        "user": tokens["user"],
        "session_id": session_id,
    }


@router.post("/refresh")
async def refresh(
    request: Request,
    response: Response,
    req: RefreshRequest | None = Body(default=None),
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(request, "auth_refresh", limit=20, window_seconds=60)
    raw_refresh = (req.refresh_token if req else None) or request.cookies.get(_REFRESH_COOKIE)
    if not raw_refresh:
        raise HTTPException(401, "Missing refresh token.")
    try:
        rotated = await rotate_refresh_token(db, raw_refresh)
    except ValueError as exc:
        _clear_refresh_cookie(response)
        raise HTTPException(401, str(exc)) from exc
    _set_refresh_cookie(response, rotated["refresh_token"])
    return rotated


@router.post("/logout")
async def logout(
    request: Request,
    response: Response,
    creds: HTTPAuthorizationCredentials = Depends(security),
    req: LogoutRequest | None = Body(default=None),
):
    await enforce_rate_limit(request, "auth_logout", limit=30, window_seconds=60)
    raw_refresh = (req.refresh_token if req else None) or request.cookies.get(_REFRESH_COOKIE)
    await logout_user(creds.credentials, refresh_token=raw_refresh)
    _clear_refresh_cookie(response)
    return {"message": "Logged out."}


@router.get("/session/{session_id}")
async def restore_session_route(
    session_id: Annotated[str, Path(min_length=1, max_length=64)],
    request: Request,
):
    await enforce_rate_limit(request, "auth_session", limit=30, window_seconds=60)
    data = await load_session(
        session_id,
        user_agent=request.headers.get("user-agent") or "",
        consume=True,
    )
    if not data:
        raise HTTPException(401, "Session expired.")
    return {
        "token": data["token"],
        "user": data["user"],
        **({"refresh_token": data["refresh_token"]} if data.get("refresh_token") else {}),
    }


@router.delete("/session/{session_id}")
async def remove_session_route(
    session_id: Annotated[str, Path(min_length=1, max_length=64)],
    request: Request,
    response: Response,
    user: dict[str, Any] = Depends(get_current_user),
):
    await enforce_rate_limit(
        request, "auth_session", limit=30, window_seconds=60, subject=str(user.get("sub") or "")
    )
    try:
        removed = await revoke_session(session_id, expected_user_id=str(user["sub"]))
    except PermissionError as exc:
        raise HTTPException(403, str(exc)) from exc
    if removed:
        _clear_refresh_cookie(response)
    return {"message": "Session deleted."}
