"""Multi-user auth service: async bcrypt, lazy dummy hash, PyJWT HS256, rotating refresh."""

from __future__ import annotations

import asyncio
import hashlib
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import bcrypt
import jwt
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.config.settings import settings
from src.paperloom.constants import (
    ACCESS_TTL,
    ALGORITHM,
    MIN_PASSWORD_LEN,
    REFRESH_TTL,
)
from src.paperloom.database.models import User
from src.paperloom.services.redis_service import (
    blocklist_token,
    consume_refresh_token,
    consume_session_if_owner,
    get_session,
    is_token_blocked,
    revoke_refresh_token,
    save_session,
    store_refresh_token,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_COMMON_PASSWORDS: frozenset[str] = frozenset(
    {
        "password",
        "password123",
        "password1234",
        "1234567890",
        "12345678901",
        "qwerty12345",
        "letmein1234",
        "welcome1234",
        "admin123456",
        "iloveyou123",
        "changeme123",
        "research123",
    }
)

_dummy_hash_lock = threading.Lock()
_dummy_hash_value: str | None = None


def _hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def _verify_password(plain: str, hashed: str) -> bool:
    encoded = plain.encode("utf-8")
    if len(encoded) > 72:
        return False
    try:
        return bcrypt.checkpw(encoded, hashed.encode("utf-8"))
    except ValueError:
        return False


def _get_dummy_hash() -> str:
    """Lazily compute dummy bcrypt hash so module import stays instantaneous."""
    global _dummy_hash_value
    if _dummy_hash_value is None:
        with _dummy_hash_lock:
            if _dummy_hash_value is None:
                _dummy_hash_value = _hash_password("timing-equalization-dummy-password-x9z")
    return _dummy_hash_value


def validate_password(password: str) -> None:
    if not password or len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LEN} characters long.")
    if len(password.encode("utf-8")) > 72:
        raise ValueError("Password must be at most 72 UTF-8 bytes long.")
    if password.strip().lower() in _COMMON_PASSWORDS:
        raise ValueError("Password is too common. Please choose a stronger password.")


def hash_user_agent(user_agent: str) -> str:
    return hashlib.sha256((user_agent or "").encode("utf-8")).hexdigest()[:32]


def _create_token(
    user_id: str, username: str, token_type: str, ttl_minutes: int
) -> tuple[str, str]:
    jti = str(uuid.uuid4())
    now = datetime.now(UTC)
    payload = {
        "sub": user_id,
        "username": username,
        "jti": jti,
        "type": token_type,
        "iat": int(now.timestamp()),
        "exp": now + timedelta(minutes=ttl_minutes),
    }
    token = jwt.encode(payload, settings.SECRET_KEY, algorithm=ALGORITHM)
    return token, jti


def _create_access_token(user_id: str, username: str) -> str:
    token, _ = _create_token(user_id, username, "access", ACCESS_TTL)
    return token


def _create_refresh_token(user_id: str, username: str) -> tuple[str, str]:
    return _create_token(user_id, username, "refresh", REFRESH_TTL)


async def decode_token(token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(token, settings.SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError as exc:
        raise ValueError("Invalid or expired token.") from exc

    if payload.get("type") != "access":
        raise ValueError("Invalid token type.")
    jti = payload.get("jti")
    if not jti or not isinstance(jti, str):
        raise ValueError("Token missing jti.")
    if await is_token_blocked(jti):
        raise ValueError("Token has been revoked.")
    return payload


async def register_user(db: AsyncSession, email: str, username: str, password: str) -> User:
    norm_email = (email or "").strip().lower()
    norm_user = (username or "").strip()
    validate_password(password)

    existing = await db.execute(select(User).where(User.email == norm_email))
    if existing.scalar_one_or_none():
        raise ValueError("Email or username already registered.")

    existing_u = await db.execute(select(User).where(User.username == norm_user))
    if existing_u.scalar_one_or_none():
        raise ValueError("Email or username already registered.")

    hashed = await asyncio.to_thread(_hash_password, password)
    user = User(email=norm_email, username=norm_user, hashed_password=hashed)
    db.add(user)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise ValueError("Email or username already registered.") from exc
    await db.refresh(user)
    logger.info(f"[AUTH] Registered user_id={user.id}")
    return user


async def login_user(db: AsyncSession, email: str, password: str) -> dict[str, Any]:
    norm_email = (email or "").strip().lower()
    result = await db.execute(select(User).where(User.email == norm_email))
    user = result.scalar_one_or_none()

    pw_hash = str(user.hashed_password) if user else await asyncio.to_thread(_get_dummy_hash)
    password_ok = await asyncio.to_thread(_verify_password, password, pw_hash)
    if not user or not password_ok or not user.is_active:
        raise ValueError("Invalid email or password.")

    uid = str(user.id)
    uname = str(user.username)
    access_token = _create_access_token(uid, uname)
    refresh_token, refresh_jti = _create_refresh_token(uid, uname)
    await store_refresh_token(refresh_jti, uid, REFRESH_TTL * 60)
    logger.info(f"[AUTH] Login user_id={uid}")
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "user": {"id": uid, "username": uname},
    }


async def rotate_refresh_token(db: AsyncSession, refresh_token: str) -> dict[str, Any]:
    try:
        payload = jwt.decode(refresh_token, settings.SECRET_KEY, algorithms=[ALGORITHM])
    except jwt.PyJWTError as exc:
        raise ValueError("Invalid or expired refresh token.") from exc

    if payload.get("type") != "refresh":
        raise ValueError("Invalid token type.")
    jti = payload.get("jti")
    sub = payload.get("sub")
    if not jti or not sub:
        raise ValueError("Malformed refresh token.")

    stored_uid = await consume_refresh_token(str(jti))
    if not stored_uid or stored_uid != str(sub):
        raise ValueError("Refresh token revoked or already used.")

    try:
        user_uuid = uuid.UUID(str(sub))
    except ValueError as exc:
        raise ValueError("Invalid user identifier in token.") from exc

    result = await db.execute(select(User).where(User.id == user_uuid))
    user = result.scalar_one_or_none()
    if not user or not user.is_active:
        raise ValueError("User account is unavailable.")

    uid = str(user.id)
    uname = str(user.username)
    new_access = _create_access_token(uid, uname)
    new_refresh, new_jti = _create_refresh_token(uid, uname)
    await store_refresh_token(new_jti, uid, REFRESH_TTL * 60)
    return {
        "access_token": new_access,
        "refresh_token": new_refresh,
        "token_type": "bearer",
        "user": {"id": uid, "username": uname},
    }


async def logout_user(token: str, refresh_token: str | None = None) -> None:
    access_sub: str | None = None
    try:
        payload = jwt.decode(
            token,
            settings.SECRET_KEY,
            algorithms=[ALGORITHM],
            options={"verify_exp": False},
        )
        access_sub = str(payload.get("sub")) if payload.get("sub") else None
        jti = payload.get("jti")
        exp = int(payload.get("exp") or 0)
        ttl = exp - int(datetime.now(UTC).timestamp())
        if jti and ttl > 0:
            await blocklist_token(str(jti), ttl)
    except jwt.PyJWTError as exc:
        logger.debug(f"[AUTH] logout access decode skipped: {exc}")

    if refresh_token:
        try:
            rpayload = jwt.decode(
                refresh_token,
                settings.SECRET_KEY,
                algorithms=[ALGORITHM],
                options={"verify_exp": False},
            )
            rsub = str(rpayload.get("sub")) if rpayload.get("sub") else None
            rjti = rpayload.get("jti")
            if rjti and (access_sub is None or rsub == access_sub):
                await revoke_refresh_token(str(rjti))
        except jwt.PyJWTError as exc:
            logger.debug(f"[AUTH] logout refresh decode skipped: {exc}")


async def create_session(
    token: str,
    user: dict[str, Any],
    refresh_token: str | None = None,
    user_agent: str = "",
) -> str:
    sid = str(uuid.uuid4())
    data: dict[str, Any] = {
        "token": token,
        "user": user,
        "ua_hash": hash_user_agent(user_agent) if user_agent else "",
    }
    if refresh_token:
        data["refresh_token"] = refresh_token
    await save_session(sid, data)
    return sid


async def restore_session(
    session_id: str,
    user_agent: str = "",
    consume: bool = True,
) -> dict[str, Any] | None:
    data = await get_session(session_id, consume=consume)
    if not data:
        return None
    expected_ua = data.get("ua_hash")
    if expected_ua and (not user_agent or expected_ua != hash_user_agent(user_agent)):
        logger.warning("[AUTH] session restore blocked due to missing or mismatched User-Agent")
        return None
    return data


async def remove_session(session_id: str, *, expected_user_id: str | None = None) -> bool:
    """Consume session atomically and revoke its refresh token (verifying ownership if given)."""
    if expected_user_id is not None:
        data = await consume_session_if_owner(session_id, expected_user_id)
    else:
        data = await get_session(session_id, consume=True)
    if not data:
        return False
    if data.get("refresh_token"):
        await logout_user(str(data.get("token") or ""), str(data["refresh_token"]))
    return True
