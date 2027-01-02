"""Async Redis service: multi-user auth, lockout, rate limits, and chat_version invalidation only.

Jobs live exclusively in PostgreSQL (`jobs` via FOR UPDATE SKIP LOCKED) and chat history lives
exclusively in PostgreSQL (`messages`).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import redis.asyncio as aioredis
from redis.exceptions import ResponseError

from src.paperloom.config.settings import settings
from src.paperloom.constants import LOGIN_FAIL_LIMIT, REFRESH_TTL, SESSION_TTL
from src.paperloom.utils.logger import get_logger

_DELETE_SESSION_OWNER_LUA = """
local raw = redis.call('GET', KEYS[1])
if not raw then return 0 end
local ok, data = pcall(cjson.decode, raw)
if not ok or type(data) ~= 'table' or type(data.user) ~= 'table' then return -1 end
if tostring(data.user.id or '') ~= ARGV[1] then return -2 end
redis.call('DEL', KEYS[1])
return raw
"""

logger = get_logger(__name__)

_redis: aioredis.Redis | None = None
_redis_lock: asyncio.Lock | None = None
_redis_lock_loop: asyncio.AbstractEventLoop | None = None

_INCR_WITH_TTL_LUA = """
local count = redis.call('INCR', KEYS[1])
if count == 1 or redis.call('TTL', KEYS[1]) == -1 then
    redis.call('EXPIRE', KEYS[1], tonumber(ARGV[1]))
end
return count
"""


def _get_lock() -> asyncio.Lock:
    global _redis_lock, _redis_lock_loop
    loop = asyncio.get_running_loop()
    if _redis_lock is None or _redis_lock_loop is not loop:
        _redis_lock = asyncio.Lock()
        _redis_lock_loop = loop
    return _redis_lock


async def get_redis() -> aioredis.Redis:
    global _redis
    if _redis is not None:
        return _redis
    async with _get_lock():
        if _redis is None:
            _redis = await aioredis.from_url(
                settings.REDIS_URL,
                encoding="utf-8",
                decode_responses=True,
                socket_connect_timeout=5,
                socket_timeout=5,
            )
            logger.info("Redis connected.")
    return _redis


async def close_redis() -> None:
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None
        logger.info("Redis connection closed.")


async def check_redis_health(timeout_s: float = 2.0) -> bool:
    try:

        async def _ping() -> bool:
            r = await get_redis()
            return bool(await r.ping())

        return await asyncio.wait_for(_ping(), timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Redis health check failed: {exc}")
        return False


# ── Cross-process cache versioning ────────────────────────────────────────────
async def get_chat_version(chat_id: str) -> int:
    try:
        r = await get_redis()
        val = await r.get(f"chat_version:{chat_id}")
        return int(val) if val is not None else 0
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[REDIS] get_chat_version failed for {chat_id}: {exc}")
        return 0


async def bump_chat_version(chat_id: str) -> int:
    try:
        r = await get_redis()
        return int(await r.incr(f"chat_version:{chat_id}"))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[REDIS] bump_chat_version failed for {chat_id}: {exc}")
        return 0


# ── Auth token blocklist ──────────────────────────────────────────────────────
async def blocklist_token(jti: str, ttl_seconds: int) -> None:
    if not jti or ttl_seconds <= 0:
        return
    r = await get_redis()
    await r.setex(f"blocklist:{jti}", int(ttl_seconds), "1")


async def is_token_blocked(jti: str) -> bool:
    if not jti:
        return True
    r = await get_redis()
    return bool(await r.exists(f"blocklist:{jti}"))


# ── Rotating single-use refresh tokens ────────────────────────────────────────
async def store_refresh_token(jti: str, user_id: str, ttl_seconds: int | None = None) -> None:
    r = await get_redis()
    ttl = max(1, int(ttl_seconds if ttl_seconds is not None else REFRESH_TTL * 60))
    await r.setex(f"refresh:{jti}", ttl, user_id)


async def consume_refresh_token(jti: str) -> str | None:
    r = await get_redis()
    val = await r.getdel(f"refresh:{jti}")
    if val is None:
        return None
    return val.decode("utf-8") if isinstance(val, bytes) else str(val)


async def revoke_refresh_token(jti: str) -> None:
    if not jti:
        return
    r = await get_redis()
    await r.delete(f"refresh:{jti}")


# ── Atomic rate limiting & login lockout ──────────────────────────────────────
async def _incr_with_ttl(key: str, window_seconds: int) -> int:
    r = await get_redis()
    window = max(1, int(window_seconds))
    try:
        return int(await r.eval(_INCR_WITH_TTL_LUA, 1, key, str(window)))
    except (AttributeError, NotImplementedError, ResponseError) as exc:
        if isinstance(exc, ResponseError):
            msg = str(exc).lower()
            if "unknown command" not in msg and "eval" not in msg:
                raise
        # Only FakeRedis/test doubles or Redis deployments without Lua should hit this fallback.
        logger.warning(f"[REDIS] Lua eval fallback for {key}: {exc}")
        async with r.pipeline(transaction=True) as pipe:
            await pipe.incr(key)
            await pipe.ttl(key)
            results = await pipe.execute()
        count = int(results[0])
        ttl = int(results[1]) if results[1] is not None else -1
        if count == 1 or ttl == -1:
            await r.expire(key, window)
        return count


async def check_rate_limit(
    scope: str, identifier: str, limit: int, window_seconds: int
) -> tuple[bool, int]:
    key = f"rl:{scope}:{identifier}"
    try:
        count = await _incr_with_ttl(key, window_seconds)
        if count > limit:
            r = await get_redis()
            ttl = await r.ttl(key)
            return False, max(1, int(ttl) if ttl and ttl > 0 else window_seconds)
        return True, 0
    except Exception as exc:  # noqa: BLE001
        if settings.is_production and (
            scope.startswith("auth_")
            or scope
            in {
                "paper_upload",
                "paper_analyze",
                "paper_cancel",
                "paper_delete",
                "paper_page",
                "chat_message",
                "export",
                "bib_import",
            }
        ):
            logger.error(f"[RATE LIMIT] Redis unavailable for {scope} (failing closed): {exc}")
            return False, min(30, max(1, int(window_seconds)))
        logger.warning(f"[RATE LIMIT] Redis error for {scope} (failing open): {exc}")
        return True, 0


async def get_login_failures(key_suffix: str) -> tuple[int, int]:
    try:
        r = await get_redis()
        key = f"login_fail:{key_suffix}"
        raw = await r.get(key)
        count = int(raw) if raw else 0
        ttl = await r.ttl(key) if count > 0 else 0
        return count, max(0, int(ttl))
    except Exception as exc:  # noqa: BLE001
        if settings.is_production:
            logger.error(f"[LOCKOUT] Redis read failed in production (failing closed): {exc}")
            return LOGIN_FAIL_LIMIT, 30
        logger.warning(f"[LOCKOUT] Redis read failed (failing open): {exc}")
        return 0, 0


async def record_login_failure(key_suffix: str, lockout_seconds: int) -> int:
    try:
        return await _incr_with_ttl(f"login_fail:{key_suffix}", lockout_seconds)
    except Exception as exc:  # noqa: BLE001
        if settings.is_production:
            logger.error(f"[LOCKOUT] Redis write failed in production (failing closed): {exc}")
            return LOGIN_FAIL_LIMIT
        logger.warning(f"[LOCKOUT] Redis write failed: {exc}")
        return 0


async def clear_login_failures(key_suffix: str) -> None:
    try:
        r = await get_redis()
        await r.delete(f"login_fail:{key_suffix}")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[LOCKOUT] clear failed: {exc}")


# ── Short-lived single-use session storage (cookie-backed) ────────────────────
async def save_session(session_id: str, data: dict[str, Any]) -> None:
    r = await get_redis()
    await r.setex(f"session:{session_id}", SESSION_TTL, json.dumps(data))


async def get_session(session_id: str, consume: bool = False) -> dict[str, Any] | None:
    r = await get_redis()
    key = f"session:{session_id}"
    raw = await r.getdel(key) if consume else await r.get(key)
    if not raw:
        return None
    text = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
    return json.loads(text)


async def delete_session(session_id: str) -> None:
    r = await get_redis()
    await r.delete(f"session:{session_id}")


async def consume_session_if_owner(session_id: str, expected_user_id: str) -> dict[str, Any] | None:
    """Atomically verify session owner and delete (raises PermissionError on mismatch)."""
    r = await get_redis()
    key = f"session:{session_id}"
    try:
        res = await r.eval(_DELETE_SESSION_OWNER_LUA, 1, key, str(expected_user_id))
    except (AttributeError, NotImplementedError, ResponseError) as exc:
        if isinstance(exc, ResponseError) and (
            "unknown command" not in str(exc).lower() and "eval" not in str(exc).lower()
        ):
            raise
        data = await get_session(session_id, consume=False)
        if not data:
            return None
        if str((data.get("user") or {}).get("id") or "") != str(expected_user_id):
            raise PermissionError("Not authorized to delete this session.") from exc
        return await get_session(session_id, consume=True)
    if res in (0, -1, None):
        return None
    if res == -2:
        raise PermissionError("Not authorized to delete this session.")
    text = res.decode("utf-8") if isinstance(res, bytes) else str(res)
    return json.loads(text)
