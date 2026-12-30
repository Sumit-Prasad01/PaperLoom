"""Async Redis service: memory, sessions, refresh tokens, blocklist, rate limits & cache versioning."""

from __future__ import annotations

import asyncio
import json

import redis.asyncio as aioredis

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import (
    MAX_MEMORY_MSGS,
    MSG_TTL,
    REFRESH_TTL,
    SESSION_TTL,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_redis: aioredis.Redis | None = None
_redis_lock: asyncio.Lock | None = None
_redis_lock_loop: asyncio.AbstractEventLoop | None = None

# Atomic INCR + EXPIRE (prevents permanent lockout/rate-limit keys on dropped connection)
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
    """Return shared async Redis client (safe under concurrent coroutine cold-start)."""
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
    """Close the shared Redis client cleanly on shutdown."""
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


# ── Cross-process cache versioning (invalidates Qdrant/BM25/QA caches globally) ─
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


# ── Chat memory ───────────────────────────────────────────────────────────────
async def push_message(chat_id: str, role: str, content: str) -> None:
    r = await get_redis()
    key = f"chat_memory:{chat_id}"
    entry = json.dumps({"role": role, "content": content})
    async with r.pipeline(transaction=True) as pipe:
        await pipe.rpush(key, entry)
        await pipe.ltrim(key, -MAX_MEMORY_MSGS, -1)
        await pipe.expire(key, MSG_TTL)
        await pipe.execute()


async def get_memory(chat_id: str) -> list[dict[str, str]]:
    r = await get_redis()
    raw = await r.lrange(f"chat_memory:{chat_id}", 0, -1)
    out: list[dict[str, str]] = []
    for item in raw:
        try:
            parsed = json.loads(item)
            if isinstance(parsed, dict) and "role" in parsed and "content" in parsed:
                out.append(parsed)
        except json.JSONDecodeError as exc:
            logger.warning(f"[REDIS] skipped malformed memory entry for {chat_id}: {exc}")
    return out


async def clear_memory(chat_id: str) -> None:
    r = await get_redis()
    await r.delete(f"chat_memory:{chat_id}")


# ── Auth token blocklist ──────────────────────────────────────────────────────
async def blocklist_token(jti: str, ttl_seconds: int) -> None:
    """Blocklist a JTI only when remaining TTL is strictly positive (fixes H-01)."""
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
    """Atomically read and delete a refresh token (single-use rotation)."""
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
    except Exception as exc:  # noqa: BLE001
        # FakeRedis / older test doubles without Lua `eval`
        logger.debug(f"[REDIS] Lua eval fallback for {key}: {exc}")
        count = int(await r.incr(key))
        await r.expire(key, window)
        return count


async def check_rate_limit(
    scope: str, identifier: str, limit: int, window_seconds: int
) -> tuple[bool, int]:
    """Sliding-window fixed-bucket counter returning `(allowed, retry_after_s)`."""
    key = f"rl:{scope}:{identifier}"
    try:
        count = await _incr_with_ttl(key, window_seconds)
        if count > limit:
            r = await get_redis()
            ttl = await r.ttl(key)
            return False, max(1, int(ttl) if ttl and ttl > 0 else window_seconds)
        return True, 0
    except Exception as exc:  # noqa: BLE001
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
        logger.warning(f"[LOCKOUT] Redis read failed (failing open): {exc}")
        return 0, 0


async def record_login_failure(key_suffix: str, lockout_seconds: int) -> int:
    try:
        return await _incr_with_ttl(f"login_fail:{key_suffix}", lockout_seconds)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[LOCKOUT] Redis write failed: {exc}")
        return 0


async def clear_login_failures(key_suffix: str) -> None:
    try:
        r = await get_redis()
        await r.delete(f"login_fail:{key_suffix}")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[LOCKOUT] clear failed: {exc}")


# ── Short-lived single-use session storage (cookie-backed) ────────────────────
async def save_session(session_id: str, data: dict) -> None:
    r = await get_redis()
    await r.setex(f"session:{session_id}", SESSION_TTL, json.dumps(data))


async def get_session(session_id: str, consume: bool = False) -> dict | None:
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
