"""Async SQLAlchemy engine & session lifecycle (validated lazily, Alembic-managed schema)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncGenerator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        url = (settings.DATABASE_URL or "").strip()
        if not url:
            raise RuntimeError("DATABASE_URL is not configured in environment/.env.")
        _engine = create_async_engine(
            url,
            echo=False,
            pool_size=5,
            max_overflow=10,
            pool_pre_ping=True,
            pool_recycle=1800,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


def AsyncSessionLocal() -> AsyncSession:
    """Create a fresh AsyncSession using the validated lazy engine."""
    return get_session_factory()()


async def dispose_engine() -> None:
    """Dispose the SQLAlchemy pool cleanly during shutdown."""
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
        logger.info("PostgreSQL engine disposed.")


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """FastAPI dependency yielding one DB session per request."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        except Exception:
            await session.rollback()
            raise


async def check_db_health(timeout_s: float = 2.0) -> bool:
    """Health check — returns True if PostgreSQL responds to SELECT 1."""
    try:

        async def _ping() -> bool:
            async with get_engine().connect() as conn:
                await conn.execute(text("SELECT 1"))
            return True

        return await asyncio.wait_for(_ping(), timeout=timeout_s)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"PostgreSQL health check failed: {exc}")
        return False
