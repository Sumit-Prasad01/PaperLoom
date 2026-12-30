"""Unit tests for bcrypt/PyJWT auth, HttpOnly cookie, proxy-safe IP, upload TOCTOU/503, and health."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import jwt
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import IntegrityError
from starlette.requests import Request

from api import auth_router, deps, health_router, paper_router
from api.main import create_app
from src.research_intelligence_system.config.settings import (
    Settings,
    settings,
    validate_startup_security,
)
from src.research_intelligence_system.constants import ALGORITHM
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.services import auth_service, redis_service
from tests.fakes import FakeRedis


@pytest.mark.asyncio
async def test_auth_bcrypt_pyjwt_and_h01_blocklist(monkeypatch):
    fake_r = FakeRedis()

    async def _get_r():
        return fake_r

    monkeypatch.setattr(redis_service, "get_redis", _get_r)
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars!!")

    hashed = auth_service._hash_password("StrongPass123!")
    assert auth_service._verify_password("StrongPass123!", hashed) is True
    assert auth_service._verify_password("WrongPass123!", hashed) is False

    with pytest.raises(ValueError):
        auth_service.validate_password("short")
    with pytest.raises(ValueError):
        auth_service.validate_password("password1234")

    access = auth_service._create_access_token("u1", "alice")
    refresh, rjti = auth_service._create_refresh_token("u1", "alice")
    payload = await auth_service.decode_token(access)
    assert payload["sub"] == "u1" and payload["type"] == "access"

    # Refresh token MUST be rejected as access token
    with pytest.raises(ValueError, match="type"):
        await auth_service.decode_token(refresh)

    # H-01: expired token logout skips blocklist instead of calling SETEX ttl <= 0
    expired = jwt.encode(
        {
            "sub": "u1",
            "jti": "expired-jti",
            "type": "access",
            "exp": datetime.now(timezone.utc) - timedelta(minutes=5),
        },
        settings.SECRET_KEY,
        algorithm=ALGORITHM,
    )
    await auth_service.logout_user(expired)
    assert await fake_r.exists("blocklist:expired-jti") == 0

    # Active token logout revokes access AND matching refresh only
    await redis_service.store_refresh_token(rjti, "u1", 600)
    await auth_service.logout_user(access, refresh_token=refresh)
    with pytest.raises(ValueError, match="revoked"):
        await auth_service.decode_token(access)
    assert await fake_r.exists(f"refresh:{rjti}") == 0

    # Secret validation rejects short/placeholder keys
    with pytest.raises(RuntimeError):
        validate_startup_security(Settings(SECRET_KEY="too-short"))
    with pytest.raises(RuntimeError):
        validate_startup_security(Settings(SECRET_KEY="replace-with-a-very-long-placeholder-value"))


def test_trusted_proxy_ip_h07(monkeypatch):
    def _make_req(peer: str, xff: str):
        scope = {
            "type": "http",
            "client": (peer, 12345),
            "headers": [(b"x-forwarded-for", xff.encode("latin-1"))],
        }
        return Request(scope)

    monkeypatch.setattr(settings, "TRUSTED_PROXIES", "")
    assert deps.get_client_ip(_make_req("10.0.0.5", "1.2.3.4")) == "10.0.0.5"

    monkeypatch.setattr(settings, "TRUSTED_PROXIES", "10.0.0.5")
    assert deps.get_client_ip(_make_req("10.0.0.5", "1.2.3.4, 10.0.0.5")) == "1.2.3.4"


@pytest.mark.asyncio
async def test_api_health_auth_cookie_upload_and_analysis_status(monkeypatch, tmp_path):
    app = create_app()
    monkeypatch.setattr(paper_router, "BASE_DIR", str(tmp_path))
    fake_r = FakeRedis()

    async def _async_val(val):
        return val

    class _FakeDB:
        def __init__(self):
            self.fail_commit = False

        def add(self, _obj):
            return None

        async def commit(self):
            if self.fail_commit:
                raise IntegrityError("dup", {}, Exception("unique"))

        async def rollback(self):
            return None

        async def refresh(self, obj):
            if getattr(obj, "id", None) is None:
                obj.id = uuid.uuid4()

    fake_db = _FakeDB()

    async def _override_db():
        yield fake_db

    app.dependency_overrides[get_db] = _override_db
    monkeypatch.setattr(redis_service, "get_redis", lambda: _async_val(fake_r))
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars!!")

    # Health includes ollama_ok in readiness (M-13)
    monkeypatch.setattr(health_router, "check_db_health", lambda: _async_val(True))
    monkeypatch.setattr(health_router, "check_redis_health", lambda: _async_val(True))
    monkeypatch.setattr(health_router, "check_qdrant_health", lambda: _async_val(True))
    monkeypatch.setattr(health_router, "check_neo4j_health", lambda: _async_val(True))
    monkeypatch.setattr(
        health_router.ollama_client,
        "check_models",
        lambda: _async_val(
            {
                "reachable": False,
                "available_models": [],
                "missing_models": ["qwen3.5:4b"],
                "warning": "unreachable",
            }
        ),
    )
    monkeypatch.setattr(health_router, "get_gpu_memory_info", lambda: {"cuda_available": False})

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_down = await client.get("/api/v1/health/ready")
        assert r_down.status_code == 503
        assert "tavily" not in r_down.json()

        monkeypatch.setattr(
            health_router.ollama_client,
            "check_models",
            lambda: _async_val(
                {
                    "reachable": True,
                    "available_models": ["qwen3.5:4b", "embeddinggemma-2:740m"],
                    "missing_models": [],
                    "warning": None,
                }
            ),
        )
        r_ok = await client.get("/api/v1/health/ready")
        assert r_ok.status_code == 200

        # Login sets HttpOnly cookie (H-08)
        async def _fake_login(_db, _email, _pw):
            return {
                "access_token": "acc.tok",
                "refresh_token": "ref.tok",
                "token_type": "bearer",
                "user": {"id": "u-1", "username": "alice"},
            }

        monkeypatch.setattr(auth_router, "login_user", _fake_login)
        r_login = await client.post(
            "/api/v1/auth/login",
            json={"email": "alice@example.com", "password": "StrongPassword123!"},
        )
        assert r_login.status_code == 200
        assert "amaris_refresh" in r_login.headers.get("set-cookie", "")
        assert "httponly" in r_login.headers.get("set-cookie", "").lower()

        # Upload & analysis-status with overridden auth
        uid = str(uuid.uuid4())
        cid = uuid.uuid4()
        app.dependency_overrides[deps.get_current_user] = lambda: {"sub": uid, "username": "alice"}
        monkeypatch.setattr(
            paper_router,
            "get_owned_chat",
            lambda _db, _cid, _u: _async_val(
                SimpleNamespace(id=cid, title="New Chat", llm_id="qwen3.5:4b")
            ),
        )
        monkeypatch.setattr(paper_router, "get_chat_analyses", lambda _db, _cid: _async_val([]))
        monkeypatch.setattr(paper_router, "_user_storage_bytes", lambda _db, _uid: _async_val(0))

        # Duplicate upload IntegrityError -> 409 (M-08)
        fake_db.fail_commit = True
        r_dup = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("dup.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_dup.status_code == 409

        # Redis enqueue failure -> 503 (H-03)
        fake_db.fail_commit = False
        monkeypatch.setattr(
            paper_router,
            "get_chat",
            lambda _db, _cid: _async_val(SimpleNamespace(id=cid, title="New Chat")),
        )
        monkeypatch.setattr(paper_router, "update_chat_title", lambda *_a, **_kw: _async_val(None))
        monkeypatch.setattr(
            paper_router,
            "create_job",
            lambda *_a, **_kw: _async_val(SimpleNamespace(id=uuid.uuid4())),
        )
        monkeypatch.setattr(paper_router, "finish_job", lambda *_a, **_kw: _async_val(None))
        monkeypatch.setattr(
            paper_router, "delete_paper_analysis", lambda *_a, **_kw: _async_val(True)
        )

        async def _boom_enqueue(*_a):
            raise RuntimeError("Redis down")

        monkeypatch.setattr(paper_router, "enqueue_job", _boom_enqueue)
        r_503 = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("ok.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_503.status_code == 503

        # analysis-status reads jobs + job_stages ONLY (H-02)
        jid = uuid.uuid4()
        monkeypatch.setattr(
            paper_router,
            "get_latest_job",
            lambda _db, _cid, _t: _async_val(
                SimpleNamespace(id=jid, status="succeeded", duration_ms=1234, error=None)
            ),
        )
        monkeypatch.setattr(
            paper_router,
            "get_job_stages",
            lambda _db, _jid: _async_val([{"stage": "summarization", "status": "succeeded"}]),
        )
        r_as = await client.get(f"/api/v1/chats/{cid}/analysis-status")
        assert r_as.status_code == 200
        assert r_as.json()["status"] == "complete"
        assert r_as.json()["stages"][0]["stage"] == "summarization"
