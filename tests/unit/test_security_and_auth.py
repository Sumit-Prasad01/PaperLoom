"""Unit tests for bcrypt/PyJWT auth, HttpOnly cookie, proxy-safe IP, upload TOCTOU, and health."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import jwt
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import IntegrityError
from starlette.requests import Request

from api import auth_router, deps, health_router, paper_router
from api.main import create_app
from src.paperloom.config.settings import Settings, settings, validate_startup_security
from src.paperloom.constants import ALGORITHM
from src.paperloom.database.engine import get_db
from src.paperloom.services import auth_service, paper_service, redis_service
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

    with pytest.raises(ValueError, match="type"):
        await auth_service.decode_token(refresh)

    expired = jwt.encode(
        {
            "sub": "u1",
            "jti": "expired-jti",
            "type": "access",
            "exp": datetime.now(UTC) - timedelta(minutes=5),
        },
        settings.SECRET_KEY,
        algorithm=ALGORITHM,
    )
    await auth_service.logout_user(expired)
    assert await fake_r.exists("blocklist:expired-jti") == 0

    await redis_service.store_refresh_token(rjti, "u1", 600)
    await auth_service.logout_user(access, refresh_token=refresh)
    with pytest.raises(ValueError, match="revoked"):
        await auth_service.decode_token(access)
    assert await fake_r.exists(f"refresh:{rjti}") == 0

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
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))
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
        assert "paperloom_refresh" in r_login.headers.get("set-cookie", "")
        assert "httponly" in r_login.headers.get("set-cookie", "").lower()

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
        monkeypatch.setattr(paper_service, "count_chat_papers", lambda _db, _cid: _async_val(0))
        monkeypatch.setattr(paper_service, "_user_storage_bytes", lambda _db, _uid: _async_val(0))

        fake_db.fail_commit = True
        r_dup = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("dup.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_dup.status_code == 409
        assert list((tmp_path / str(cid)).glob("*.pdf")) == []

        # Multipart cap: reject >1 file and >1 extra field with 400
        r_multi = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files=[
                ("file", ("a.pdf", b"%PDF-1.4 a", "application/pdf")),
                ("extra", ("b.pdf", b"%PDF-1.4 b", "application/pdf")),
            ],
        )
        assert r_multi.status_code == 400
        r_fields = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"%PDF-1.4 a", "application/pdf")},
            data={"k1": "v1", "k2": "v2"},
        )
        assert r_fields.status_code == 400

        # Postgres-only job queue: upload creates job row directly without Redis enqueue
        fake_db.fail_commit = False
        monkeypatch.setattr(
            paper_service,
            "get_chat",
            lambda _db, _cid: _async_val(SimpleNamespace(id=cid, title="New Chat")),
        )
        monkeypatch.setattr(paper_service, "update_chat_title", lambda *_a, **_kw: _async_val(None))
        created_jid = uuid.uuid4()
        monkeypatch.setattr(
            paper_service,
            "create_job",
            lambda *_a, **_kw: _async_val(SimpleNamespace(id=created_jid)),
        )
        r_up = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("ok.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_up.status_code == 200
        assert r_up.json()["job_id"] == str(created_jid)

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


@pytest.mark.asyncio
async def test_track_c_prod_health_models_rate_limits_and_password_cap(monkeypatch):
    async def _aval(v):
        return v

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    monkeypatch.setattr(settings, "FRONTEND_ORIGIN_URL", "https://app.local")
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars!!")
    app = create_app()

    monkeypatch.setattr(health_router, "check_db_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_redis_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_qdrant_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_neo4j_health", lambda: _aval(True))
    monkeypatch.setattr(
        health_router.ollama_client,
        "check_models",
        lambda: _aval(
            {
                "reachable": True,
                "available_models": ["qwen3.5:4b"],
                "missing_models": ["embeddinggemma-2:740m"],
                "warning": "internal warning",
            }
        ),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for path in ("/api/v1/health", "/api/v1/health/ready"):
            res = await client.get(path)
            body = res.json()
            assert body["ollama"] == {"status": "missing_models"}
            assert "reranker" not in body and "gpu" not in body
            for stripped in (
                "model",
                "vlm_model",
                "embedding_model",
                "available_models",
                "missing_models",
                "warning",
            ):
                assert stripped not in body["ollama"]

        assert (await client.get("/api/v1/models")).status_code in {401, 403}
        app.dependency_overrides[deps.get_current_user] = lambda: {"sub": "u-1", "username": "a"}
        r_models = await client.get("/api/v1/models")
        assert r_models.status_code == 200
        assert r_models.json()["default_model"] == settings.OLLAMA_MODEL
        assert r_models.json()["allowed_models"] == sorted(settings.allowed_llm_models)

        # Register returns HTTP 400 (not 422) for >72-byte ASCII and multibyte UTF-8 passwords
        monkeypatch.setattr(auth_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))

        class _NoopDB:
            async def execute(self, *_a):
                return SimpleNamespace(scalar_one_or_none=lambda: None)

        async def _ov_db():
            yield _NoopDB()

        app.dependency_overrides[get_db] = _ov_db
        for bad_pw in ("a" * 73, "é" * 37):
            r_pw = await client.post(
                "/api/v1/auth/register",
                json={"email": "x@example.com", "username": "alice", "password": bad_pw},
            )
            assert r_pw.status_code == 400
            assert "72 UTF-8 bytes" in r_pw.json()["detail"]

    # Production rate-limit failure semantics: write scopes fail closed; read scopes fail open
    async def _down_redis():
        raise ConnectionError("redis down")

    monkeypatch.setattr(redis_service, "get_redis", _down_redis)
    for closed_scope in ("paper_cancel", "paper_delete"):
        allowed, retry_after = await redis_service.check_rate_limit(closed_scope, "u1", 20, 60)
        assert allowed is False and retry_after > 0
    for open_scope in ("graph_read", "paper_figure"):
        allowed, retry_after = await redis_service.check_rate_limit(open_scope, "u1", 60, 60)
        assert allowed is True and retry_after == 0
