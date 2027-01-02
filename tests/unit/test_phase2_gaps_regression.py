"""Regression tests for Phase 0/1/2 closure items (reranker stage policy, F-15, security)."""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from api import auth_router, deps, health_router
from api.main import create_app
from api.schemas import ChatCreateRequest, ChatMessageRequest, ChatUpdateRequest
from src.paperloom.config.settings import Settings, settings, validate_startup_security
from src.paperloom.infra.resources import Priority, coordinator
from src.paperloom.knowledge_graph.store import Neo4jService
from src.paperloom.pipeline import job_runner
from src.paperloom.rag import reranker
from src.paperloom.services import (
    chat_service,
    export_service,
    paper_service,
    qa_service,
    redis_service,
    workspace_service,
)
from src.paperloom.utils.exporters import (
    _escape_bib,
    build_lit_review_docx,
    strip_xml_control_chars,
)
from tests.fakes import FakeRedis


async def _aval(value: Any) -> Any:
    return value


def test_reranker_uses_stage_policy_and_unloads_when_idle(monkeypatch: pytest.MonkeyPatch) -> None:
    unloaded: list[str] = []

    class _Inner:
        def to(self, dev: str) -> None:
            unloaded.append(dev)

    class _FakeCrossEncoder:
        model = _Inner()

    fake_model = _FakeCrossEncoder()
    monkeypatch.setattr(reranker, "_load_reranker", lambda _dev: fake_model)
    coordinator.release("reranker", force=True)
    try:
        model = reranker.get_reranker(prefer_gpu=False)
        assert model is fake_model
        info = coordinator.status()["models"]["reranker"]
        assert info["policy"] == "stage"
        assert info["loaded"] is True

        # release() while in_use > 0 must NOT unload
        with coordinator.acquire("reranker", priority=Priority.QA, release_on_exit=False):
            assert coordinator.status()["models"]["reranker"]["in_use"] == 1
            coordinator.release("reranker", force=False)
            assert coordinator.status()["models"]["reranker"]["loaded"] is True

        # release() once idle MUST unload under policy="stage"
        coordinator.release("reranker", force=False)
        assert coordinator.status()["models"]["reranker"]["loaded"] is False
        assert unloaded == ["cpu"]
    finally:
        coordinator.release("reranker", force=True)


@pytest.mark.asyncio
async def test_stream_chat_events_uses_short_lived_sessions_f15(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.paperloom.database.engine as db_engine

    events: list[str] = []
    saved: list[tuple[str, str]] = []

    class _SessionSpy:
        def __init__(self) -> None:
            self.idx = sum(1 for e in events if e.startswith("open:")) + 1

        async def __aenter__(self) -> _SessionSpy:
            events.append(f"open:{self.idx}")
            return self

        async def __aexit__(self, *_args: Any) -> None:
            events.append(f"close:{self.idx}")

    async def _fake_load(_db: Any, _cid: str) -> str:
        events.append("load_history")
        return ""

    async def _fake_save(_db: Any, _cid: str, role: str, content: str, **_kw: Any) -> None:
        events.append(f"save:{role}")
        saved.append((role, content))

    async def _fake_stream(**_kw: Any):
        events.append("stream_token")
        yield "Hello "
        yield {"type": "sources", "sources": [], "confidence": 0.9, "query_type": "rag"}

    monkeypatch.setattr(db_engine, "AsyncSessionLocal", _SessionSpy)
    monkeypatch.setattr(chat_service, "_load_history_context", _fake_load)
    monkeypatch.setattr(chat_service, "save_message", _fake_save)
    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _fake_stream)

    out = [
        item
        async for item in chat_service.stream_chat_events(
            chat_id="c1", user_message="Hi", llm_id="qwen3.5:4b", db=None
        )
    ]
    assert out[0] == "Hello "
    assert events == [
        "open:1",
        "load_history",
        "save:user",
        "close:1",
        "stream_token",
        "open:2",
        "save:assistant",
        "close:2",
    ]
    assert saved == [("user", "Hi"), ("assistant", "Hello")]


def test_startup_security_and_llm_id_allowlist(monkeypatch: pytest.MonkeyPatch) -> None:
    strong = "S" * 40
    monkeypatch.setattr(settings, "ALLOWED_LLM_MODELS", "qwen3.5:4b")
    assert ChatCreateRequest(llm_id="qwen3.5:4b").llm_id == "qwen3.5:4b"
    assert ChatMessageRequest(message="hi", llm_id="qwen3.5:4b").llm_id == "qwen3.5:4b"
    assert ChatUpdateRequest(llm_id="qwen3.5:4b").llm_id == "qwen3.5:4b"
    for schema_cls, kwargs in (
        (ChatCreateRequest, {"llm_id": "evil:model"}),
        (ChatMessageRequest, {"message": "hi", "llm_id": "evil:model"}),
        (ChatUpdateRequest, {"llm_id": "evil:model"}),
    ):
        with pytest.raises(ValidationError):
            schema_cls(**kwargs)  # type: ignore[arg-type]

    bad_cookie = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="production",
        SECRET_KEY=strong,
        COOKIE_SECURE=False,
        FRONTEND_ORIGIN_URL="https://app.local",
    )
    with pytest.raises(RuntimeError, match="COOKIE_SECURE"):
        validate_startup_security(bad_cookie)

    bad_origin = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="production",
        SECRET_KEY=strong,
        COOKIE_SECURE=True,
        FRONTEND_ORIGIN_URL="*",
    )
    with pytest.raises(RuntimeError, match="FRONTEND_ORIGIN_URL"):
        validate_startup_security(bad_origin)

    bad_http_origin = Settings(
        _env_file=None,  # type: ignore[call-arg]
        ENVIRONMENT="production",
        SECRET_KEY=strong,
        COOKIE_SECURE=True,
        FRONTEND_ORIGIN_URL="http://app.local",
    )
    with pytest.raises(RuntimeError, match="FRONTEND_ORIGIN_URL"):
        validate_startup_security(bad_http_origin)


@pytest.mark.asyncio
async def test_security_headers_request_id_and_prod_health_redaction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = create_app()
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    monkeypatch.setattr(settings, "FRONTEND_ORIGIN_URL", "https://app.local")
    monkeypatch.setattr(health_router, "check_db_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_redis_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_qdrant_health", lambda: _aval(True))
    monkeypatch.setattr(health_router, "check_neo4j_health", lambda: _aval(True))
    monkeypatch.setattr(
        health_router.ollama_client,
        "check_models",
        lambda: _aval(
            {
                "reachable": False,
                "available_models": [],
                "missing_models": ["qwen3.5:4b"],
                "warning": "internal stack trace http://127.0.0.1:11434",
            }
        ),
    )
    monkeypatch.setattr(health_router, "get_gpu_memory_info", lambda: {"cuda_enabled": False})

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_good = await client.get("/api/v1/health/ready", headers={"X-Request-ID": "req_1.2-ok"})
        assert r_good.headers["x-request-id"] == "req_1.2-ok"
        assert "default-src 'none'" in r_good.headers["content-security-policy"]
        assert "max-age=" in r_good.headers["strict-transport-security"]
        assert "stack trace" not in str(r_good.json())

        r_bad = await client.get("/api/v1/health/ready", headers={"X-Request-ID": "bad id !@#"})
        assert r_bad.headers["x-request-id"] != "bad id !@#"
        assert len(r_bad.headers["x-request-id"]) == 32


@pytest.mark.asyncio
async def test_redis_fail_closed_and_atomic_session_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")

    async def _boom():
        raise RuntimeError("redis offline")

    monkeypatch.setattr(redis_service, "get_redis", _boom)
    count, ttl = await redis_service.get_login_failures("alice")
    assert count >= 1 and ttl == 30
    assert await redis_service.record_login_failure("alice", 60) >= 1

    # Heavy non-auth rate limits also fail closed in production
    allowed, retry = await redis_service.check_rate_limit("paper_upload", "u1", 10, 60)
    assert allowed is False and retry == 30

    fake_r = FakeRedis()
    monkeypatch.setattr(redis_service, "get_redis", lambda: _aval(fake_r))
    await redis_service.save_session("sid-1", {"user": {"id": "u1"}})
    with pytest.raises(PermissionError):
        await redis_service.consume_session_if_owner("sid-1", "u2")
    assert await redis_service.get_session("sid-1") is not None
    consumed = await redis_service.consume_session_if_owner("sid-1", "u1")
    assert consumed == {"user": {"id": "u1"}}
    assert await redis_service.get_session("sid-1") is None

    # Auth DELETE session should NOT clear cookie when session does not belong to user
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    monkeypatch.setattr(settings, "FRONTEND_ORIGIN_URL", "https://app.local")
    app = create_app()
    app.dependency_overrides[deps.get_current_user] = lambda: {"sub": "u1", "username": "alice"}
    monkeypatch.setattr(auth_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))
    monkeypatch.setattr(auth_router, "revoke_session", lambda *_a, **_kw: _aval(False))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.delete("/api/v1/auth/session/sid-1")
        assert resp.status_code == 200
        assert resp.json()["message"] == "Session deleted."
        assert "set-cookie" not in {k.lower() for k in resp.headers}


def test_exporters_and_export_service_sanitization() -> None:
    escaped = _escape_bib(r"a\b #c &d $e _f ~g ^h %i " + '"j" {k}')
    assert r"\textbackslash{}" in escaped
    assert r"\#c" in escaped and r"\&d" in escaped and r"\$e" in escaped
    assert (
        r"\_f" in escaped and r"\textasciitilde{}g" in escaped and r"\textasciicircum{}h" in escaped
    )
    assert (
        r"\%i" in escaped
        and r"\"j\"" in escaped
        and "{"
        not in escaped.replace(r"\textbackslash{}", "")
        .replace(r"\textasciitilde{}", "")
        .replace(r"\textasciicircum{}", "")
    )

    assert strip_xml_control_chars("a\x00b\x08c\td\ne\rf") == "abc\td\ne\rf"
    docx = build_lit_review_docx({"review_text": "ok\x00text", "themes": ["T\x071"]})
    assert docx[:2] == b"PK"

    long_title = "T" * 900
    long_url = "https://example.com/" + "x" * 900
    bib = f"@article{{k1, title={{{long_title}}}, url={{{long_url}}}, year={{2024}}}}"
    items = export_service.parse_bibliography_import("refs.bib", bib)
    assert len(items) == 1
    assert len(items[0]["title"]) <= 500
    assert len(items[0]["url"]) <= 500

    from src.paperloom.utils.bib_exporters import _make_citekey

    citekey = _make_citekey(
        {"authors": ["Alice Smith"], "year": "2024},injected\n", "title": "Graph RAG"}, set()
    )
    assert "}" not in citekey and "," not in citekey and "\n" not in citekey
    capped = export_service._cap_bibliography_item({"arxiv_id": "a" * 200, "year": "2" * 50})
    assert len(capped["arxiv_id"]) == 64 and len(capped["year"]) == 16


@pytest.mark.asyncio
async def test_path_anchoring_upload_rollback_and_neo4j_tenant_guard(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(job_runner, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(chat_service, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")

    # Path anchoring checks
    assert chat_service._safe_chat_dir("../escape") is None
    assert chat_service._safe_chat_dir("nested/chat") is None
    with pytest.raises(ValueError):
        job_runner._resolve_ingest_path("c1", str(tmp_path / "c2" / "a.pdf"))
    assert job_runner._public_job_error(RuntimeError("secret sql")) == (
        "Job failed. Check server logs for details."
    )

    # upload_paper_pdf rolls back PaperAnalysis row and removes file if create_job fails
    cid = uuid.uuid4()
    uid = str(uuid.uuid4())
    deleted_rows: list[tuple[str, str]] = []

    class _UploadDB:
        async def execute(self, _stmt: Any) -> Any:
            return SimpleNamespace(scalar=lambda: 0)

        def add(self, _obj: Any) -> None:
            return None

        async def commit(self) -> None:
            return None

        async def rollback(self) -> None:
            return None

        async def refresh(self, _obj: Any) -> None:
            return None

    class _FakeUpload:
        filename = "paper.pdf"

        def __init__(self) -> None:
            self._done = False

        async def read(self, _size: int = -1) -> bytes:
            if self._done:
                return b""
            self._done = True
            return b"%PDF-1.4 payload"

    async def _del_paper(_db: Any, pid: str, chat_id: str) -> bool:
        deleted_rows.append((pid, chat_id))
        return True

    async def _fail_job(*_a: Any, **_kw: Any) -> Any:
        raise RuntimeError("job queue down")

    monkeypatch.setattr(paper_service, "get_chat_analyses", lambda *_a: _aval([]))
    monkeypatch.setattr(paper_service, "delete_paper_analysis", _del_paper)
    monkeypatch.setattr(paper_service, "create_job", _fail_job)
    with pytest.raises(RuntimeError, match="job queue down"):
        await paper_service.upload_paper_pdf(_UploadDB(), cid, uid, _FakeUpload())  # type: ignore[arg-type]
    assert len(deleted_rows) == 1
    assert list((tmp_path / str(cid)).glob("*.pdf")) == []

    # read_paper_figure rejects disallowed extensions even inside figures/{pid}
    pid = str(uuid.uuid4())
    fig_dir = tmp_path / str(cid) / "figures" / pid
    fig_dir.mkdir(parents=True)
    bad_fig = fig_dir / "evil.svg"
    bad_fig.write_text("<svg/>", encoding="utf-8")
    monkeypatch.setattr(
        paper_service,
        "get_paper_figure_by_id",
        lambda *_a: _aval(SimpleNamespace(image_path=str(bad_fig))),
    )
    with pytest.raises(paper_service.PaperServiceError) as exc_info:
        await paper_service.read_paper_figure(object(), str(cid), pid, str(uuid.uuid4()))  # type: ignore[arg-type]
    assert exc_info.value.status_code == 404

    # Neo4j create_paper_node enforces ON CREATE SET p.chat_id and guarded ON MATCH SET
    captured: list[str] = []

    class _CapNeo(Neo4jService):
        def __init__(self) -> None:
            pass

        def _run(self, query: str, **_params: Any) -> list[dict[str, Any]]:
            captured.append(query)
            return []

    _CapNeo().create_paper_node("c1", "p1", "a.pdf")
    assert "ON CREATE SET p.chat_id = $chat_id" in captured[0]
    assert "WHEN p.chat_id = $chat_id THEN $filename" in captured[0]


@pytest.mark.asyncio
async def test_workspace_and_qa_service_facades(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = SimpleNamespace(
        id="c1", title="T", llm_id="qwen3.5:4b", created_at="t0", updated_at="t1"
    )
    monkeypatch.setattr(workspace_service, "create_chat", lambda *_a: _aval(chat))
    monkeypatch.setattr(workspace_service, "get_user_chats", lambda *_a: _aval([chat]))
    monkeypatch.setattr(
        workspace_service,
        "get_latest_jobs_for_chats",
        lambda _db, _ids, jt: _aval({"c1": SimpleNamespace(status=f"{jt}_ok")}),
    )
    monkeypatch.setattr(workspace_service, "update_chat_settings", lambda *_a, **_kw: _aval(chat))
    monkeypatch.setattr(workspace_service, "delete_chat", lambda *_a: _aval(True))
    monkeypatch.setattr(
        workspace_service, "delete_chat_session", lambda *_a: _aval({"failures": ["neo4j:warn"]})
    )

    assert (await workspace_service.create_workspace(object(), "u1", "T", "qwen3.5:4b"))[  # type: ignore[arg-type]
        "id"
    ] == "c1"
    listed = await workspace_service.list_workspaces_with_status(object(), "u1")  # type: ignore[arg-type]
    assert listed[0]["ingest_status"] == "ingest_ok"
    assert (await workspace_service.update_workspace(object(), "c1", "u1", title="T"))["id"] == "c1"  # type: ignore[arg-type,index]
    monkeypatch.setattr(workspace_service, "update_chat_settings", lambda *_a, **_kw: _aval(None))
    assert await workspace_service.update_workspace(object(), "c1", "u1", title="T") is None  # type: ignore[arg-type]
    assert await workspace_service.delete_workspace(object(), "c1", "u1") == (True, ["neo4j:warn"])  # type: ignore[arg-type]
    monkeypatch.setattr(workspace_service, "delete_chat", lambda *_a: _aval(False))
    assert await workspace_service.delete_workspace(object(), "c1", "u1") == (False, [])  # type: ignore[arg-type]

    monkeypatch.setattr(qa_service, "process_chat", lambda **_kw: _aval({"answer": "ok"}))
    monkeypatch.setattr(qa_service, "load_chat_history", lambda *_a: _aval([{"role": "user"}]))

    async def _fake_stream(**_kw: Any):
        yield "tok"

    monkeypatch.setattr(qa_service, "stream_chat_events", _fake_stream)
    assert (await qa_service.answer_question("c1", "q", "qwen3.5:4b", object()))["answer"] == "ok"  # type: ignore[arg-type]
    assert [e async for e in qa_service.stream_answer_events("c1", "q", "qwen3.5:4b")] == ["tok"]
    assert await qa_service.get_history("c1", object()) == [{"role": "user"}]  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_slim_gap_schemas_and_streamed_structured_chat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json

    import httpx

    from src.paperloom.domain.prompts import PROMPT_VERSIONS
    from src.paperloom.domain.schemas import (
        CrossPaperGapLLMOutput,
        GapInterpretationLLMOutput,
    )
    from src.paperloom.infra import ollama_helpers
    from src.paperloom.infra.ollama_client import OllamaClient

    excluded = {
        "plausibility_score",
        "compatibility_score",
        "domain_warning",
        "workspace_novelty_score",
        "evidence_score",
        "combined_score",
        "nearest_workspace_ref",
    }
    single_props = GapInterpretationLLMOutput.model_json_schema()["$defs"]["ResearchGapLLMItem"][
        "properties"
    ]
    cross_props = CrossPaperGapLLMOutput.model_json_schema()["$defs"]["CrossPaperGapLLMItem"][
        "properties"
    ]
    assert excluded.isdisjoint(single_props)
    assert excluded.isdisjoint(cross_props)
    assert PROMPT_VERSIONS["gap_interpretation"] == "gap_interpretation_v6"
    assert PROMPT_VERSIONS["cross_paper_gaps"] == "cross_paper_gaps_v6"

    # Streamed structured_chat sends stream=True + format schema and reassembles NDJSON chunks
    seen_payloads: list[dict[str, Any]] = []
    client = OllamaClient()

    def _ndjson_handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content.decode("utf-8")))
        lines = [
            json.dumps(
                {
                    "message": {"content": '{"research_gaps":[{"gap":"Evaluate on SciFact",'},
                    "done": False,
                }
            ),
            json.dumps(
                {
                    "message": {
                        "content": '"gap_source":"missing_edge"}],"overall_novelty_score":7}'
                    },
                    "done": True,
                    "prompt_eval_count": 40,
                    "eval_count": 18,
                }
            ),
        ]
        return httpx.Response(200, text="\n".join(lines) + "\n")

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_ndjson_handler))
    try:
        parsed, meta = await client.structured_chat(
            "gaps", GapInterpretationLLMOutput, max_tokens=1600, max_repairs=0
        )
        assert meta["attempts"] == 1
        assert seen_payloads[0]["stream"] is True
        assert isinstance(seen_payloads[0]["format"], dict)
        assert parsed.research_gaps[0].gap == "Evaluate on SciFact"
    finally:
        await client.aclose()

    # _post_with_retry does NOT retry httpx.ReadTimeout
    calls = 0

    def _timeout_handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("slow")

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_timeout_handler))
    try:
        with pytest.raises(RuntimeError, match="timed out"):
            await client._post_with_retry("/api/chat", {"model": "qwen3.5:4b"})
        assert calls == 1
    finally:
        await client.aclose()

    # Stream wall-clock deadline raises cleanly
    monkeypatch.setattr(ollama_helpers, "_stream_wall_deadline", lambda: -1.0)
    resp = httpx.Response(200, text='{"message":{"content":"x"},"done":false}\n')
    with pytest.raises(RuntimeError, match="wall-clock"):
        await ollama_helpers.collect_stream_chat_message(resp, path="/api/chat")
