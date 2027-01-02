"""Focused Phase 2 architecture tests: F-04, F-07, F-22, F-28, F-29, export_router, boundaries."""

from __future__ import annotations

import asyncio
import time
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from api import deps, export_router
from api.main import create_app
from src.paperloom.config.settings import settings
from src.paperloom.database.engine import get_db
from src.paperloom.database.repos import jobs as jobs_repo
from src.paperloom.domain.text_chunks import Chunk, RecursiveTextSplitter
from src.paperloom.infra.resources import Priority, PriorityGPUSemaphore
from src.paperloom.services import auth_service, redis_service
from tests.fakes import FakeRedis


@pytest.mark.asyncio
async def test_f04_async_priority_semaphore_orders_qa_and_does_not_block_threadpool() -> None:
    sem = PriorityGPUSemaphore(max_concurrent=1)
    order: list[str] = []

    async def _hold_first() -> None:
        async with sem.async_slot(Priority.ANALYSIS):
            order.append("first-start")
            await asyncio.sleep(0.08)
            order.append("first-end")

    async def _job(label: str, prio: Priority) -> None:
        async with sem.async_slot(prio):
            order.append(label)
            await asyncio.sleep(0.01)

    holder = asyncio.create_task(_hold_first())
    await asyncio.sleep(0.01)
    waiters = [
        asyncio.create_task(_job("analysis-1", Priority.ANALYSIS)),
        asyncio.create_task(_job("analysis-2", Priority.ANALYSIS)),
        asyncio.create_task(_job("ingest-1", Priority.INGEST)),
        asyncio.create_task(_job("qa-1", Priority.QA)),
    ]
    await asyncio.sleep(0.01)

    # Unrelated to_thread work must complete promptly while 4 GPU waiters are parked.
    t0 = time.perf_counter()
    assert await asyncio.to_thread(lambda: 2 + 2) == 4
    assert (time.perf_counter() - t0) < 0.05

    await asyncio.gather(holder, *waiters)
    assert order[:2] == ["first-start", "first-end"]
    assert order[2] == "qa-1"
    assert order[3] == "ingest-1"
    assert order[4:] == ["analysis-1", "analysis-2"]


@pytest.mark.asyncio
async def test_f07_claim_next_job_skip_locked_and_heartbeat_recovery_ignores_pid() -> None:
    captured_sql: list[str] = []
    job = SimpleNamespace(
        id=uuid.uuid4(),
        status="queued",
        worker_id=None,
        attempts=0,
        started_at=None,
        heartbeat_at=None,
        error=None,
    )

    class _FakeRes:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []

        def scalar_one_or_none(self) -> Any:
            return self._row

        def all(self) -> list[Any]:
            return self._rows

    class _FakeClaimDB:
        async def execute(self, stmt: Any) -> _FakeRes:
            from sqlalchemy.dialects import postgresql

            sql = str(stmt.compile(dialect=postgresql.dialect()))
            captured_sql.append(sql)
            return _FakeRes(row=job)

        async def commit(self) -> None:
            return None

        async def refresh(self, _obj: Any) -> None:
            return None

    claimed = await jobs_repo.claim_next_job(_FakeClaimDB(), "host-a")  # type: ignore[arg-type]
    assert claimed is job
    assert job.status == "running"
    assert job.worker_id == "host-a"
    assert job.attempts == 1
    assert "SKIP LOCKED" in captured_sql[0].upper()

    stale_sql: list[str] = []
    stale_id = uuid.uuid4()
    chat_id = uuid.uuid4()

    class _FakeRecoverDB:
        async def execute(self, stmt: Any) -> _FakeRes:
            stale_sql.append(str(stmt))
            return _FakeRes(rows=[(stale_id, chat_id, "analyze")])

        async def commit(self) -> None:
            return None

    recovered = await jobs_repo.recover_stale_jobs(_FakeRecoverDB(), stale_seconds=180)  # type: ignore[arg-type]
    assert recovered == 1
    # Never filters by worker_id/PID so crashed workers' running jobs always recover!
    assert "worker_id" not in stale_sql[0].lower()
    assert "heartbeat_at" in stale_sql[0].lower()


@pytest.mark.asyncio
async def test_f29_cors_explicit_session_delete_auth_and_export_router(monkeypatch) -> None:
    app = create_app()
    fake_r = FakeRedis()
    monkeypatch.setattr(redis_service, "get_redis", lambda: _async(fake_r))
    monkeypatch.setattr(settings, "SECRET_KEY", "unit-test-secret-key-at-least-32-chars!!")
    monkeypatch.setattr(settings, "FRONTEND_ORIGIN_URL", "http://localhost:8501")

    cid = uuid.uuid4()
    fake_analysis = {
        "papers": [
            {
                "paper_id": str(uuid.uuid4()),
                "filename": "SparseSciBERT",
                "paper_year": 2024,
                "parser_used": "pymupdf",
                "entities": {"models": ["SparseSciBERT"], "datasets": ["SciFact"], "year": 2024},
                "refined_summary": "A concise summary.",
                "quality_score": 8.0,
                "faithfulness_score": 0.9,
                "hallucination_score": 0.1,
                "triples": [
                    {
                        "subject": "SparseSciBERT",
                        "relation": "EVALUATED_ON",
                        "object": "SciFact",
                        "confidence": 0.9,
                    }
                ],
            }
        ],
        "comparison": {"comparison_table": {"headers": ["Paper"], "rows": [["SparseSciBERT"]]}},
        "literature_review": {
            "themes": ["Retrieval"],
            "review_text": "Para one.\n\nPara two.",
            "research_gaps_summary": "Gap.",
            "future_directions": "Future.",
            "overall_quality": 8.0,
        },
        "evolution": {
            "curve": [
                {
                    "order": 1,
                    "year": 2024,
                    "paper_label": "SparseSciBERT",
                    "nodes": 2,
                    "edges": 1,
                    "gaps": 0,
                    "gaps_closed": 0,
                    "gaps_opened": 0,
                    "velocity": 0.0,
                }
            ]
        },
    }

    async def _override_db():
        yield SimpleNamespace()

    app.dependency_overrides[get_db] = _override_db

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # Unauthenticated DELETE /auth/session/{id} must fail 401/403 (F-29)
        r_unauth = await client.delete(f"/api/v1/auth/session/{uuid.uuid4()}")
        assert r_unauth.status_code in (401, 403)

        # CORS preflight returns explicit allowed methods/headers (no wildcard '*')
        r_opt = await client.options(
            "/api/v1/chats",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "Authorization,Content-Type",
            },
        )
        assert "*" not in r_opt.headers.get("access-control-allow-methods", "")
        assert "*" not in r_opt.headers.get("access-control-allow-headers", "")

        # Ownership check on DELETE /auth/session/{id}
        sid = await auth_service.create_session("tok", {"id": "owner-1", "username": "alice"})
        app.dependency_overrides[deps.get_current_user] = lambda: {
            "sub": "other-user",
            "username": "mallory",
        }
        r_forbid = await client.delete(f"/api/v1/auth/session/{sid}")
        assert r_forbid.status_code == 403

        app.dependency_overrides[deps.get_current_user] = lambda: {
            "sub": "owner-1",
            "username": "alice",
        }
        r_ok_del = await client.delete(f"/api/v1/auth/session/{sid}")
        assert r_ok_del.status_code == 200

        # Export router returns valid artifacts for all formats
        monkeypatch.setattr(
            export_router, "get_owned_chat", lambda *_a: _async(SimpleNamespace(id=cid))
        )
        monkeypatch.setattr(
            export_router, "build_analysis_payload", lambda *_a: _async(fake_analysis)
        )
        for fmt in ("zip", "bibtex", "ris", "markdown", "docx", "latex", "graphml", "json"):
            r_exp = await client.get(f"/api/v1/chats/{cid}/export/{fmt}")
            assert r_exp.status_code == 200, f"format {fmt} failed: {r_exp.text}"
            assert r_exp.content

        r_bad = await client.get(f"/api/v1/chats/{cid}/export/exe")
        assert r_bad.status_code == 400

        r_bib = await client.post(
            f"/api/v1/chats/{cid}/bibliography/import",
            json={
                "filename": "refs.bib",
                "content": "@article{k, title={BERT}, author={Devlin}, year={2019}}",
            },
        )
        assert r_bib.status_code == 200
        assert r_bib.json()["count"] == 1


def test_text_chunks_splitter_and_architecture_boundaries() -> None:
    splitter = RecursiveTextSplitter(chunk_size=120, chunk_overlap=20, add_start_index=True)
    text = (
        ("Paragraph one with scientific claims. " * 6)
        + "\n\n"
        + ("Paragraph two with metrics. " * 6)
    )
    chunks = splitter.split_documents([Chunk(page_content=text, metadata={"page": 0})])
    assert len(chunks) >= 2
    assert all(c.metadata["start_index"] >= 0 for c in chunks)

    # Zero langchain imports, zero _store.client leaks, zero frontend -> src imports
    for path in Path("src").rglob("*.py"):
        body = path.read_text(encoding="utf-8")
        assert "langchain" not in body, f"langchain leaked in {path}"
        if path.name != "vector_store.py":
            assert "_store.client" not in body, f"_store.client leaked in {path}"
    for path in Path("frontend").rglob("*.py"):
        body = path.read_text(encoding="utf-8")
        assert "from src." not in body and "import src." not in body, f"src import in {path}"
        assert "import requests" not in body, f"requests leaked in {path}"


def test_phase2_security_hardening_regressions() -> None:
    """Verify cookie isolation, export filename/ZIP sanitization, and CSV formula neutralization."""
    import io
    import zipfile

    import httpx

    from frontend.api_client import get_http_session
    from src.paperloom.services.export_service import (
        build_comparison_csv,
        build_evolution_csv,
        build_export_artifact,
    )

    client = get_http_session.__wrapped__()
    try:
        req = httpx.Request("GET", "http://127.0.0.1:8000/api/v1/auth/refresh")
        resp = httpx.Response(
            200,
            request=req,
            headers={"Set-Cookie": "paperloom_refresh=secret; Path=/api/v1/auth; HttpOnly"},
        )
        client.cookies.extract_cookies(resp)
        assert len(client.cookies.jar) == 0
    finally:
        client.close()

    evil_analysis = {
        "papers": [
            {
                "paper_id": "p1",
                "filename": '../../evil";name\r\n.pdf',
                "entities": {},
                "triples": [],
            }
        ],
        "comparison": {
            "comparison_table": {
                "headers": ["=CMD()", "Score"],
                "rows": [["+HYPERLINK()", -0.5]],
            }
        },
        "evolution": {"curve": [{"order": 1, "year": 2024, "paper_label": "@SUM(A1)"}]},
    }
    data, _mt, fname = build_export_artifact(evil_analysis, "zip")
    assert all(ch not in fname for ch in ("/", "\\", "..", '"', "\r", "\n"))
    with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
        assert all(".." not in n and "\\" not in n for n in zf.namelist())
    comp_csv = build_comparison_csv(evil_analysis["comparison"])
    assert "'=CMD()" in comp_csv and "'+HYPERLINK()" in comp_csv and "-0.5" in comp_csv
    assert "'@SUM(A1)" in build_evolution_csv(evil_analysis["evolution"]["curve"])


async def _async(val: Any) -> Any:
    return val
