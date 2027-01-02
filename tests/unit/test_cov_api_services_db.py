"""Unit tests raising coverage across API routers, core services, and repositories.

All tests are offline (no network, no GPU, no live PostgreSQL/Redis/Neo4j/Qdrant)
and isolate filesystem writes inside pytest's ``tmp_path``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import jwt
import pymupdf
import pytest
from httpx import ASGITransport, AsyncClient
from neo4j.exceptions import ServiceUnavailable
from sqlalchemy.dialects import postgresql
from sqlalchemy.exc import IntegrityError
from starlette.requests import Request

from api import auth_router, chat_router, deps, graph_router, health_router, paper_router
from api.main import create_app, lifespan
from src.paperloom.config.settings import settings
from src.paperloom.constants import (
    ALGORITHM,
    LOGIN_FAIL_LIMIT,
    MAX_FILES_PER_CHAT,
    MAX_HISTORY,
    MAX_MB,
    MAX_Q_CHARS,
    MAX_USER_STORAGE_MB,
)
from src.paperloom.database import engine as database
from src.paperloom.database.repos import (
    jobs as job_repository,
)
from src.paperloom.database.repos import (
    papers as paper_repository,
)
from src.paperloom.database.repos import (
    snapshots as snapshot_repository,
)
from src.paperloom.database.repos import (
    triples as triple_repository,
)
from src.paperloom.database.repos import (
    workspaces as chat_repository,
)
from src.paperloom.services import auth_service, chat_service, paper_service, redis_service
from tests.fakes import FakeRedis

_TEST_SECRET = "unit-test-secret-key-at-least-32-chars!!"


async def _aval(value: Any) -> Any:
    return value


class _FakeResult:
    """Minimal SQLAlchemy Result double supporting scalar/scalars/all."""

    def __init__(
        self,
        *,
        scalar: Any = None,
        scalars: list[Any] | None = None,
        rows: list[Any] | None = None,
        rowcount: int = 1,
    ) -> None:
        self._scalar = scalar
        self._scalars = list(scalars) if scalars is not None else []
        self._rows = list(rows) if rows is not None else []
        self.rowcount = rowcount

    def scalar_one_or_none(self) -> Any:
        return self._scalar

    def scalar(self) -> Any:
        return self._scalar

    def scalars(self) -> _FakeResult:
        return self

    def all(self) -> list[Any]:
        return self._rows if self._rows else self._scalars


class _FakeAsyncSession:
    """Lightweight in-memory AsyncSession double with scripted query results."""

    def __init__(
        self,
        results: list[_FakeResult] | None = None,
        *,
        commit_error: Exception | None = None,
    ) -> None:
        self.results = list(results or [])
        self.commit_error = commit_error
        self.added: list[Any] = []
        self.deleted: list[Any] = []
        self.executed: list[Any] = []
        self.commits = 0
        self.rollbacks = 0
        self.refreshed: list[Any] = []

    async def execute(self, stmt: Any) -> _FakeResult:
        self.executed.append(stmt)
        if not self.results:
            return _FakeResult()
        return self.results.pop(0)

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    async def delete(self, obj: Any) -> None:
        self.deleted.append(obj)

    async def commit(self) -> None:
        if self.commit_error is not None:
            raise self.commit_error
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def refresh(self, obj: Any) -> None:
        if getattr(obj, "id", None) is None:
            obj.id = uuid.uuid4()
        now = datetime.now(UTC)
        if hasattr(obj, "created_at") and getattr(obj, "created_at", None) is None:
            obj.created_at = now
        if hasattr(obj, "updated_at") and getattr(obj, "updated_at", None) is None:
            obj.updated_at = now
        self.refreshed.append(obj)

    async def __aenter__(self) -> _FakeAsyncSession:
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


def _make_pdf_bytes(text: str = "SparseSciBERT achieves 74.2 F1 on SciFact.") -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((72, 72), text)
        return doc.tobytes()


def _make_request(peer: str = "127.0.0.1", headers: list[tuple[bytes, bytes]] | None = None):
    scope = {"type": "http", "client": (peer, 12345), "headers": headers or []}
    return Request(scope)


def _patch_redis(monkeypatch: pytest.MonkeyPatch, fake_r: FakeRedis | None = None) -> FakeRedis:
    store = fake_r if fake_r is not None else FakeRedis()

    async def _get() -> FakeRedis:
        return store

    monkeypatch.setattr(redis_service, "get_redis", _get)
    return store


# ── database/database.py ──────────────────────────────────────────────────────


def test_database_engine_factory_and_session(monkeypatch):
    monkeypatch.setattr(database, "_engine", None)
    monkeypatch.setattr(database, "_session_factory", None)
    monkeypatch.setattr(database.settings, "DATABASE_URL", "   ")

    with pytest.raises(RuntimeError, match="DATABASE_URL"):
        database.get_engine()

    fake_engine = object()
    create_mock = MagicMock(return_value=fake_engine)
    monkeypatch.setattr(database, "create_async_engine", create_mock)
    monkeypatch.setattr(
        database.settings, "DATABASE_URL", "postgresql+asyncpg://u:p@127.0.0.1:5432/db"
    )

    e1 = database.get_engine()
    e2 = database.get_engine()
    assert e1 is fake_engine and e2 is fake_engine
    create_mock.assert_called_once()

    sentinel_session = object()
    sentinel_factory = MagicMock(return_value=sentinel_session)
    monkeypatch.setattr(database, "async_sessionmaker", MagicMock(return_value=sentinel_factory))
    assert database.get_session_factory() is sentinel_factory
    assert database.get_session_factory() is sentinel_factory
    assert database.AsyncSessionLocal() is sentinel_session


@pytest.mark.asyncio
async def test_database_dispose_get_db_and_health(monkeypatch):
    # dispose when None is a no-op
    monkeypatch.setattr(database, "_engine", None)
    monkeypatch.setattr(database, "_session_factory", None)
    await database.dispose_engine()

    class _FakeEngine:
        def __init__(self, fail: bool = False) -> None:
            self.disposed = False
            self.fail = fail

        async def dispose(self) -> None:
            self.disposed = True

        def connect(self):
            fail = self.fail

            @asynccontextmanager
            async def _ctx():
                if fail:
                    raise ConnectionError("db down")

                class _Conn:
                    async def execute(self, _stmt):
                        return None

                yield _Conn()

            return _ctx()

    eng = _FakeEngine()
    monkeypatch.setattr(database, "_engine", eng)
    monkeypatch.setattr(database, "_session_factory", object())
    assert await database.check_db_health() is True

    await database.dispose_engine()
    assert eng.disposed is True
    assert database._engine is None
    assert database._session_factory is None

    monkeypatch.setattr(database, "_engine", _FakeEngine(fail=True))
    assert await database.check_db_health() is False

    # get_db yields cleanly and rolls back on exception
    ok_session = _FakeAsyncSession()
    monkeypatch.setattr(database, "AsyncSessionLocal", lambda: ok_session)
    gen = database.get_db()
    assert await anext(gen) is ok_session
    with pytest.raises(StopAsyncIteration):
        await anext(gen)
    assert ok_session.rollbacks == 0

    err_session = _FakeAsyncSession()
    monkeypatch.setattr(database, "AsyncSessionLocal", lambda: err_session)
    gen2 = database.get_db()
    assert await anext(gen2) is err_session
    with pytest.raises(ValueError, match="boom"):
        await gen2.athrow(ValueError("boom"))
    assert err_session.rollbacks == 1


# ── database/chat_repository.py ───────────────────────────────────────────────


@pytest.mark.asyncio
async def test_chat_repository_crud():
    uid = str(uuid.uuid4())
    cid = str(uuid.uuid4())
    db = _FakeAsyncSession()

    chat = await chat_repository.create_chat(db, uid, title="  My Title  ", llm_id="qwen3.5:4b")
    assert chat.title == "My Title"
    assert db.commits == 1

    # get_user_chats
    db_list = _FakeAsyncSession([_FakeResult(scalars=[chat])])
    chats = await chat_repository.get_user_chats(db_list, uid)
    assert len(chats) == 1

    # get_chat with and without user_id
    db_get = _FakeAsyncSession([_FakeResult(scalar=chat), _FakeResult(scalar=None)])
    assert await chat_repository.get_chat(db_get, cid, user_id=uid) is chat
    assert await chat_repository.get_chat(db_get, cid) is None

    # update_chat_title with and without user_id
    db_title = _FakeAsyncSession([_FakeResult(), _FakeResult()])
    await chat_repository.update_chat_title(db_title, cid, "A" * 300, user_id=uid)
    await chat_repository.update_chat_title(db_title, cid, "Short")
    assert db_title.commits == 2

    # update_chat_settings covers all optional fields and blank title fallback
    db_set = _FakeAsyncSession([_FakeResult(), _FakeResult(scalar=chat)])
    updated = await chat_repository.update_chat_settings(
        db_set, cid, title="   ", llm_id="m2", user_id=uid
    )
    assert updated is chat
    assert db_set.commits == 1

    # delete_chat missing -> False, found -> True
    db_del = _FakeAsyncSession([_FakeResult(scalar=None), _FakeResult(scalar=chat)])
    assert await chat_repository.delete_chat(db_del, cid, uid) is False
    assert await chat_repository.delete_chat(db_del, cid, uid) is True
    assert db_del.deleted == [chat]

    # save_message & get_chat_messages
    db_msg = _FakeAsyncSession([_FakeResult(), _FakeResult(scalars=[SimpleNamespace(role="user")])])
    msg = await chat_repository.save_message(
        db_msg, cid, "assistant", "Answer", confidence=0.8, source="rag", sources=[{"page": 1}]
    )
    assert msg.content == "Answer"
    assert msg.sources == [{"page": 1}]
    msgs = await chat_repository.get_chat_messages(db_msg, cid)
    assert len(msgs) == 1


# ── database/job_repository.py ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_job_repository_lifecycle_and_recovery():
    cid1 = str(uuid.uuid4())
    cid2 = str(uuid.uuid4())
    jid = str(uuid.uuid4())
    pid = str(uuid.uuid4())
    sid = str(uuid.uuid4())

    db = _FakeAsyncSession()
    job = await job_repository.create_job(db, cid1, "ingest", paper_id=pid, payload={"a": 1})
    assert job.status == "queued"
    assert job.payload == {"a": 1}

    # get_job, get_latest_job, get_active_job, list_chat_jobs
    db_q = _FakeAsyncSession(
        [
            _FakeResult(scalar=job),
            _FakeResult(scalar=job),
            _FakeResult(scalar=job),
            _FakeResult(scalars=[job]),
            _FakeResult(scalars=[job]),
        ]
    )
    assert await job_repository.get_job(db_q, jid) is job
    assert await job_repository.get_latest_job(db_q, cid1, "ingest") is job
    assert await job_repository.get_active_job(db_q, cid1, "ingest") is job
    assert len(await job_repository.list_chat_jobs(db_q, cid1, job_type="ingest")) == 1
    assert len(await job_repository.list_chat_jobs(db_q, cid1)) == 1

    # get_latest_jobs_for_chats empty + deduplication (keeps first newest per chat)
    assert await job_repository.get_latest_jobs_for_chats(db_q, [], "ingest") == {}
    j_new = SimpleNamespace(chat_id=cid1, id=uuid.uuid4())
    j_old = SimpleNamespace(chat_id=cid1, id=uuid.uuid4())
    j_other = SimpleNamespace(chat_id=cid2, id=uuid.uuid4())
    db_batch = _FakeAsyncSession([_FakeResult(scalars=[j_new, j_old, j_other])])
    latest_map = await job_repository.get_latest_jobs_for_chats(db_batch, [cid1, cid2], "ingest")
    assert latest_map[cid1] is j_new
    assert latest_map[cid2] is j_other
    pg_sql = str(db_batch.executed[0].compile(dialect=postgresql.dialect()))
    assert "DISTINCT ON (jobs.chat_id)" in pg_sql
    assert "ORDER BY jobs.chat_id ASC, jobs.created_at DESC" in pg_sql

    # mark_job_running missing -> None, found -> updates attempts & started_at
    db_run_none = _FakeAsyncSession([_FakeResult(scalar=None)])
    assert await job_repository.mark_job_running(db_run_none, jid, "w1") is None
    job_obj = SimpleNamespace(
        id=uuid.UUID(jid),
        status="queued",
        worker_id=None,
        attempts=0,
        started_at=None,
        heartbeat_at=None,
        error="old",
    )
    db_run = _FakeAsyncSession([_FakeResult(scalar=job_obj)])
    started = await job_repository.mark_job_running(db_run, jid, "w1")
    assert started is job_obj
    assert "UPDATE jobs SET" in str(db_run.executed[0])
    assert "RETURNING" in str(db_run.executed[0]).upper()

    # heartbeat, finish, cancel, is_cancelled
    db_ops = _FakeAsyncSession(
        [
            _FakeResult(),
            _FakeResult(),
            _FakeResult(rowcount=1),
            _FakeResult(rowcount=0),
            _FakeResult(scalar=True),
            _FakeResult(scalar=None),
        ]
    )
    await job_repository.heartbeat_job(db_ops, jid)
    await job_repository.finish_job(
        db_ops, jid, "succeeded", result={"ok": True}, error="x" * 5000, duration_ms=42
    )
    assert await job_repository.request_job_cancel(db_ops, jid) is True
    assert await job_repository.request_job_cancel(db_ops, jid) is False
    assert await job_repository.is_job_cancelled(db_ops, jid) is True
    assert await job_repository.is_job_cancelled(db_ops, jid) is False

    # start_job_stage, finish_job_stage, get_job_stages, get_completed_stage_keys
    db_st = _FakeAsyncSession()
    stage = await job_repository.start_job_stage(
        db_st, jid, cid1, "summarization", paper_id=pid, fingerprint="fp1"
    )
    assert stage.status == "running"
    await job_repository.finish_job_stage(
        db_st,
        sid,
        "succeeded",
        duration_ms=100,
        output_pointer="p" * 300,
        error="e" * 5000,
        model_name="qwen3.5:4b",
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
    )
    stage_row = SimpleNamespace(
        stage_name="summarization",
        paper_id=uuid.UUID(pid),
        status="succeeded",
        duration_ms=100,
        model_name="qwen3.5:4b",
        input_tokens=10,
        output_tokens=20,
        total_tokens=30,
        output_pointer="ptr",
        error=None,
    )
    db_read = _FakeAsyncSession(
        [
            _FakeResult(scalars=[stage_row]),
            _FakeResult(rows=[(uuid.UUID(pid), "summarization"), (None, "comparison")]),
        ]
    )
    stages = await job_repository.get_job_stages(db_read, jid)
    assert stages[0]["stage"] == "summarization" and stages[0]["paper_id"] == pid
    keys = await job_repository.get_completed_stage_keys(db_read, cid1, fingerprint="fp1")
    assert keys == {(pid, "summarization"), (None, "comparison")}

    # recover_stale_jobs: empty, analyze+ingest mixed, with worker_id filter
    db_rec_empty = _FakeAsyncSession([_FakeResult(rows=[])])
    assert await job_repository.recover_stale_jobs(db_rec_empty) == 0

    stale_rows = [
        (uuid.uuid4(), uuid.UUID(cid1), "analyze"),
        (uuid.uuid4(), uuid.UUID(cid2), "ingest"),
    ]
    db_rec = _FakeAsyncSession([_FakeResult(rows=stale_rows), _FakeResult(), _FakeResult()])
    assert await job_repository.recover_stale_jobs(db_rec, stale_seconds=60) == 2
    assert len(db_rec.executed) == 3  # select + update jobs + update PaperAnalysis

    db_rec_ingest = _FakeAsyncSession(
        [_FakeResult(rows=[(uuid.uuid4(), uuid.UUID(cid2), "ingest")]), _FakeResult()]
    )
    assert await job_repository.recover_stale_jobs(db_rec_ingest) == 1
    assert len(db_rec_ingest.executed) == 2  # no PaperAnalysis update for ingest-only


# ── database/paper_repository.py ──────────────────────────────────────────────


@pytest.mark.asyncio
async def test_paper_repository_operations():
    cid = str(uuid.uuid4())
    pid = str(uuid.uuid4())
    fid = str(uuid.uuid4())
    linked_pid = str(uuid.uuid4())
    paper = SimpleNamespace(id=uuid.UUID(pid), chat_id=uuid.UUID(cid))

    db_reads = _FakeAsyncSession(
        [
            _FakeResult(scalar=paper),
            _FakeResult(scalar=paper),
            _FakeResult(scalars=[paper]),
            _FakeResult(scalar=3),
            _FakeResult(scalars=[uuid.UUID(pid)]),
            _FakeResult(rows=[(uuid.UUID(pid), "stored.pdf"), (uuid.uuid4(), "")]),
            _FakeResult(scalar="stored.pdf"),
            _FakeResult(scalar=None),
            _FakeResult(scalar=uuid.UUID(pid)),
            _FakeResult(scalar=None),
        ]
    )
    assert await paper_repository.get_paper_analysis(db_reads, pid, chat_id=cid) is paper
    assert await paper_repository.get_paper_by_hash(db_reads, cid, "abc") is paper
    assert len(await paper_repository.get_chat_analyses(db_reads, cid)) == 1
    assert await paper_repository.count_chat_papers(db_reads, cid) == 3
    assert await paper_repository.get_chat_paper_ids(db_reads, cid) == [pid]
    assert await paper_repository.get_chat_paper_filenames(db_reads, cid) == {pid: "stored.pdf"}
    assert await paper_repository.get_paper_filename(db_reads, pid, chat_id=cid) == "stored.pdf"
    assert await paper_repository.get_paper_filename(db_reads, pid, chat_id=cid) is None
    assert await paper_repository.paper_exists(db_reads, pid, chat_id=cid) is True
    assert await paper_repository.paper_exists(db_reads, pid, chat_id=cid) is False

    # update_paper_analysis rejects disallowed field, permits allowed fields
    db_upd = _FakeAsyncSession()
    with pytest.raises(ValueError, match="Disallowed"):
        await paper_repository.update_paper_analysis(db_upd, pid, bad_column="nope")
    await paper_repository.update_paper_analysis(db_upd, pid, chat_id=cid, refined_summary="ok")
    assert db_upd.commits == 1

    # delete_paper_analysis
    db_del = _FakeAsyncSession([_FakeResult(scalar=None), _FakeResult(scalar=paper)])
    assert await paper_repository.delete_paper_analysis(db_del, pid, cid) is False
    assert await paper_repository.delete_paper_analysis(db_del, pid, cid) is True

    # save_triples & get_paper_triples
    db_tr = _FakeAsyncSession()
    await triple_repository.save_triples(
        db_tr,
        pid,
        cid,
        [
            {"subject": "A", "relation": "USES", "object": "B", "is_supported": True},
            {"subject": "C", "relation": "BEATS", "object": "D", "is_supported": False},
        ],
    )
    assert len(db_tr.added) == 2
    triple_row = SimpleNamespace(
        id=uuid.uuid4(),
        subject="A",
        relation="USES",
        object="B",
        confidence=0.9,
        faithfulness_score=0.8,
        is_supported=True,
        verified_override=None,
        rejected_reason=None,
    )
    db_tr_get = _FakeAsyncSession([_FakeResult(scalars=[triple_row])])
    assert (await triple_repository.get_paper_triples(db_tr_get, pid, supported_only=True))[0][
        "subject"
    ] == "A"

    # save tables, figures, references
    db_save = _FakeAsyncSession()
    await paper_repository.save_paper_tables(
        db_save, pid, cid, [SimpleNamespace(page=0, caption="T1", rows=[["1"]], markdown="|1|")]
    )
    await paper_repository.save_paper_figures(
        db_save,
        pid,
        cid,
        [
            SimpleNamespace(
                page=1, caption="F1", image_path="/x.png", width=10, height=20, ocr_text="o"
            )
        ],
    )
    await paper_repository.save_paper_references(
        db_save,
        pid,
        cid,
        [
            {
                "raw_text": "Ref 1",
                "title": "Paper",
                "authors": ["A"],
                "year": 2023,
                "doi": "10.1/x",
                "arxiv_id": "2301.00001",
                "linked_paper_id": linked_pid,
            }
        ],
    )
    assert db_save.commits == 3

    # grouped & per-paper getters
    tbl_row = SimpleNamespace(
        id=uuid.uuid4(), paper_id=uuid.UUID(pid), page=0, caption="T1", rows=[], markdown=""
    )
    fig_row = SimpleNamespace(
        id=uuid.UUID(fid),
        paper_id=uuid.UUID(pid),
        page=1,
        caption="F1",
        image_path="/x.png",
        width=10,
        height=20,
        ocr_text="ocr",
    )
    ref_row = SimpleNamespace(
        id=uuid.uuid4(),
        paper_id=uuid.UUID(pid),
        raw_text="raw",
        title="T",
        authors=["A"],
        year=2024,
        doi=None,
        arxiv_id=None,
        linked_paper_id=uuid.UUID(linked_pid),
    )
    db_grp = _FakeAsyncSession(
        [
            _FakeResult(scalars=[tbl_row]),
            _FakeResult(rows=[(uuid.UUID(fid), uuid.UUID(pid), 1, "F1", "ocr", 10, 20, True)]),
            _FakeResult(scalars=[ref_row]),
            _FakeResult(scalar=fig_row),
            _FakeResult(scalar="/x.png"),
            _FakeResult(scalars=[tbl_row]),
            _FakeResult(rows=[(uuid.UUID(fid), 1, "F1", 10, 20, "ocr", True)]),
            _FakeResult(scalars=[ref_row]),
        ]
    )
    assert (await paper_repository.get_chat_tables_grouped(db_grp, cid))[pid][0]["page"] == 1
    grouped_fig = (await paper_repository.get_chat_figures_grouped(db_grp, cid))[pid][0]
    assert grouped_fig["has_image"] is True
    assert grouped_fig["caption"] == "F1" and grouped_fig["ocr_text"] == "ocr"
    assert "image_path" not in grouped_fig
    assert (await paper_repository.get_chat_references_grouped(db_grp, cid))[pid][0][
        "linked_paper_id"
    ] == linked_pid
    assert await paper_repository.get_paper_figure_by_id(db_grp, cid, pid, fid) is fig_row
    assert await paper_repository.get_paper_figure_image_path(db_grp, cid, pid, fid) == "/x.png"
    assert (await paper_repository.get_paper_tables(db_grp, pid, chat_id=cid, limit=5, offset=2))[
        0
    ]["page"] == 1
    fig_item_repo = (
        await paper_repository.get_paper_figures(db_grp, pid, chat_id=cid, limit=5, offset=2)
    )[0]
    assert fig_item_repo["has_image"] is True and "image_path" not in fig_item_repo
    assert (
        await paper_repository.get_paper_references(db_grp, pid, chat_id=cid, limit=5, offset=2)
    )[0]["title"] == "T"
    for stmt in db_grp.executed[-3:]:
        sql = str(stmt.compile(dialect=postgresql.dialect()))
        assert "LIMIT" in sql and "OFFSET" in sql

    # comparison upsert (insert + update) and get
    existing_comp = SimpleNamespace(id=uuid.uuid4())
    db_comp = _FakeAsyncSession(
        [
            _FakeResult(scalar=None),
            _FakeResult(scalar=existing_comp),
            _FakeResult(scalar=existing_comp),
        ]
    )
    await paper_repository.save_comparison(db_comp, cid, {"h": []}, ["p1"], "trends", "pos")
    updated_comp = await paper_repository.save_comparison(
        db_comp, cid, {"h": [1]}, ["p2"], "t2", "p2"
    )
    assert updated_comp is existing_comp and updated_comp.ranking == ["p2"]
    assert await paper_repository.get_comparison(db_comp, cid) is existing_comp

    # literature review upsert (insert + update) and get
    existing_lr = SimpleNamespace(id=uuid.uuid4())
    db_lr = _FakeAsyncSession(
        [
            _FakeResult(scalar=None),
            _FakeResult(scalar=existing_lr),
            _FakeResult(scalar=existing_lr),
        ]
    )
    await paper_repository.save_literature_review(
        db_lr,
        cid,
        themes=["T"],
        review_text="R",
        research_gaps_summary="G",
        future_directions="F",
        cross_paper_gaps=[{"gap": "g"}],
        cross_paper_novelty=7.5,
        field_insight="I",
        overall_quality=8.0,
        bibliography=[{"title": "B"}],
    )
    updated_lr = await paper_repository.save_literature_review(
        db_lr,
        cid,
        themes=["T2"],
        review_text="R2",
        research_gaps_summary="G2",
        future_directions="F2",
        cross_paper_gaps=[],
        cross_paper_novelty=6.0,
        field_insight="I2",
        overall_quality=7.0,
    )
    assert updated_lr is existing_lr and updated_lr.themes == ["T2"]
    assert await paper_repository.get_literature_review(db_lr, cid) is existing_lr

    # graph snapshot upsert (insert + update) and get_chat_snapshots
    existing_snap = SimpleNamespace(id=uuid.uuid4())
    db_snap = _FakeAsyncSession(
        [
            _FakeResult(scalar=None),
            _FakeResult(scalar=existing_snap),
            _FakeResult(scalars=[existing_snap]),
        ]
    )
    snap_kwargs = {
        "paper_year": 2024,
        "paper_label": "P" * 300,
        "snapshot_order": 1,
        "node_count": 10,
        "edge_count": 5,
        "gap_count": 2,
        "node_delta": 10,
        "edge_delta": 5,
        "gap_delta": 2,
        "gaps_closed": 0,
        "gaps_opened": 2,
        "closure_rate": 0.0,
        "velocity": 1.0,
        "gap_keys": ["k1"],
        "gaps_detail": [{"gap": "g1"}],
    }
    await snapshot_repository.save_snapshot(db_snap, cid, pid, **snap_kwargs)
    updated_snap = await snapshot_repository.save_snapshot(db_snap, cid, pid, **snap_kwargs)
    assert updated_snap is existing_snap and len(updated_snap.paper_label) == 255
    assert await snapshot_repository.get_chat_snapshots(db_snap, cid) == [existing_snap]


# ── services/redis_service.py ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_redis_service_lifecycle_memory_tokens_and_rate_limits(monkeypatch):
    # Reset module globals safely
    monkeypatch.setattr(redis_service, "_redis", None)
    monkeypatch.setattr(redis_service, "_redis_lock", None)
    monkeypatch.setattr(redis_service, "_redis_lock_loop", None)

    class _ClosableFakeRedis(FakeRedis):
        def __init__(self) -> None:
            super().__init__()
            self.closed = False

        async def aclose(self) -> None:
            self.closed = True

    created = _ClosableFakeRedis()

    async def _from_url(*_a, **_kw):
        return created

    monkeypatch.setattr(redis_service.aioredis, "from_url", _from_url)
    r1 = await redis_service.get_redis()
    r2 = await redis_service.get_redis()
    assert r1 is created and r2 is created
    assert await redis_service.check_redis_health() is True

    await redis_service.close_redis()
    assert created.closed is True
    assert redis_service._redis is None

    # Health failure branch
    class _BrokenRedis:
        async def ping(self) -> bool:
            raise ConnectionError("down")

        async def get(self, _k: str):
            raise ConnectionError("down")

        async def incr(self, _k: str):
            raise ConnectionError("down")

        async def delete(self, _k: str):
            raise ConnectionError("down")

        async def eval(self, *_a):
            raise ConnectionError("down")

    async def _broken():
        return _BrokenRedis()

    monkeypatch.setattr(redis_service, "get_redis", _broken)
    assert await redis_service.check_redis_health() is False
    assert await redis_service.get_chat_version("c1") == 0
    assert await redis_service.bump_chat_version("c1") == 0
    assert await redis_service.check_rate_limit("s", "i", 5, 60) == (True, 0)
    assert await redis_service.get_login_failures("k") == (0, 0)
    assert await redis_service.record_login_failure("k", 60) == 0
    await redis_service.clear_login_failures("k")

    # Happy paths + edge cases on FakeRedis
    fake = _patch_redis(monkeypatch)
    assert await redis_service.get_chat_version("c1") == 0
    assert await redis_service.bump_chat_version("c1") == 1
    assert await redis_service.get_chat_version("c1") == 1

    # Blocklist & refresh tokens (including bytes return and empty jti)
    await redis_service.blocklist_token("", 60)
    await redis_service.blocklist_token("j0", 0)
    assert await redis_service.is_token_blocked("") is True
    assert await redis_service.is_token_blocked("j0") is False
    await redis_service.blocklist_token("j1", 30)
    assert await redis_service.is_token_blocked("j1") is True

    await redis_service.store_refresh_token("r1", "u1")
    await redis_service.store_refresh_token("r2", "u2", ttl_seconds=0)
    assert fake.ttls["refresh:r2"] == 1
    assert await redis_service.consume_refresh_token("r1") == "u1"
    assert await redis_service.consume_refresh_token("r1") is None
    fake.kv["refresh:rbytes"] = b"u-bytes"  # type: ignore[assignment]
    assert await redis_service.consume_refresh_token("rbytes") == "u-bytes"
    await redis_service.revoke_refresh_token("")
    await redis_service.revoke_refresh_token("r2")
    assert "refresh:r2" not in fake.kv

    # Rate limit via Lua eval fallback (FakeRedis has no eval) and with eval
    allowed1, retry1 = await redis_service.check_rate_limit("login", "ip1", 1, 30)
    allowed2, retry2 = await redis_service.check_rate_limit("login", "ip1", 1, 30)
    assert (allowed1, retry1) == (True, 0)
    assert allowed2 is False and retry2 == 30

    async def _fake_eval(_script, _numkeys, key, window):
        count = await fake.incr(key)
        fake.ttls[key] = -1  # exercise window fallback when ttl <= 0
        return count

    fake.eval = _fake_eval  # type: ignore[attr-defined]
    allowed3, retry3 = await redis_service.check_rate_limit("login", "ip1", 1, 45)
    assert allowed3 is False and retry3 == 45

    # Login failures
    assert await redis_service.get_login_failures("lf1") == (0, 0)
    assert await redis_service.record_login_failure("lf1", 90) == 1
    count, _ttl = await redis_service.get_login_failures("lf1")
    assert count == 1
    await redis_service.clear_login_failures("lf1")
    assert await redis_service.get_login_failures("lf1") == (0, 0)

    # Sessions (bytes + consume)
    await redis_service.save_session("s1", {"token": "t", "user": {"id": "u1"}})
    assert await redis_service.get_session("s1", consume=False) == {
        "token": "t",
        "user": {"id": "u1"},
    }
    assert await redis_service.get_session("s1", consume=True) == {
        "token": "t",
        "user": {"id": "u1"},
    }
    assert await redis_service.get_session("s1") is None
    fake.kv["session:s2"] = json.dumps({"token": "t2"}).encode("utf-8")  # type: ignore[assignment]
    assert await redis_service.get_session("s2") == {"token": "t2"}
    await redis_service.delete_session("s2")
    assert await redis_service.get_session("s2") is None


# ── services/auth_service.py ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_auth_service_full_edge_cases(monkeypatch):
    fake_r = _patch_redis(monkeypatch)
    monkeypatch.setattr(settings, "SECRET_KEY", _TEST_SECRET)

    # _verify_password invalid salt or >72 UTF-8 bytes returns False
    assert auth_service._verify_password("pw", "not-a-bcrypt-hash") is False
    assert (
        auth_service._verify_password("a" * 73, auth_service._hash_password("StrongPass99!"))
        is False
    )
    assert (
        auth_service._verify_password("é" * 37, auth_service._hash_password("StrongPass99!"))
        is False
    )

    # validate_password edge cases
    with pytest.raises(ValueError, match="at least"):
        auth_service.validate_password("short")
    with pytest.raises(ValueError, match="too common"):
        auth_service.validate_password("password1234")
    with pytest.raises(ValueError, match="72 UTF-8 bytes"):
        auth_service.validate_password("a" * 73)
    with pytest.raises(ValueError, match="72 UTF-8 bytes"):
        auth_service.validate_password("é" * 37)
    auth_service.validate_password("UniqueStrongPass!9")

    # decode_token edge cases
    with pytest.raises(ValueError, match="Invalid or expired"):
        await auth_service.decode_token("not.a.jwt")

    ref_wrong_type, _ = auth_service._create_refresh_token("u1", "alice")
    with pytest.raises(ValueError, match="type"):
        await auth_service.decode_token(ref_wrong_type)

    no_jti = jwt.encode(
        {"sub": "u1", "type": "access", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        _TEST_SECRET,
        algorithm=ALGORITHM,
    )
    with pytest.raises(ValueError, match="jti"):
        await auth_service.decode_token(no_jti)

    good_acc, good_jti = auth_service._create_token("u1", "alice", "access", 5)
    assert (await auth_service.decode_token(good_acc))["sub"] == "u1"
    await redis_service.blocklist_token(good_jti, 60)
    with pytest.raises(ValueError, match="revoked"):
        await auth_service.decode_token(good_acc)

    # register_user happy, dup email, dup username, IntegrityError
    db_ok = _FakeAsyncSession([_FakeResult(scalar=None), _FakeResult(scalar=None)])
    user = await auth_service.register_user(
        db_ok, " Alice@Example.com ", " alice ", "StrongPass99!"
    )
    assert user.email == "alice@example.com" and user.username == "alice"

    db_dup_email = _FakeAsyncSession([_FakeResult(scalar=user)])
    with pytest.raises(ValueError, match=r"^Email or username already registered\.$"):
        await auth_service.register_user(db_dup_email, "alice@example.com", "bob", "StrongPass99!")

    db_dup_user = _FakeAsyncSession([_FakeResult(scalar=None), _FakeResult(scalar=user)])
    with pytest.raises(ValueError, match=r"^Email or username already registered\.$"):
        await auth_service.register_user(db_dup_user, "bob@example.com", "alice", "StrongPass99!")

    db_integrity = _FakeAsyncSession(
        [_FakeResult(scalar=None), _FakeResult(scalar=None)],
        commit_error=IntegrityError("dup", {}, Exception("unique")),
    )
    with pytest.raises(ValueError, match=r"^Email or username already registered\.$"):
        await auth_service.register_user(db_integrity, "c@example.com", "carol", "StrongPass99!")
    assert db_integrity.rollbacks == 1

    # login_user happy, missing user, wrong password, inactive user
    uid = uuid.uuid4()
    pw_hash = auth_service._hash_password("StrongPass99!")
    active_user = SimpleNamespace(
        id=uid, email="alice@example.com", username="alice", hashed_password=pw_hash, is_active=True
    )
    inactive_user = SimpleNamespace(
        id=uid,
        email="alice@example.com",
        username="alice",
        hashed_password=pw_hash,
        is_active=False,
    )
    tokens = await auth_service.login_user(
        _FakeAsyncSession([_FakeResult(scalar=active_user)]), "alice@example.com", "StrongPass99!"
    )
    assert tokens["user"]["id"] == str(uid)

    for res_user, pw in [
        (None, "StrongPass99!"),
        (active_user, "Wrong"),
        (inactive_user, "StrongPass99!"),
    ]:
        with pytest.raises(ValueError, match="Invalid email or password"):
            await auth_service.login_user(
                _FakeAsyncSession([_FakeResult(scalar=res_user)]), "alice@example.com", pw
            )

    # rotate_refresh_token branches
    with pytest.raises(ValueError, match="Invalid or expired refresh"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), "bad")

    access_tok = auth_service._create_access_token(str(uid), "alice")
    with pytest.raises(ValueError, match="type"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), access_tok)

    malformed = jwt.encode(
        {"type": "refresh", "exp": datetime.now(UTC) + timedelta(minutes=5)},
        _TEST_SECRET,
        algorithm=ALGORITHM,
    )
    with pytest.raises(ValueError, match="Malformed"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), malformed)

    ref_tok, ref_jti = auth_service._create_refresh_token(str(uid), "alice")
    with pytest.raises(ValueError, match="revoked"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), ref_tok)

    await redis_service.store_refresh_token(ref_jti, "different-user", 300)
    with pytest.raises(ValueError, match="revoked"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), ref_tok)

    bad_uuid_ref, bad_uuid_jti = auth_service._create_refresh_token("not-a-uuid", "alice")
    await redis_service.store_refresh_token(bad_uuid_jti, "not-a-uuid", 300)
    with pytest.raises(ValueError, match="Invalid user identifier"):
        await auth_service.rotate_refresh_token(_FakeAsyncSession(), bad_uuid_ref)

    await redis_service.store_refresh_token(ref_jti, str(uid), 300)
    with pytest.raises(ValueError, match="unavailable"):
        await auth_service.rotate_refresh_token(
            _FakeAsyncSession([_FakeResult(scalar=inactive_user)]), ref_tok
        )

    await redis_service.store_refresh_token(ref_jti, str(uid), 300)
    rotated = await auth_service.rotate_refresh_token(
        _FakeAsyncSession([_FakeResult(scalar=active_user)]), ref_tok
    )
    assert rotated["user"]["username"] == "alice"

    # logout_user: mismatched refresh sub NOT revoked; invalid JWTs skipped safely
    other_ref, other_jti = auth_service._create_refresh_token("other-uid", "bob")
    await redis_service.store_refresh_token(other_jti, "other-uid", 300)
    await auth_service.logout_user(access_tok, refresh_token=other_ref)
    assert await fake_r.exists(f"refresh:{other_jti}") == 1

    await auth_service.logout_user("bad-access", refresh_token=other_ref)
    assert await fake_r.exists(f"refresh:{other_jti}") == 0
    await auth_service.logout_user("bad-access", refresh_token="bad-refresh")

    # create/restore/remove session with UA binding
    sid = await auth_service.create_session(
        access_tok, {"id": str(uid)}, refresh_token=rotated["refresh_token"], user_agent="UA-1"
    )
    assert await auth_service.restore_session(sid, user_agent="UA-2", consume=False) is None
    restored = await auth_service.restore_session(sid, user_agent="UA-1", consume=False)
    assert restored is not None and restored["token"] == access_tok
    await auth_service.remove_session(sid)
    assert await auth_service.restore_session(sid, user_agent="UA-1", consume=False) is None

    sid_no_ref = await auth_service.create_session(access_tok, {"id": str(uid)})
    assert await auth_service.restore_session(sid_no_ref, user_agent="", consume=True) is not None
    await auth_service.remove_session(sid_no_ref)


# ── services/chat_service.py ──────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_chat_service_process_stream_history_and_delete(monkeypatch, tmp_path):
    fake_r = _patch_redis(monkeypatch)
    monkeypatch.setattr(chat_service, "BASE_DIR", str(tmp_path))

    # _build_history trims, skips blanks, truncates long assistant replies
    long_assistant = "A" * 350
    raw_msgs = [{"role": "user", "content": f"q{i}"} for i in range(MAX_HISTORY + 2)]
    raw_msgs.append({"role": "user", "content": "   "})
    raw_msgs.append({"role": "assistant", "content": long_assistant})
    built = chat_service._build_history(raw_msgs)
    assert "…" in built
    assert "q0" not in built

    saved: list[dict[str, Any]] = []

    async def _fake_save(_db, _cid, role, content, **kwargs):
        saved.append({"role": role, "content": content, **kwargs})

    monkeypatch.setattr(chat_service, "save_message", _fake_save)

    # process_chat happy + error fallback
    async def _qa_ok(**kwargs):
        assert len(kwargs["query"]) == MAX_Q_CHARS
        return {
            "answer": "Grounded answer",
            "source": "rag",
            "confidence": 0.9,
            "sources": [{"page": 1}],
            "abstained": False,
        }

    chat_uid = str(uuid.uuid4())
    monkeypatch.setattr(chat_service, "run_qa_system", _qa_ok)
    res = await chat_service.process_chat(
        chat_uid, "x" * (MAX_Q_CHARS + 50), "qwen3.5:4b", _FakeAsyncSession()
    )  # type: ignore[arg-type]
    assert res["answer"] == "Grounded answer"
    assert len(saved) == 2

    async def _qa_boom(**_kwargs):
        raise RuntimeError("qa down")

    saved.clear()
    monkeypatch.setattr(chat_service, "run_qa_system", _qa_boom)
    err_res = await chat_service.process_chat(chat_uid, "hello", "qwen3.5:4b", _FakeAsyncSession())  # type: ignore[arg-type]
    assert err_res["source"] == "error"
    assert err_res["answer"] == "Unable to generate an answer right now."
    assert [m["role"] for m in saved] == ["user"]

    # stream_chat_events happy, empty response, upstream error, and failure
    async def _stream_ok(**_kwargs):
        yield {"type": "sources", "sources": [{"page": 2}], "confidence": 0.7, "abstained": False}
        yield "Hello "
        yield ""
        yield "world [1][9]"

    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _stream_ok)
    monkeypatch.setattr(chat_service, "sanitize_citations", lambda text, n: f"{text}|n={n}")
    saved.clear()
    events = [
        ev
        async for ev in chat_service.stream_chat_events(
            chat_uid,
            "question",
            "qwen3.5:4b",
            _FakeAsyncSession(),  # type: ignore[arg-type]
        )
    ]
    assert events[:2] == ["Hello ", "world [1][9]"]
    assert events[-1]["type"] == "sources"
    assert events[-1]["answer"] == "Hello world [1][9]|n=1"
    assert len(saved) == 2

    async def _stream_empty(**_kwargs):
        yield {"type": "sources", "sources": [], "confidence": 0.0, "abstained": True}

    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _stream_empty)
    saved.clear()
    empty_events = [
        ev
        async for ev in chat_service.stream_chat_events(
            chat_uid,
            "q",
            "qwen3.5:4b",
            _FakeAsyncSession(),  # type: ignore[arg-type]
        )
    ]
    assert empty_events[-1]["type"] == "sources"
    assert len(saved) == 1  # only user message persisted

    async def _stream_upstream_err(**_kwargs):
        yield "partial "
        yield {"type": "error", "detail": "secret-ollama-detail"}

    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _stream_upstream_err)
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    saved.clear()
    up_events = [
        ev
        async for ev in chat_service.stream_chat_events(
            chat_uid,
            "q",
            "qwen3.5:4b",
            _FakeAsyncSession(),  # type: ignore[arg-type]
        )
    ]
    assert up_events == ["partial ", {"type": "error", "detail": "Stream error."}]
    assert [m["role"] for m in saved] == ["user"]
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")

    async def _stream_boom(**_kwargs):
        yield "partial "
        raise RuntimeError("stream boom")

    monkeypatch.setattr(chat_service, "stream_qa_with_sources", _stream_boom)
    saved.clear()
    boom_events = [
        ev
        async for ev in chat_service.stream_chat_events(
            chat_uid,
            "q",
            "qwen3.5:4b",
            _FakeAsyncSession(),  # type: ignore[arg-type]
        )
    ]
    assert boom_events == ["partial ", {"type": "error", "detail": "Stream error."}]
    assert [m["role"] for m in saved] == ["user"]

    # load_chat_history
    monkeypatch.setattr(
        chat_service,
        "get_chat_messages",
        lambda _db, _cid: _aval(
            [
                SimpleNamespace(
                    id="m1",
                    role="user",
                    content="hi",
                    source=None,
                    query_type=None,
                    confidence=None,
                    sources=None,
                )
            ]
        ),
    )
    hist = await chat_service.load_chat_history("c1", _FakeAsyncSession())  # type: ignore[arg-type]
    assert hist == [
        {
            "id": "m1",
            "role": "user",
            "content": "hi",
            "source": None,
            "query_type": None,
            "confidence": None,
            "sources": [],
        }
    ]

    # delete_chat_session cleans directory and handles Neo4j False + Exception
    chat_dir = tmp_path / "c1"
    chat_dir.mkdir()
    (chat_dir / "file.pdf").write_bytes(b"%PDF-1.4")

    import src.paperloom.knowledge_graph.store as neo_store

    class _FakeNeo4jFalse:
        def delete_chat_graph(self, _cid: str) -> bool:
            return False

    monkeypatch.setattr(neo_store, "Neo4jService", _FakeNeo4jFalse)
    monkeypatch.setattr(chat_service, "invalidate_qa_cache", lambda _cid: None)
    monkeypatch.setattr(chat_service, "invalidate_retriever_cache", lambda _cid: None)
    monkeypatch.setattr(chat_service, "async_delete_by_chat", lambda _cid: _aval(None))

    res_false = await chat_service.delete_chat_session("c1")
    assert "neo4j:returned_false" in res_false["failures"]
    assert not chat_dir.exists()
    assert await fake_r.get("chat_version:c1") == "1"

    class _FakeNeo4jErr:
        def delete_chat_graph(self, _cid: str) -> bool:
            raise RuntimeError("neo4j down")

    monkeypatch.setattr(neo_store, "Neo4jService", _FakeNeo4jErr)
    res_err = await chat_service.delete_chat_session("c1")
    assert any("neo4j:neo4j down" in f for f in res_err["failures"])


# ── api/deps.py & api/main.py & api/health_router.py ──────────────────────────


@pytest.mark.asyncio
async def test_deps_edge_cases(monkeypatch):
    # get_client_ip: no client, untrusted peer, trusted peer with/without XFF
    no_client_req = Request({"type": "http", "headers": []})
    assert deps.get_client_ip(no_client_req) == "unknown"

    monkeypatch.setattr(deps.settings, "TRUSTED_PROXIES", "10.0.0.1")
    req_empty_xff = _make_request("10.0.0.1", [(b"x-forwarded-for", b"")])
    assert deps.get_client_ip(req_empty_xff) == "10.0.0.1"
    req_xff = _make_request("10.0.0.1", [(b"x-forwarded-for", b" 9.8.7.6 , 10.0.0.1")])
    assert deps.get_client_ip(req_xff) == "9.8.7.6"

    # get_ua_hash
    ua_req = _make_request(headers=[(b"user-agent", b"pytest-agent")])
    assert len(deps.get_ua_hash(ua_req)) == 16
    assert deps.get_ua_hash(ua_req) == hashlib.sha256(b"pytest-agent").hexdigest()[:16]

    # enforce_rate_limit allowed & blocked (with explicit subject)
    monkeypatch.setattr(deps, "check_rate_limit", lambda *_a: _aval((True, 0)))
    await deps.enforce_rate_limit(ua_req, "scope", 5, 60, subject="u1")

    monkeypatch.setattr(deps, "check_rate_limit", lambda *_a: _aval((False, 12)))
    with pytest.raises(deps.HTTPException) as exc_info:
        await deps.enforce_rate_limit(ua_req, "scope", 5, 60)
    assert exc_info.value.status_code == 429
    assert exc_info.value.headers == {"Retry-After": "12"}

    # get_current_user valid & invalid
    creds = SimpleNamespace(credentials="tok")
    monkeypatch.setattr(deps, "decode_token", lambda _t: _aval({"sub": "u-123"}))
    payload = await deps.get_current_user(creds)  # type: ignore[arg-type]
    assert payload["sub"] == "u-123"

    async def _bad_tok(_t):
        raise ValueError("expired")

    monkeypatch.setattr(deps, "decode_token", _bad_tok)
    with pytest.raises(deps.HTTPException) as exc_auth:
        await deps.get_current_user(creds)  # type: ignore[arg-type]
    assert exc_auth.value.status_code == 401

    # get_owned_chat found & missing
    cid = uuid.uuid4()
    fake_chat = SimpleNamespace(id=cid)
    monkeypatch.setattr(deps, "get_chat", lambda *_a: _aval(fake_chat))
    assert await deps.get_owned_chat(_FakeAsyncSession(), cid, {"sub": "u-123"}) is fake_chat  # type: ignore[arg-type]

    monkeypatch.setattr(deps, "get_chat", lambda *_a: _aval(None))
    with pytest.raises(deps.HTTPException) as exc_chat:
        await deps.get_owned_chat(_FakeAsyncSession(), cid, {"sub": "u-123"})  # type: ignore[arg-type]
    assert exc_chat.value.status_code == 404


@pytest.mark.asyncio
async def test_main_lifespan_middleware_and_health(monkeypatch):
    import api.main as main_mod

    monkeypatch.setattr(settings, "SECRET_KEY", _TEST_SECRET)
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")

    called: list[str] = []
    monkeypatch.setattr(main_mod, "configure_logging", lambda: called.append("log"))
    monkeypatch.setattr(main_mod, "get_redis", lambda: _aval(None))
    monkeypatch.setattr(main_mod.ollama_client, "aclose", lambda: _aval(None))
    monkeypatch.setattr(main_mod, "close_redis", lambda: _aval(None))
    monkeypatch.setattr(main_mod, "dispose_engine", lambda: _aval(None))
    monkeypatch.setattr(main_mod, "close_qdrant_client", lambda: called.append("qdrant"))
    monkeypatch.setattr(main_mod, "close_neo4j_driver", lambda: called.append("neo4j"))
    monkeypatch.setattr(main_mod, "shutdown_executors", lambda: called.append("executors"))
    monkeypatch.setenv("PAPERLOOM_DISABLE_JOB_RUNNER", "1")

    async def _prewarm_err(**_kw):
        raise RuntimeError("ollama offline")

    monkeypatch.setattr(main_mod.ollama_client, "check_health", _prewarm_err)
    monkeypatch.setenv("PAPERLOOM_API_PREWARM_OLLAMA", "1")
    monkeypatch.setenv("PAPERLOOM_DISABLE_PREWARM", "0")

    app = create_app()
    async with lifespan(app):
        await asyncio.sleep(0)
    assert called == ["log", "qdrant", "neo4j", "executors"]

    # Production mode disables docs and redacts unhandled exception detail
    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    monkeypatch.setattr(settings, "COOKIE_SECURE", True)
    monkeypatch.setattr(settings, "FRONTEND_ORIGIN_URL", "https://app.local")
    prod_app = create_app()
    assert prod_app.docs_url is None and prod_app.openapi_url is None

    @prod_app.get("/api/v1/auth/session/secret-sid/boom")
    async def _boom():
        raise RuntimeError("sensitive internal detail")

    async with AsyncClient(
        transport=ASGITransport(app=prod_app, raise_app_exceptions=False), base_url="http://test"
    ) as client:
        r_err = await client.get("/api/v1/auth/session/secret-sid/boom")
        assert r_err.status_code == 500
        assert r_err.json()["detail"] == "Internal server error."

    # Dev middleware headers + health/live + health
    monkeypatch.setattr(settings, "ENVIRONMENT", "development")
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
                "available_models": ["qwen3.5:4b", "embeddinggemma-2:740m"],
                "missing_models": [],
                "warning": None,
            }
        ),
    )
    monkeypatch.setattr(health_router, "get_gpu_memory_info", lambda: {"cuda_available": False})

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_live = await client.get("/api/v1/health/live")
        assert r_live.status_code == 200
        assert r_live.headers["X-Content-Type-Options"] == "nosniff"
        assert r_live.headers["X-Frame-Options"] == "DENY"
        assert "X-Request-ID" in r_live.headers

        r_health = await client.get("/api/v1/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_ready_ok = await client.get("/api/v1/health/ready")
        assert r_ready_ok.status_code == 200
        assert r_ready_ok.json()["ollama"]["missing_models"] == []

        monkeypatch.setattr(
            health_router.ollama_client,
            "check_models",
            lambda: _aval(
                {
                    "reachable": True,
                    "available_models": ["qwen3.5:4b"],
                    "missing_models": ["embeddinggemma-2:740m"],
                    "warning": "Missing Ollama model(s): embeddinggemma-2:740m. Run: ollama pull embeddinggemma-2:740m",
                }
            ),
        )
        r_ready_miss = await client.get("/api/v1/health/ready")
        assert r_ready_miss.status_code == 503
        assert r_ready_miss.json()["ollama"]["status"] == "missing_models"
        assert r_ready_miss.json()["ollama"]["missing_models"] == ["embeddinggemma-2:740m"]
        assert "ollama pull embeddinggemma-2:740m" in r_ready_miss.json()["ollama"]["warning"]

        monkeypatch.setattr(
            health_router.ollama_client,
            "check_models",
            lambda: _aval(
                {
                    "reachable": False,
                    "available_models": [],
                    "missing_models": ["qwen3.5:4b"],
                    "warning": "Ollama unreachable",
                }
            ),
        )
        r_ready_fail = await client.get("/api/v1/health/ready")
        assert r_ready_fail.status_code == 503
        assert r_ready_fail.json()["status"] == "degraded"
        assert r_ready_fail.json()["ollama"]["status"] == "unreachable"


# ── api/auth_router.py ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_auth_router_all_routes(monkeypatch):
    app = create_app()
    fake_db = _FakeAsyncSession()

    async def _ov_db():
        yield fake_db

    app.dependency_overrides[database.get_db] = _ov_db
    monkeypatch.setattr(auth_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))

    # register 201 & 400
    uid = uuid.uuid4()
    monkeypatch.setattr(
        auth_router,
        "register_user",
        lambda *_a: _aval(SimpleNamespace(id=uid, email="a@example.com", username="alice")),
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_reg = await client.post(
            "/api/v1/auth/register",
            json={"email": "a@example.com", "username": "alice", "password": "StrongPassword123!"},
        )
        assert r_reg.status_code == 201 and r_reg.json()["id"] == str(uid)

        async def _reg_err(*_a):
            raise ValueError("Email already registered.")

        monkeypatch.setattr(auth_router, "register_user", _reg_err)
        r_reg_err = await client.post(
            "/api/v1/auth/register",
            json={"email": "a@example.com", "username": "alice", "password": "StrongPassword123!"},
        )
        assert r_reg_err.status_code == 400

        # login lockout pre-check -> 429
        monkeypatch.setattr(
            auth_router, "get_login_failures", lambda _k: _aval((LOGIN_FAIL_LIMIT, 60))
        )
        r_locked = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "WrongPassword123!"},
        )
        assert r_locked.status_code == 429 and r_locked.headers["Retry-After"] == "60"

        # login fail -> 401 then reaches lockout -> 429
        monkeypatch.setattr(auth_router, "get_login_failures", lambda _k: _aval((0, 0)))

        async def _bad_login(*_a):
            raise ValueError("bad creds")

        monkeypatch.setattr(auth_router, "login_user", _bad_login)
        monkeypatch.setattr(auth_router.asyncio, "sleep", lambda _s: _aval(None))
        monkeypatch.setattr(auth_router, "record_login_failure", lambda *_a: _aval(1))
        r_401 = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "WrongPassword123!"},
        )
        assert r_401.status_code == 401

        monkeypatch.setattr(
            auth_router, "record_login_failure", lambda *_a: _aval(LOGIN_FAIL_LIMIT)
        )
        r_429 = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "WrongPassword123!"},
        )
        assert r_429.status_code == 429

        # login happy path sets refresh cookie and creates session
        monkeypatch.setattr(
            auth_router,
            "login_user",
            lambda *_a: _aval(
                {
                    "access_token": "acc.ok",
                    "refresh_token": "ref.ok",
                    "user": {"id": str(uid), "username": "alice"},
                }
            ),
        )
        monkeypatch.setattr(auth_router, "clear_login_failures", lambda _k: _aval(None))
        monkeypatch.setattr(auth_router, "create_session", lambda *_a, **_kw: _aval("sess-1"))
        r_login_ok = await client.post(
            "/api/v1/auth/login",
            json={"email": "a@example.com", "password": "StrongPassword123!"},
        )
        assert r_login_ok.status_code == 200
        assert r_login_ok.json()["session_id"] == "sess-1"
        assert "paperloom_refresh=ref.ok" in r_login_ok.headers["set-cookie"]

        # refresh missing -> 401, invalid -> 401 + clear cookie, cookie happy -> 200
        client.cookies.clear()
        r_ref_miss = await client.post("/api/v1/auth/refresh", json={})
        assert r_ref_miss.status_code == 401

        async def _ref_bad(*_a):
            raise ValueError("revoked")

        monkeypatch.setattr(auth_router, "rotate_refresh_token", _ref_bad)
        r_ref_bad = await client.post("/api/v1/auth/refresh", json={"refresh_token": "old"})
        assert r_ref_bad.status_code == 401

        monkeypatch.setattr(
            auth_router,
            "rotate_refresh_token",
            lambda *_a: _aval(
                {"access_token": "a2", "refresh_token": "r2", "token_type": "bearer"}
            ),
        )
        client.cookies.set("paperloom_refresh", "cookie-ref", path="/api/v1/auth")
        r_ref_ok = await client.post("/api/v1/auth/refresh")
        assert (
            r_ref_ok.status_code == 200 and "paperloom_refresh=r2" in r_ref_ok.headers["set-cookie"]
        )

        # logout
        called_logout: list[tuple[str, str | None]] = []

        async def _fake_logout(tok: str, refresh_token: str | None = None):
            called_logout.append((tok, refresh_token))

        monkeypatch.setattr(auth_router, "logout_user", _fake_logout)
        client.cookies.clear()
        client.cookies.set("paperloom_refresh", "ref.cookie", path="/api/v1/auth")
        r_logout = await client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": "Bearer acc.tok"},
        )
        assert r_logout.status_code == 200
        assert called_logout == [("acc.tok", "ref.cookie")]

        # session restore (expired + valid) and delete (UUID path param enforced)
        sid = str(uuid.uuid4())
        monkeypatch.setattr(auth_router, "load_session", lambda *_a, **_kw: _aval(None))
        assert (await client.get(f"/api/v1/auth/session/{sid}")).status_code == 401

        monkeypatch.setattr(
            auth_router,
            "load_session",
            lambda *_a, **_kw: _aval({"token": "t1", "user": {"id": "u1"}, "refresh_token": "r1"}),
        )
        r_sess = await client.get(f"/api/v1/auth/session/{sid}")
        assert r_sess.status_code == 200 and r_sess.json()["refresh_token"] == "r1"

        app.dependency_overrides[deps.get_current_user] = lambda: {
            "sub": "u1",
            "username": "alice",
        }
        monkeypatch.setattr(auth_router, "revoke_session", lambda *_a, **_kw: _aval(True))
        r_del = await client.delete(f"/api/v1/auth/session/{sid}")
        assert r_del.status_code == 200
        assert (await client.get("/api/v1/auth/session/not-a-uuid")).status_code == 422
        assert (await client.delete("/api/v1/auth/session/not-a-uuid")).status_code == 422


# ── api/chat_router.py ────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_chat_router_all_routes(monkeypatch):
    app = create_app()
    uid = str(uuid.uuid4())
    cid = uuid.uuid4()
    fake_db = _FakeAsyncSession()

    async def _ov_db():
        yield fake_db

    app.dependency_overrides[database.get_db] = _ov_db
    app.dependency_overrides[deps.get_current_user] = lambda: {"sub": uid, "username": "alice"}

    chat_obj = SimpleNamespace(
        id=cid,
        title="Paper Chat",
        llm_id="qwen3.5:4b",
        created_at="2025-01-01",
        updated_at="2025-01-02",
    )
    monkeypatch.setattr(chat_router, "create_chat", lambda *_a, **_kw: _aval(chat_obj))
    monkeypatch.setattr(chat_router, "get_user_chats", lambda *_a: _aval([chat_obj]))
    monkeypatch.setattr(
        chat_router,
        "get_latest_jobs_for_chats",
        lambda _db, _ids, jtype: _aval(
            {str(cid): SimpleNamespace(status="succeeded")} if jtype == "ingest" else {}
        ),
    )
    monkeypatch.setattr(chat_router, "get_owned_chat", lambda *_a: _aval(chat_obj))
    monkeypatch.setattr(chat_router, "load_chat_history", lambda *_a: _aval([{"role": "user"}]))
    monkeypatch.setattr(chat_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))
    monkeypatch.setattr(
        chat_router, "process_chat", lambda **_kw: _aval({"answer": "ok", "sources": []})
    )
    monkeypatch.setattr(chat_router, "delete_chat_session", lambda _cid: _aval({"failures": []}))
    monkeypatch.setattr(chat_router, "AsyncSessionLocal", lambda: _FakeAsyncSession())

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_create = await client.post("/api/v1/chats", json={"title": "Paper Chat"})
        assert r_create.status_code == 201 and r_create.json()["id"] == str(cid)

        r_list = await client.get("/api/v1/chats")
        assert r_list.status_code == 200
        assert r_list.json()[0]["ingest_status"] == "succeeded"
        assert r_list.json()[0]["analysis_status"] is None

        r_hist = await client.get(f"/api/v1/chats/{cid}/history")
        assert r_hist.status_code == 200 and r_hist.json() == [{"role": "user"}]

        monkeypatch.setattr(chat_router, "update_chat_settings", lambda *_a, **_kw: _aval(None))
        assert (await client.patch(f"/api/v1/chats/{cid}", json={"title": "X"})).status_code == 404

        monkeypatch.setattr(chat_router, "update_chat_settings", lambda *_a, **_kw: _aval(chat_obj))
        r_upd = await client.patch(f"/api/v1/chats/{cid}", json={"title": "Paper Chat"})
        assert r_upd.status_code == 200 and r_upd.json()["title"] == "Paper Chat"

        monkeypatch.setattr(chat_router, "delete_chat", lambda *_a: _aval(False))
        assert (await client.delete(f"/api/v1/chats/{cid}")).status_code == 404

        monkeypatch.setattr(chat_router, "delete_chat", lambda *_a: _aval(True))
        assert (await client.delete(f"/api/v1/chats/{cid}")).status_code == 200

        r_msg = await client.post(f"/api/v1/chats/{cid}/message", json={"message": "What F1?"})
        assert r_msg.status_code == 200 and r_msg.json()["answer"] == "ok"

        async def _stream_ok(**_kw):
            yield "tok1"
            yield ""
            yield {"type": "sources", "sources": [{"page": 1}], "answer": "tok1"}

        monkeypatch.setattr(chat_router, "stream_chat_events", _stream_ok)
        r_stream = await client.post(f"/api/v1/chats/{cid}/stream", json={"message": "Hi"})
        assert r_stream.status_code == 200
        assert 'data: {"delta": "tok1"}' in r_stream.text
        assert "event: sources" in r_stream.text
        assert "data: [DONE]" in r_stream.text

        async def _stream_err(**_kw):
            if False:
                yield ""
            raise RuntimeError("secret-boom")

        monkeypatch.setattr(chat_router, "stream_chat_events", _stream_err)
        monkeypatch.setattr(settings, "ENVIRONMENT", "production")
        r_err_stream = await client.post(f"/api/v1/chats/{cid}/stream", json={"message": "Hi"})
        assert "Stream error." in r_err_stream.text
        assert "secret-boom" not in r_err_stream.text


# ── api/graph_router.py ───────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_graph_router_all_routes(monkeypatch):
    app = create_app()
    uid = str(uuid.uuid4())
    cid = uuid.uuid4()
    pid = uuid.uuid4()
    fake_db = _FakeAsyncSession()

    async def _ov_db():
        yield fake_db

    app.dependency_overrides[database.get_db] = _ov_db
    app.dependency_overrides[deps.get_current_user] = lambda: {"sub": uid, "username": "alice"}
    rl_calls: list[tuple[str, int, int, str | None]] = []

    async def _rec_rl(_req, scope, limit, window_seconds=60, subject=None):
        rl_calls.append((scope, limit, window_seconds, subject))

    monkeypatch.setattr(graph_router, "enforce_rate_limit", _rec_rl)
    monkeypatch.setattr(graph_router, "get_owned_chat", lambda *_a: _aval(SimpleNamespace(id=cid)))

    class _FakeNeo4j:
        def get_chat_graph(self, **_kw):
            return {
                "nodes": [{"id": "n1", "name": "SciBERT", "type": "Model"}],
                "edges": [],
                "total_nodes": 1,
                "total_edges": 0,
                "truncated": False,
                "limit": 100,
            }

    monkeypatch.setattr(graph_router, "Neo4jService", _FakeNeo4j)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        r_ok = await client.get(
            f"/api/v1/chats/{cid}/graph?paper_id={pid}&min_confidence=0.5&limit=100&include_citations=false"
        )
        assert r_ok.status_code == 200 and r_ok.json()["total_nodes"] == 1

        class _UnavailNeo4j:
            def get_chat_graph(self, **_kw):
                raise ServiceUnavailable("neo4j down")

        monkeypatch.setattr(graph_router, "Neo4jService", _UnavailNeo4j)
        assert (await client.get(f"/api/v1/chats/{cid}/graph")).status_code == 503

        class _ErrNeo4j:
            def get_chat_graph(self, **_kw):
                raise RuntimeError("boom")

        monkeypatch.setattr(graph_router, "Neo4jService", _ErrNeo4j)
        assert (await client.get(f"/api/v1/chats/{cid}/graph")).status_code == 500

        monkeypatch.setattr(graph_router, "get_chat_snapshots", lambda *_a: _aval([]))
        monkeypatch.setattr(
            graph_router,
            "get_chat_paper_filenames",
            lambda *_a: _aval({str(pid): "uuid_My_Paper.pdf"}),
        )
        monkeypatch.setattr(
            graph_router.GraphEvolutionTracker,
            "get_evolution_curve",
            lambda *_a, **_kw: [{"order": 1, "year": 2024, "nodes": 2, "edges": 1, "gaps": 1}],
        )
        monkeypatch.setattr(
            graph_router.GraphEvolutionTracker,
            "get_velocity_stats",
            lambda *_a: {"avg_velocity": 1.0, "peak_velocity": 1.0, "peak_at_order": 1},
        )
        r_evo = await client.get(f"/api/v1/chats/{cid}/graph/evolution")
        assert r_evo.status_code == 200 and r_evo.json()["curve"][0]["order"] == 1

        monkeypatch.setattr(
            graph_router.GraphEvolutionTracker,
            "get_persistent_gaps",
            lambda *_a, **_kw: [{"gap": "g1", "appearances": 2, "persistence": "high"}],
        )
        r_gaps = await client.get(f"/api/v1/chats/{cid}/graph/persistent-gaps?min_appearances=2")
        assert r_gaps.status_code == 200 and r_gaps.json()["gaps"][0]["gap"] == "g1"
        assert rl_calls == [("graph_read", 60, 60, uid)] * 5


# ── api/paper_router.py ───────────────────────────────────────────────────────


def test_paper_router_fs_helpers(monkeypatch, tmp_path):
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))

    # _sanitize_filename
    assert paper_service._sanitize_filename("..\\..\\bad name!.pdf") == "bad_name_.pdf"
    assert paper_service._sanitize_filename("...") == "document.pdf"
    assert len(paper_service._sanitize_filename("a" * 250 + ".pdf")) == 180

    cdir = tmp_path / "c1"
    cdir.mkdir()
    f1 = cdir / "a.bin"
    f1.write_bytes(b"12345")

    # _resolve_paper_pdf_path (empty, missing dir, exact match only, no suffix fallback, traversal miss)
    assert paper_service._resolve_paper_pdf_path("c1", "") is None
    assert paper_service._resolve_paper_pdf_path("missing", "a.pdf") is None
    pdf_prefixed = cdir / "deadbeef_paper.pdf"
    pdf_prefixed.write_bytes(b"%PDF-1.4")
    assert paper_service._resolve_paper_pdf_path("c1", "deadbeef_paper.pdf") == str(
        pdf_prefixed.resolve()
    )
    assert paper_service._resolve_paper_pdf_path("c1", "paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("c1", "../deadbeef_paper.pdf") is None
    assert paper_service._resolve_paper_pdf_path("c1", "nonexistent.pdf") is None

    # _remove_file_sync & _remove_dir_sync error paths
    monkeypatch.setattr(
        paper_service.os, "remove", lambda _p: (_ for _ in ()).throw(OSError("busy"))
    )
    paper_service._remove_file_sync(str(f1))
    monkeypatch.setattr(
        paper_service.shutil, "rmtree", lambda _p: (_ for _ in ()).throw(OSError("busy"))
    )
    paper_service._remove_dir_sync(str(cdir))


@pytest.mark.asyncio
async def test_paper_router_upload_and_storage_branches(monkeypatch, tmp_path):
    app = create_app()
    uid = str(uuid.uuid4())
    cid = uuid.uuid4()
    fake_db = _FakeAsyncSession()

    async def _ov_db():
        yield fake_db

    app.dependency_overrides[database.get_db] = _ov_db
    app.dependency_overrides[deps.get_current_user] = lambda: {"sub": uid, "username": "alice"}
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(paper_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))
    monkeypatch.setattr(
        paper_router,
        "get_owned_chat",
        lambda *_a: _aval(SimpleNamespace(id=cid, title="New Chat", llm_id="qwen3.5:4b")),
    )

    # _user_storage_bytes queries SQL SUM(file_size_bytes) scoped to user_id
    storage_db = _FakeAsyncSession(results=[_FakeResult(scalar=0), _FakeResult(scalar=4096)])
    assert await paper_service._user_storage_bytes(storage_db, uid) == 0  # type: ignore[arg-type]
    assert await paper_service._user_storage_bytes(storage_db, uid) == 4096  # type: ignore[arg-type]
    assert len(storage_db.executed) == 2

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # wrong extension -> 400
        r_ext = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("notes.txt", b"hello", "text/plain")},
        )
        assert r_ext.status_code == 400

        # MAX_FILES_PER_CHAT -> 400 (cleans up streamed temp file)
        monkeypatch.setattr(
            paper_service, "count_chat_papers", lambda *_a: _aval(MAX_FILES_PER_CHAT)
        )
        r_max = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r_max.status_code == 400
        assert list((tmp_path / str(cid)).glob("*.pdf")) == []

        # Quota already exceeded -> 413
        monkeypatch.setattr(paper_service, "count_chat_papers", lambda *_a: _aval(0))
        monkeypatch.setattr(
            paper_service,
            "_user_storage_bytes",
            lambda *_a: _aval(MAX_USER_STORAGE_MB * 1024 * 1024),
        )
        r_quota = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r_quota.status_code == 413

        # Missing %PDF- magic bytes -> 400
        monkeypatch.setattr(paper_service, "_user_storage_bytes", lambda *_a: _aval(0))
        r_magic = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"NOT_A_PDF", "application/pdf")},
        )
        assert r_magic.status_code == 400

        # Empty upload -> 400
        r_empty = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"", "application/pdf")},
        )
        assert r_empty.status_code == 400

        # File exceeds MAX_MB -> 413 (patch MAX_MB down to 0 so tiny PDF trips check)
        monkeypatch.setattr(paper_service, "MAX_MB", 0)
        r_big = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r_big.status_code == 413
        monkeypatch.setattr(paper_service, "MAX_MB", MAX_MB)

        # File exceeds remaining user quota -> 413
        monkeypatch.setattr(
            paper_service,
            "_user_storage_bytes",
            lambda *_a: _aval(MAX_USER_STORAGE_MB * 1024 * 1024 - 2),
        )
        r_rem = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("a.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_rem.status_code == 413

        # Happy path updates title from "New Chat"
        monkeypatch.setattr(paper_service, "_user_storage_bytes", lambda *_a: _aval(0))
        title_updates: list[str] = []

        async def _upd_title(_db, _cid, title):
            title_updates.append(title)

        monkeypatch.setattr(
            paper_service, "get_chat", lambda *_a: _aval(SimpleNamespace(id=cid, title="New Chat"))
        )
        monkeypatch.setattr(paper_service, "update_chat_title", _upd_title)
        jid = uuid.uuid4()
        monkeypatch.setattr(
            paper_service, "create_job", lambda *_a, **_kw: _aval(SimpleNamespace(id=jid))
        )

        r_ok = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("My_Paper.pdf", b"%PDF-1.4 content", "application/pdf")},
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["status"] == "processing"
        assert r_ok.json()["job_id"] == str(jid)
        assert len(title_updates) == 1

        # Duplicate IntegrityError -> 409
        fake_db.commit_error = IntegrityError("dup", {}, Exception("unique"))
        r_dup = await client.post(
            f"/api/v1/chats/{cid}/upload",
            files={"file": ("Dup.pdf", b"%PDF-1.4 dup", "application/pdf")},
        )
        assert r_dup.status_code == 409 and r_dup.json()["duplicate"] is True
        fake_db.commit_error = None


@pytest.mark.asyncio
async def test_paper_router_jobs_analysis_refs_delete_and_images(monkeypatch, tmp_path):
    app = create_app()
    uid = str(uuid.uuid4())
    cid = uuid.uuid4()
    pid = uuid.uuid4()
    fid = uuid.uuid4()
    fake_db = _FakeAsyncSession()

    async def _ov_db():
        yield fake_db

    app.dependency_overrides[database.get_db] = _ov_db
    app.dependency_overrides[deps.get_current_user] = lambda: {"sub": uid, "username": "alice"}
    monkeypatch.setattr(paper_service, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(paper_router, "enforce_rate_limit", lambda *_a, **_kw: _aval(None))
    monkeypatch.setattr(
        paper_router,
        "get_owned_chat",
        lambda *_a: _aval(SimpleNamespace(id=cid, title="Chat", llm_id="qwen3.5:4b")),
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        # ingest_status: processing, failed, ready, unknown
        monkeypatch.setattr(paper_router, "get_chat_paper_ids", lambda *_a: _aval([]))
        monkeypatch.setattr(
            paper_router,
            "list_chat_jobs",
            lambda *_a, **_kw: _aval(
                [SimpleNamespace(id=uuid.uuid4(), status="queued", error=None)]
            ),
        )
        assert (await client.get(f"/api/v1/chats/{cid}/status")).json()["status"] == "processing"

        monkeypatch.setattr(
            paper_router,
            "list_chat_jobs",
            lambda *_a, **_kw: _aval(
                [SimpleNamespace(id=uuid.uuid4(), status="failed", error="bad pdf")]
            ),
        )
        r_fail = await client.get(f"/api/v1/chats/{cid}/status")
        assert r_fail.json()["status"] == "failed" and r_fail.json()["error"] == "bad pdf"

        monkeypatch.setattr(
            paper_router,
            "list_chat_jobs",
            lambda *_a, **_kw: _aval(
                [SimpleNamespace(id=uuid.uuid4(), status="succeeded", error=None)]
            ),
        )
        assert (await client.get(f"/api/v1/chats/{cid}/status")).json()["status"] == "ready"

        monkeypatch.setattr(paper_router, "list_chat_jobs", lambda *_a, **_kw: _aval([]))
        assert (await client.get(f"/api/v1/chats/{cid}/status")).json()["status"] == "unknown"

        # trigger_analysis branches
        monkeypatch.setattr(
            paper_router,
            "get_active_job",
            lambda _db, _cid, jtype: _aval(
                SimpleNamespace(id=uuid.uuid4()) if jtype == "ingest" else None
            ),
        )
        assert (await client.post(f"/api/v1/chats/{cid}/analyze")).status_code == 400

        monkeypatch.setattr(paper_router, "get_active_job", lambda *_a: _aval(None))
        monkeypatch.setattr(paper_router, "get_chat_paper_ids", lambda *_a: _aval([]))
        assert (await client.post(f"/api/v1/chats/{cid}/analyze")).status_code == 400

        monkeypatch.setattr(paper_router, "get_chat_paper_ids", lambda *_a: _aval([str(pid)]))
        monkeypatch.setattr(
            paper_router,
            "get_active_job",
            lambda _db, _cid, jtype: _aval(
                SimpleNamespace(id=uuid.uuid4()) if jtype == "analyze" else None
            ),
        )
        assert (await client.post(f"/api/v1/chats/{cid}/analyze")).status_code == 409

        monkeypatch.setattr(paper_router, "get_active_job", lambda *_a: _aval(None))

        async def _dup_job(*_a, **_kw):
            raise IntegrityError("dup", {}, Exception("active"))

        monkeypatch.setattr(paper_router, "create_job", _dup_job)
        assert (await client.post(f"/api/v1/chats/{cid}/analyze")).status_code == 409

        jid = uuid.uuid4()
        monkeypatch.setattr(
            paper_router, "create_job", lambda *_a, **_kw: _aval(SimpleNamespace(id=jid))
        )
        r_an = await client.post(f"/api/v1/chats/{cid}/analyze?resume=true&force=true")
        assert r_an.status_code == 200 and r_an.json()["resume"] is False

        # cancel_analysis: 404, running + signal failure still 200
        monkeypatch.setattr(paper_router, "get_active_job", lambda *_a: _aval(None))
        assert (await client.post(f"/api/v1/chats/{cid}/analysis/cancel")).status_code == 404

        monkeypatch.setattr(
            paper_router,
            "get_active_job",
            lambda *_a: _aval(SimpleNamespace(id=jid, status="running")),
        )
        monkeypatch.setattr(paper_router, "request_job_cancel", lambda *_a: _aval(True))

        async def _sig_ok(_jid):
            return None

        monkeypatch.setattr(paper_router, "signal_job_cancel", _sig_ok)
        r_can = await client.post(f"/api/v1/chats/{cid}/analysis/cancel")
        assert r_can.status_code == 200 and r_can.json()["status"] == "cancelling"

        # analysis_status not_started & completed
        monkeypatch.setattr(paper_router, "get_latest_job", lambda *_a: _aval(None))
        assert (await client.get(f"/api/v1/chats/{cid}/analysis-status")).json()[
            "status"
        ] == "not_started"

        monkeypatch.setattr(
            paper_router,
            "get_latest_job",
            lambda *_a: _aval(
                SimpleNamespace(id=jid, status="succeeded", duration_ms=55, error=None)
            ),
        )
        monkeypatch.setattr(
            paper_router,
            "get_job_stages",
            lambda *_a: _aval([{"stage": "summarization", "status": "succeeded"}]),
        )
        r_as_ok = await client.get(f"/api/v1/chats/{cid}/analysis-status")
        assert r_as_ok.status_code == 200 and r_as_ok.json()["status"] == "complete"

        # get_analysis 404 + full payload
        from src.paperloom.services import analysis_payload

        monkeypatch.setattr(analysis_payload, "get_chat_analyses", lambda *_a: _aval([]))
        assert (await client.get(f"/api/v1/chats/{cid}/analysis")).status_code == 404

        analysis_row = SimpleNamespace(
            id=pid,
            filename="abc_My_Paper.pdf",
            file_size_bytes=123,
            parser_used="pymupdf",
            paper_year=2024,
            analysis_status="complete",
            failed_stages=[],
            error_message=None,
            entities={"models": ["SciBERT"]},
            summaries={"abstract": "s"},
            refined_summary="ref",
            quality_score=8.5,
            critic_validated=True,
            missing_entities=[],
            research_gaps=["g1"],
            future_directions=["f1"],
            novelty_score=7.0,
            hallucination_score=0.1,
            faithfulness_score=0.9,
            hallucinated_sentences=[],
            summary_sentence_support=[],
        )
        snap = SimpleNamespace(
            snapshot_order=1,
            paper_id=pid,
            paper_label="P1",
            paper_year=2024,
            node_count=5,
            edge_count=4,
            gap_count=1,
            node_delta=5,
            edge_delta=4,
            gaps_closed=0,
            gaps_opened=1,
            closure_rate=0.0,
            velocity=1.0,
        )
        monkeypatch.setattr(
            analysis_payload, "get_chat_analyses", lambda *_a: _aval([analysis_row])
        )
        monkeypatch.setattr(
            analysis_payload,
            "get_comparison",
            lambda *_a: _aval(
                SimpleNamespace(
                    comparison_table={}, ranking=["P1"], evolution_trends="up", positioning="top"
                )
            ),
        )
        monkeypatch.setattr(
            analysis_payload,
            "get_literature_review",
            lambda *_a: _aval(
                SimpleNamespace(
                    themes=["T1"],
                    review_text="rev",
                    research_gaps_summary="gaps",
                    future_directions="fd",
                    overall_quality=8.0,
                    bibliography=[],
                    cross_paper_gaps=[],
                    field_insight="fi",
                    cross_paper_novelty=7.0,
                )
            ),
        )
        monkeypatch.setattr(analysis_payload, "get_chat_tables_grouped", lambda *_a: _aval({}))
        monkeypatch.setattr(analysis_payload, "get_chat_figures_grouped", lambda *_a: _aval({}))
        monkeypatch.setattr(
            analysis_payload,
            "get_chat_references_grouped",
            lambda *_a: _aval(
                {str(pid): [{"linked_paper_id": str(pid)}, {"linked_paper_id": None}]}
            ),
        )
        monkeypatch.setattr(
            analysis_payload, "get_chat_triples_grouped", lambda *_a, **_kw: _aval({})
        )
        monkeypatch.setattr(analysis_payload, "get_chat_snapshots", lambda *_a: _aval([snap]))
        r_full = await client.get(f"/api/v1/chats/{cid}/analysis")
        assert r_full.status_code == 200
        assert r_full.json()["total_papers"] == 1
        assert r_full.json()["papers"][0]["reference_stats"] == {"total": 2, "linked": 1}
        assert r_full.json()["evolution"]["curve"][0]["nodes"] == 5

        r_slim = await client.get(
            f"/api/v1/chats/{cid}/analysis?include_details=false&limit=1&offset=0"
        )
        assert r_slim.status_code == 200
        p0 = r_slim.json()["papers"][0]
        assert r_slim.json()["total_papers"] == 1 and r_slim.json()["limit"] == 1
        for omitted in ("tables", "figures", "references", "triples"):
            assert omitted not in p0

        # get_paper_refs 404 + happy + paginated tables/figures routes
        monkeypatch.setattr(paper_router, "paper_exists", lambda *_a, **_kw: _aval(False))
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/references")).status_code == 404
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/tables")).status_code == 404
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures")).status_code == 404

        monkeypatch.setattr(paper_router, "paper_exists", lambda *_a, **_kw: _aval(True))
        monkeypatch.setattr(
            paper_router,
            "get_paper_references",
            lambda *_a, **_kw: _aval([{"linked_paper_id": str(pid)}]),
        )
        r_refs = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/references?limit=10&offset=0")
        assert r_refs.status_code == 200 and r_refs.json()["linked"] == 1
        monkeypatch.setattr(
            paper_router,
            "get_paper_tables",
            lambda *_a, **_kw: _aval(
                [{"id": "t1", "page": 1, "caption": "T", "rows": [], "markdown": ""}]
            ),
        )
        r_tbls = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/tables?limit=5&offset=0")
        assert r_tbls.status_code == 200 and r_tbls.json()["tables"][0]["id"] == "t1"
        monkeypatch.setattr(
            paper_router,
            "get_paper_figures",
            lambda *_a, **_kw: _aval(
                [
                    {
                        "id": str(fid),
                        "page": 2,
                        "caption": "Fig 1",
                        "width": 100,
                        "height": 80,
                        "ocr_text": "diagram",
                        "has_image": True,
                    }
                ]
            ),
        )
        r_figs = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures?limit=5&offset=0")
        assert r_figs.status_code == 200
        fig_item = r_figs.json()["figures"][0]
        assert fig_item["has_image"] is True and "image_path" not in fig_item

        # remove_paper: 409 active job, 404 missing, 404 delete false, happy with Qdrant/Neo4j errs
        monkeypatch.setattr(
            paper_service, "get_active_job", lambda *_a: _aval(SimpleNamespace(id=jid))
        )
        assert (await client.delete(f"/api/v1/chats/{cid}/papers/{pid}")).status_code == 409

        monkeypatch.setattr(paper_service, "get_active_job", lambda *_a: _aval(None))
        monkeypatch.setattr(paper_service, "get_paper_filename", lambda *_a, **_kw: _aval(None))
        assert (await client.delete(f"/api/v1/chats/{cid}/papers/{pid}")).status_code == 404

        monkeypatch.setattr(
            paper_service, "get_paper_filename", lambda *_a, **_kw: _aval("abc_My_Paper.pdf")
        )
        monkeypatch.setattr(paper_service, "delete_paper_analysis", lambda *_a: _aval(False))
        assert (await client.delete(f"/api/v1/chats/{cid}/papers/{pid}")).status_code == 404

        chat_dir = tmp_path / str(cid)
        chat_dir.mkdir(exist_ok=True)
        pdf_path = chat_dir / "abc_My_Paper.pdf"
        pdf_path.write_bytes(_make_pdf_bytes())
        fig_dir = chat_dir / "figures" / str(pid)
        fig_dir.mkdir(parents=True)
        fig_file = fig_dir / "fig1.png"
        fig_file.write_bytes(b"\x89PNG\r\n\x1a\nfake")

        # page image endpoint: <1 -> 400, missing paper -> 404, missing pdf -> 404, oob -> 404, ok
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/0.png")).status_code == 400
        monkeypatch.setattr(paper_router, "get_paper_filename", lambda *_a, **_kw: _aval(None))
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/1.png")).status_code == 404
        monkeypatch.setattr(
            paper_router, "get_paper_filename", lambda *_a, **_kw: _aval("abc_My_Paper.pdf")
        )
        monkeypatch.setattr(paper_router, "_resolve_paper_pdf_path", lambda *_a: None)
        assert (await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/1.png")).status_code == 404
        monkeypatch.setattr(paper_router, "_resolve_paper_pdf_path", lambda *_a: str(pdf_path))
        assert (
            await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/99.png")
        ).status_code == 404
        r_png = await client.get(
            f"/api/v1/chats/{cid}/papers/{pid}/page/1.png?highlight=SparseSciBERT+achieves+74.2+F1"
        )
        assert r_png.status_code == 200 and r_png.headers["content-type"] == "image/png"
        assert r_png.content.startswith(b"\x89PNG")
        r_png_short = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/page/1.png?highlight=xy")
        assert r_png_short.status_code == 200
        r_png_miss = await client.get(
            f"/api/v1/chats/{cid}/papers/{pid}/page/1.png?highlight=alpha+beta+gamma+delta+epsilon+zeta"
        )
        assert r_png_miss.status_code == 200

        # figure image endpoint: missing row -> 404, traversal -> 404, happy -> 200
        monkeypatch.setattr(paper_service, "get_paper_figure_image_path", lambda *_a: _aval(None))
        assert (
            await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures/{fid}.png")
        ).status_code == 404

        outside = tmp_path / "outside.png"
        outside.write_bytes(b"secret")
        monkeypatch.setattr(
            paper_service,
            "get_paper_figure_image_path",
            lambda *_a: _aval(str(outside)),
        )
        assert (
            await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures/{fid}.png")
        ).status_code == 404

        monkeypatch.setattr(
            paper_service,
            "get_paper_figure_image_path",
            lambda *_a: _aval(str(fig_file)),
        )
        r_fig = await client.get(f"/api/v1/chats/{cid}/papers/{pid}/figures/{fid}.png")
        assert r_fig.status_code == 200 and r_fig.content.startswith(b"\x89PNG")

        # Finally delete paper cleanly (with Qdrant & Neo4j failing safely)
        async def _qdrant_fail(*_a, **_kw):
            raise RuntimeError("qdrant down")

        import src.paperloom.knowledge_graph.store as neo_mod

        class _NeoFail:
            def delete_paper_graph(self, *_a, **_kw):
                raise RuntimeError("neo4j down")

        monkeypatch.setattr(paper_service, "delete_paper_analysis", lambda *_a: _aval(True))
        monkeypatch.setattr(paper_service, "async_delete_by_paper", _qdrant_fail)
        monkeypatch.setattr(paper_service, "async_delete_communities", _qdrant_fail)
        monkeypatch.setattr(neo_mod, "Neo4jService", _NeoFail)
        monkeypatch.setattr(paper_service, "invalidate_retriever_cache", lambda _c: None)
        monkeypatch.setattr(paper_service, "invalidate_search_cache", lambda _c: None)
        monkeypatch.setattr(paper_service, "bump_chat_version", lambda _c: _aval(1))

        r_del_paper = await client.delete(f"/api/v1/chats/{cid}/papers/{pid}")
        assert r_del_paper.status_code == 200 and r_del_paper.json()["deleted"] is True
        assert not pdf_path.exists()
        assert not fig_dir.exists()
