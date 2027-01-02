"""Comprehensive offline unit tests for pipeline, worker, knowledge graph, and infra modules."""

from __future__ import annotations

import asyncio
import json
import math
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from neo4j.exceptions import ServiceUnavailable
from sqlalchemy.exc import IntegrityError

from src.paperloom.config.settings import settings
from src.paperloom.domain.schemas import (
    ComparisonOutput,
    CrossPaperGapLLMItem,
    CrossPaperGapLLMOutput,
    CrossPaperGapOutput,
    ExtractedEntities,
    GapInterpretationLLMOutput,
    GapInterpretationOutput,
    KnowledgeTriple,
    LiteratureReviewOutput,
    ResearchGapLLMItem,
    ThemesOutput,
    TripleListOutput,
)
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra import gpu_utils as gpu_utils_mod
from src.paperloom.infra import ollama_client as ollama_mod
from src.paperloom.infra.ollama_client import (
    ChatMessage,
    OllamaClient,
    _decode_first_json,
    _figure_priority,
    _is_high_value_figure,
)
from src.paperloom.infra.resources import (
    Priority,
    PriorityGPUSemaphore,
    ResourceCoordinator,
    _is_cuda_oom,
    clear_cuda_cache,
    cuda_available,
    get_gpu_memory_info,
    resolve_device,
    restore_order,
    run_with_oom_retry,
    sort_by_length_batches,
)
from src.paperloom.knowledge_graph import (
    graph_evolution_tracker as evo_mod,
)
from src.paperloom.knowledge_graph import store as neo_mod
from src.paperloom.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
    _count_graph_sync,
    _gap_key,
)
from src.paperloom.knowledge_graph.store import (
    Neo4jService,
    check_neo4j_health,
    close_neo4j_driver,
    sanitize_cypher_relation,
    validate_node_label,
)
from src.paperloom.pipeline import analysis_runner, ingest, paper_analysis, stage_helpers, stages
from src.paperloom.pipeline import job_runner as worker
from src.paperloom.pipeline.stages import common as stages_common
from src.paperloom.pipeline.stages import critic as stages_critic
from src.paperloom.utils.custom_exception import CustomException
from tests.fakes import FakeRedis

# ---------------------------------------------------------------------------
# Shared lightweight test doubles
# ---------------------------------------------------------------------------


class _FakeAsyncSession:
    def __init__(self, *, commit_exc: Exception | None = None, exec_rows: list[Any] | None = None):
        self.added: list[Any] = []
        self.commit_exc = commit_exc
        self.commits = 0
        self.rollbacks = 0
        self.refreshed: list[Any] = []
        self.executed: list[Any] = []
        self.exec_rows = exec_rows or []

    async def __aenter__(self) -> _FakeAsyncSession:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    def add(self, obj: Any) -> None:
        self.added.append(obj)

    async def commit(self) -> None:
        if self.commit_exc is not None:
            raise self.commit_exc
        self.commits += 1

    async def rollback(self) -> None:
        self.rollbacks += 1

    async def refresh(self, obj: Any) -> None:
        self.refreshed.append(obj)

    async def execute(self, stmt: Any) -> Any:
        self.executed.append(stmt)
        rows = self.exec_rows

        class _Result:
            def scalars(self) -> _Result:
                return self

            def all(self) -> list[Any]:
                return rows

        return _Result()


class _FakeNeo4jResult:
    def __init__(self, rows: list[dict[str, Any]] | None = None) -> None:
        self._rows = list(rows or [])

    def __iter__(self):
        return iter(self._rows)

    def single(self) -> dict[str, Any] | None:
        return self._rows[0] if self._rows else None


class _FakeNeo4jTx:
    def __init__(
        self,
        log: list[tuple[str, dict[str, Any]]],
        handler: Any = None,
    ) -> None:
        self.log = log
        self.handler = handler
        self.committed = False

    def __enter__(self) -> _FakeNeo4jTx:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def run(self, query: str, **params: Any) -> _FakeNeo4jResult:
        self.log.append((query, params))
        if self.handler is not None:
            res = self.handler(query, params)
            if isinstance(res, Exception):
                raise res
            return _FakeNeo4jResult(res)
        return _FakeNeo4jResult([{"cnt": 1}])

    def commit(self) -> None:
        self.committed = True


class _FakeNeo4jSession:
    def __init__(
        self,
        log: list[tuple[str, dict[str, Any]]],
        rows: list[dict[str, Any]] | None = None,
        handler: Any = None,
    ) -> None:
        self.log = log
        self.rows = rows
        self.handler = handler

    def __enter__(self) -> _FakeNeo4jSession:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None

    def begin_transaction(self) -> _FakeNeo4jTx:
        return _FakeNeo4jTx(self.log, handler=self.handler)

    def run(self, query: str, **params: Any) -> _FakeNeo4jResult:
        self.log.append((query, params))
        if self.handler is not None:
            res = self.handler(query, params)
            if isinstance(res, Exception):
                raise res
            return _FakeNeo4jResult(res)
        return _FakeNeo4jResult(self.rows)


class _FakeNeo4jDriver:
    def __init__(
        self,
        rows: list[dict[str, Any]] | None = None,
        handler: Any = None,
    ) -> None:
        self.log: list[tuple[str, dict[str, Any]]] = []
        self.rows = rows
        self.handler = handler
        self.closed = False
        self.verified = False

    def session(self) -> _FakeNeo4jSession:
        return _FakeNeo4jSession(self.log, rows=self.rows, handler=self.handler)

    def verify_connectivity(self) -> None:
        self.verified = True

    def close(self) -> None:
        self.closed = True


async def _ret(value: Any) -> Any:
    return value


def _make_torch_stub(
    *,
    available: bool = True,
    mem_info: tuple[int, int] | Exception = (2 * 1024**3, 4 * 1024**3),
    empty_cache_exc: Exception | None = None,
) -> SimpleNamespace:
    class _FakeOOM(RuntimeError):
        pass

    def _mem_get_info() -> tuple[int, int]:
        if isinstance(mem_info, Exception):
            raise mem_info
        return mem_info

    def _empty_cache() -> None:
        if empty_cache_exc is not None:
            raise empty_cache_exc

    cuda = SimpleNamespace(
        OutOfMemoryError=_FakeOOM,
        is_available=lambda: available,
        mem_get_info=_mem_get_info,
        get_device_name=lambda _idx: "Fake RTX 3050",
        memory_allocated=lambda: 512 * 1024**2,
        max_memory_allocated=lambda: 1024 * 1024**2,
        empty_cache=_empty_cache,
    )
    return SimpleNamespace(cuda=cuda)


# ---------------------------------------------------------------------------
# pipeline/ingest.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_create_pending_paper_sets_title_on_first_only_and_handles_duplicate(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = tmp_path / "sparse_scibert_paper.pdf"
    pdf.write_bytes(b"%PDF-1.4 content")
    chat_id = str(uuid.uuid4())
    titles: list[tuple[str, str]] = []

    async def _count_one(_db: Any, _cid: str) -> int:
        return 1

    async def _get_chat_new(_db: Any, _cid: str) -> Any:
        return SimpleNamespace(title="New Chat")

    async def _update_title(_db: Any, cid: str, title: str) -> None:
        titles.append((cid, title))

    monkeypatch.setattr(ingest, "count_chat_papers", _count_one)
    monkeypatch.setattr(ingest, "get_chat", _get_chat_new)
    monkeypatch.setattr(ingest, "update_chat_title", _update_title)

    db = _FakeAsyncSession()
    pid = await ingest._create_pending_paper(db, chat_id, str(pdf))
    assert uuid.UUID(pid)
    assert db.commits == 1
    assert len(db.refreshed) == 1
    assert len(titles) == 1 and titles[0][0] == chat_id

    # Second paper must NOT overwrite chat title
    async def _count_two(_db: Any, _cid: str) -> int:
        return 2

    monkeypatch.setattr(ingest, "count_chat_papers", _count_two)
    await ingest._create_pending_paper(db, chat_id, str(pdf), file_hash="a" * 64)
    assert len(titles) == 1

    # Duplicate IntegrityError rolls back and raises CustomException
    dup_db = _FakeAsyncSession(commit_exc=IntegrityError("dup", {}, Exception("unique")))
    with pytest.raises(CustomException, match="Duplicate PDF"):
        await ingest._create_pending_paper(dup_db, chat_id, str(pdf))
    assert dup_db.rollbacks == 1


@pytest.mark.asyncio
async def test_cleanup_failed_paper_tolerates_errors_and_removes_files(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = tmp_path / "failed.pdf"
    pdf.write_bytes(b"%PDF")
    fig_dir = tmp_path / "figs"
    fig_dir.mkdir()
    (fig_dir / "fig0.png").write_bytes(b"PNG")
    paper_id = str(uuid.uuid4())
    deleted_vectors: list[tuple[str, str | None]] = []

    async def _del_vec(pid: str, chat_id: str | None = None) -> None:
        deleted_vectors.append((pid, chat_id))

    monkeypatch.setattr(ingest, "async_delete_by_paper", _del_vec)
    db = _FakeAsyncSession()
    await ingest._cleanup_failed_paper(db, "c1", paper_id, str(pdf), str(fig_dir))
    assert deleted_vectors == [(paper_id, "c1")]
    assert not pdf.exists()
    assert not fig_dir.exists()
    assert db.rollbacks == 1 and db.commits == 1

    # Tolerate rollback, vector delete, DB delete, and OSError failures
    class _BrokenDB(_FakeAsyncSession):
        def __init__(self) -> None:
            super().__init__()
            self.fail_rollback = True

        async def rollback(self) -> None:
            self.rollbacks += 1
            if self.fail_rollback:
                self.fail_rollback = False
                raise RuntimeError("rollback boom")

        async def execute(self, _stmt: Any) -> Any:
            raise RuntimeError("db delete boom")

    async def _del_vec_boom(_pid: str, chat_id: str | None = None) -> None:
        raise RuntimeError("qdrant boom")

    pdf2 = tmp_path / "locked.pdf"
    pdf2.write_bytes(b"%PDF")
    orig_remove = ingest.os.remove

    def _remove_boom(path: str) -> None:
        if path == str(pdf2):
            raise OSError("locked")
        orig_remove(path)

    monkeypatch.setattr(ingest, "async_delete_by_paper", _del_vec_boom)
    monkeypatch.setattr(ingest.os, "remove", _remove_boom)
    broken = _BrokenDB()
    await ingest._cleanup_failed_paper(broken, "c1", paper_id, str(pdf2), "")
    assert broken.rollbacks == 2
    assert pdf2.exists()


@pytest.mark.asyncio
async def test_ingest_pdf_happy_path_batches_vlm_tables_refs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(ingest, "BASE_DIR", str(tmp_path / "store"))
    chat_id = str(uuid.uuid4())
    pid = str(uuid.uuid4())

    fig0 = SimpleNamespace(page=1, ocr_text="", image_bytes=b"img0", caption="Architecture")
    fig1 = SimpleNamespace(page=2, ocr_text="", image_bytes=b"img1", caption="Chart")
    chunks = [
        Document(page_content="Figure 1", metadata={"type": "figure", "figure_index": 0}),
        Document(page_content="Already has desc", metadata={"type": "figure", "figure_index": 1}),
        Document(page_content="OOB fig", metadata={"type": "figure", "figure_index": 99}),
    ] + [Document(page_content=f"Text chunk {i}", metadata={"type": "text"}) for i in range(32)]
    parsed_doc = SimpleNamespace(
        figures=[fig0, fig1],
        tables=[{"markdown": "| a | b |"}],
        references_raw="[1] Vaswani et al. Attention Is All You Need. 2017.",
        parser_name="pymupdf",
    )

    events: list[tuple[str, Any]] = []

    async def _fake_parse(*_args: Any, **_kw: Any) -> tuple[list[Document], Any]:
        return chunks, parsed_doc

    async def _fake_vlm(figs: list[Any]) -> int:
        figs[0].ocr_text = "Encoder-decoder diagram."
        figs[1].ocr_text = "Already has desc"
        events.append(("vlm", len(figs)))
        return 2

    async def _fake_save_refs(_db: Any, paper_id: str, _cid: str, refs: list[Any]) -> None:
        events.append(("refs", len(refs)))

    async def _fake_save_tables(_db: Any, _pid: str, _cid: str, tbls: list[Any]) -> None:
        events.append(("tables", len(tbls)))

    async def _fake_save_figs(_db: Any, _pid: str, _cid: str, figs: list[Any]) -> None:
        events.append(("figs", len(figs)))

    async def _fake_add_docs(batch: list[Document], _cid: str, paper_id: str | None = None) -> None:
        events.append(("embed", len(batch), paper_id))

    async def _fake_bump(cid: str) -> None:
        events.append(("bump", cid))

    monkeypatch.setattr(ingest, "parse_pdf_document", _fake_parse)
    monkeypatch.setattr(ingest.ollama_client, "describe_figures_sequential", _fake_vlm)
    monkeypatch.setattr(ingest, "parse_references_raw", lambda _raw: [{"title": "Attention"}])
    monkeypatch.setattr(ingest, "save_paper_references", _fake_save_refs)
    monkeypatch.setattr(ingest, "save_paper_tables", _fake_save_tables)
    monkeypatch.setattr(ingest, "save_paper_figures", _fake_save_figs)
    monkeypatch.setattr(ingest, "async_add_documents", _fake_add_docs)
    monkeypatch.setattr(ingest, "invalidate_retriever_cache", lambda c: events.append(("inv_r", c)))
    monkeypatch.setattr(ingest, "invalidate_search_cache", lambda c: events.append(("inv_s", c)))
    monkeypatch.setattr(ingest, "bump_chat_version", _fake_bump)
    monkeypatch.setattr(ingest, "count_chat_papers", lambda _db, _c: _ret(2))
    monkeypatch.setattr(ingest, "get_chat", lambda _db, _c: _ret(SimpleNamespace(title="Existing")))

    db = _FakeAsyncSession()
    out_pid = await ingest.ingest_pdf(chat_id, str(pdf), db=db, source_filename="paper.pdf")
    assert uuid.UUID(out_pid)
    assert "Encoder-decoder diagram." in chunks[0].page_content
    assert chunks[1].page_content == "Already has desc"
    assert chunks[2].page_content == "OOB fig"
    embed_sizes = [e[1] for e in events if e[0] == "embed"]
    assert embed_sizes == [32, 3]
    assert ("tables", 1) in events and ("figs", 2) in events and ("refs", 1) in events
    assert ("bump", chat_id) in events

    # Explicit paper_id=None, db=None skips DB writes
    no_db_pid = await ingest.ingest_pdf(chat_id, str(pdf), db=None)
    assert uuid.UUID(no_db_pid)
    assert no_db_pid != pid


@pytest.mark.asyncio
async def test_ingest_pdf_empty_chunks_triggers_cleanup_only_when_created(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pdf = tmp_path / "empty.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr(ingest, "BASE_DIR", str(tmp_path / "store"))
    cleaned: list[str] = []

    async def _empty_parse(*_a: Any, **_kw: Any) -> tuple[list[Document], Any]:
        return [], SimpleNamespace(figures=[], tables=[], references_raw="")

    async def _fake_cleanup(_db: Any, _cid: str, paper_id: str, *_a: Any) -> None:
        cleaned.append(paper_id)

    monkeypatch.setattr(ingest, "parse_pdf_document", _empty_parse)
    monkeypatch.setattr(ingest, "_cleanup_failed_paper", _fake_cleanup)
    monkeypatch.setattr(ingest, "count_chat_papers", lambda _db, _c: _ret(2))
    monkeypatch.setattr(ingest, "get_chat", lambda _db, _c: _ret(None))

    db = _FakeAsyncSession()
    with pytest.raises(CustomException, match="PDF ingestion failed"):
        await ingest.ingest_pdf(str(uuid.uuid4()), str(pdf), db=db)
    assert len(cleaned) == 1

    # Pre-reserved paper_id also cleans up on failure (F-02)
    cleaned.clear()
    reserved_pid = str(uuid.uuid4())
    with pytest.raises(CustomException, match="PDF ingestion failed"):
        await ingest.ingest_pdf(str(uuid.uuid4()), str(pdf), db=db, paper_id=reserved_pid)
    assert cleaned == [reserved_pid]


# ---------------------------------------------------------------------------
# pipeline/stages.py
# ---------------------------------------------------------------------------


def test_stages_text_and_year_helpers() -> None:
    cleaned = stages_common.clean_text(r"Cost is $5M to $10M and \frac{1}{2} plus $x+y$", 200)
    assert "$5M to $10M" in cleaned
    assert r"\frac" not in cleaned
    assert "$x+y$" not in cleaned
    assert stages_common.pick_section({"a": "foo", "b": "bar"}, ("a", "b"), 10) == "foo bar"

    assert stages.extract_paper_year({"year": "2023"}, "") == 2023
    assert stages.extract_paper_year({"year": "1900"}, "Published in 2021.") == 2021
    assert stages.extract_paper_year({}, "Hidden size 2048 dim and 2000 tokens.") is None


@pytest.mark.asyncio
async def test_stages_critique_refine_rescore_and_empty_refine(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.paperloom.domain.schemas import SummaryPatch, SummaryPatchOutput

    # 1. Verifier unavailable -> returns None quality/validation and skips LLM
    monkeypatch.setattr(settings, "CRITIC_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(
        stages_critic,
        "verify_summary",
        lambda *_a, **_kw: {
            "faithfulness_score": None,
            "hallucination_score": None,
            "hallucinated_sentences": [],
            "sentence_details": [],
            "verifier_available": False,
        },
    )
    res_unavail = await stages.critique_and_refine("Initial summary text.", {}, [])
    assert res_unavail["quality_score"] is None
    assert res_unavail["critic_validated"] is None
    assert res_unavail["critic_attempts"] == 0

    # 2. Clean verified draft with no missing grounded entities -> skips LLM entirely
    struct_calls = 0

    async def _fail_if_called(_prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        nonlocal struct_calls
        struct_calls += 1
        raise AssertionError("LLM should not be called on clean draft")

    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _fail_if_called)
    monkeypatch.setattr(
        stages_critic,
        "verify_summary",
        lambda text, *_a, **_kw: {
            "faithfulness_score": 1.0,
            "hallucination_score": 0.0,
            "hallucinated_sentences": [],
            "sentence_details": [
                {
                    "claim": text,
                    "score": 0.9,
                    "is_supported": True,
                    "checks_failed": [],
                    "best_chunk_id": "c0",
                    "best_page": 1,
                }
            ],
            "verifier_available": True,
        },
    )
    clean_res = await stages.critique_and_refine(
        "BERT achieves 90.0 F1 on SciFact.",
        {"models": ["BERT"], "datasets": ["SciFact"]},
        [{"chunk_id": "c0", "page": 1, "text": "BERT achieves 90.0 F1 on SciFact."}],
    )
    assert struct_calls == 0
    assert clean_res["critic_attempts"] == 0
    assert clean_res["critic_validated"] is True
    assert clean_res["quality_score"] == 10.0

    # 3. Evidence retrieval reaches chunk beyond chunks[:4] and surgical patch improves faithfulness
    chunks = [
        {"chunk_id": f"c{i}", "page": i + 1, "text": f"Background filler paragraph number {i}."}
        for i in range(6)
    ]
    chunks.append(
        {
            "chunk_id": "c6",
            "page": 7,
            "text": "Results table: SparseBERT achieves 84.5 F1 on SciFact benchmark.",
        }
    )
    seen_prompts: list[str] = []

    def _mock_verify(text: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
        if "99.9" in text:
            return {
                "faithfulness_score": 0.5,
                "hallucination_score": 0.5,
                "hallucinated_sentences": ["SparseBERT achieves 99.9 F1."],
                "sentence_details": [
                    {
                        "claim": "SparseBERT achieves 99.9 F1.",
                        "score": 0.2,
                        "is_supported": False,
                        "checks_failed": ["numeric_mismatch:99.9"],
                        "best_chunk_id": "c6",
                        "best_page": 7,
                    }
                ],
                "verifier_available": True,
            }
        return {
            "faithfulness_score": 1.0,
            "hallucination_score": 0.0,
            "hallucinated_sentences": [],
            "sentence_details": [
                {
                    "claim": text,
                    "score": 0.92,
                    "is_supported": True,
                    "checks_failed": [],
                    "best_chunk_id": "c6",
                    "best_page": 7,
                }
            ],
            "verifier_available": True,
        }

    async def _patch_struct(prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        seen_prompts.append(prompt)
        return (
            SummaryPatchOutput(
                patches=[
                    SummaryPatch(
                        old="SparseBERT achieves 99.9 F1.",
                        new="SparseBERT achieves 84.5 F1 on SciFact.",
                    )
                ],
                missing_additions=["Evaluation was performed on the SciFact benchmark."],
            ),
            {"attempts": 1, "repaired": False},
        )

    monkeypatch.setattr(stages_critic, "verify_summary", _mock_verify)
    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _patch_struct)
    res_ok = await stages.critique_and_refine(
        "Intro sentence. SparseBERT achieves 99.9 F1.",
        {"models": ["SparseBERT"], "datasets": ["SciFact"]},
        chunks,
    )
    assert "chunk=c6" in seen_prompts[0]
    assert "84.5 F1 on SciFact" in res_ok["refined_summary"]
    assert res_ok["accepted_patches"] >= 1
    assert res_ok["rolled_back"] is False
    assert res_ok["faithfulness_score"] == 1.0
    assert res_ok["critic_attempts"] == 1
    assert res_ok["refine_prompt_version"] is not None

    # 4. Rollback gate rejects a patch that lowers faithfulness
    def _mock_verify_regress(text: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
        if "BAD_CLAIM" in text:
            return {
                "faithfulness_score": 0.0,
                "hallucination_score": 1.0,
                "hallucinated_sentences": ["BAD_CLAIM"],
                "sentence_details": [
                    {
                        "claim": "BAD_CLAIM",
                        "score": 0.1,
                        "is_supported": False,
                        "checks_failed": [],
                        "best_chunk_id": "c6",
                        "best_page": 7,
                    }
                ],
                "verifier_available": True,
            }
        return _mock_verify("SparseBERT achieves 99.9 F1.")

    async def _bad_patch(_prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        return (
            SummaryPatchOutput(
                patches=[SummaryPatch(old="SparseBERT achieves 99.9 F1.", new="BAD_CLAIM")]
            ),
            {"attempts": 1, "repaired": False},
        )

    monkeypatch.setattr(stages_critic, "verify_summary", _mock_verify_regress)
    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _bad_patch)
    res_rb = await stages.critique_and_refine(
        "Intro sentence. SparseBERT achieves 99.9 F1.",
        {"models": ["SparseBERT"]},
        chunks,
    )
    assert res_rb["refined_summary"] == "Intro sentence. SparseBERT achieves 99.9 F1."
    assert res_rb["rolled_back"] is True
    assert res_rb["accepted_patches"] == 0

    # 5. CRITIC_MAX_ATTEMPTS=0 skips LLM even when draft has flagged sentence
    calls_zero = 0

    async def _count_struct(_prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        nonlocal calls_zero
        calls_zero += 1
        return SummaryPatchOutput(patches=[]), {"attempts": 1, "repaired": False}

    monkeypatch.setattr(settings, "CRITIC_MAX_ATTEMPTS", 0)
    monkeypatch.setattr(stages_critic, "verify_summary", _mock_verify)
    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _count_struct)
    res_zero = await stages.critique_and_refine(
        "SparseBERT achieves 99.9 F1.", {"models": ["SparseBERT"]}, chunks
    )
    assert calls_zero == 0
    assert res_zero["critic_attempts"] == 0
    assert res_zero["refine_prompt_version"] is None

    # 6. LLM error propagates
    async def _boom(_prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        raise RuntimeError("critic down")

    monkeypatch.setattr(settings, "CRITIC_MAX_ATTEMPTS", 1)
    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _boom)
    with pytest.raises(RuntimeError, match="critic down"):
        await stages.critique_and_refine(
            "SparseBERT achieves 99.9 F1.", {"models": ["SparseBERT"]}, chunks
        )

    # 7. max_attempts=2 loops up to 2 attempts while improving step-by-step
    step_calls = 0

    def _mock_two_steps(text: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
        bad = []
        details = []
        for s in ("Claim one bad.", "Claim two bad."):
            if s in text:
                bad.append(s)
                details.append(
                    {
                        "claim": s,
                        "score": 0.1,
                        "is_supported": False,
                        "checks_failed": [],
                        "best_chunk_id": "c6",
                        "best_page": 7,
                    }
                )
        faith = 1.0 - 0.5 * len(bad)
        return {
            "faithfulness_score": faith,
            "hallucination_score": 1.0 - faith,
            "hallucinated_sentences": bad,
            "sentence_details": details,
            "verifier_available": True,
        }

    async def _two_step_patch(_prompt: str, _schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        nonlocal step_calls
        step_calls += 1
        old = "Claim one bad." if step_calls == 1 else "Claim two bad."
        return SummaryPatchOutput(patches=[SummaryPatch(old=old, new="")]), {
            "attempts": 1,
            "repaired": False,
        }

    monkeypatch.setattr(stages_critic, "verify_summary", _mock_two_steps)
    monkeypatch.setattr(stages_critic.ollama_client, "structured_chat", _two_step_patch)
    res_two = await stages.critique_and_refine(
        "Good intro sentence. Claim one bad. Claim two bad.", {}, chunks, max_attempts=2
    )
    assert step_calls == 2
    assert res_two["critic_attempts"] == 2
    assert res_two["accepted_patches"] == 2
    assert res_two["refined_summary"] == "Good intro sentence."
    assert res_two["faithfulness_score"] == 1.0


@pytest.mark.asyncio
async def test_stages_summarize_triples_gaps_compare_and_lit_review(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Empty summary raises RuntimeError
    monkeypatch.setattr(
        stages.ollama_client, "chat", lambda *_a, **_kw: _ret(ChatMessage(content="   "))
    )
    with pytest.raises(RuntimeError, match="empty summary"):
        await stages.summarize_paper({"abstract": "test"}, {})

    # Triples: short input returns []
    assert await stages.extract_triples({"abstract": "too short"}, {}) == []

    # Triples: filters self-loops, formulas, digits-only, duplicates; prioritizes ACHIEVES
    triples_out = TripleListOutput(
        triples=[
            KnowledgeTriple(subject="BERT", relation="USES", object="attention", confidence=0.9),
            KnowledgeTriple(subject="BERT", relation="USES", object="BERT", confidence=0.95),
            KnowledgeTriple(subject="BERT", relation="USES", object="123+456", confidence=0.99),
            KnowledgeTriple(subject="BERT", relation="USES", object="12.5", confidence=0.99),
            KnowledgeTriple(subject="bert", relation="uses", object="Attention", confidence=0.5),
            KnowledgeTriple(
                subject="BERT", relation="ACHIEVES", object="82 F1 on GLUE", confidence=0.7
            ),
        ]
    )

    async def _struct_router(_prompt: str, schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        if schema is ExtractedEntities:
            return ExtractedEntities(models=["BERT"], datasets=["GLUE"], tasks=["QA"]), {
                "attempts": 1,
                "repaired": False,
            }
        if schema is TripleListOutput:
            return triples_out, {"attempts": 1, "repaired": False}
        if schema in (GapInterpretationOutput, GapInterpretationLLMOutput):
            return (
                GapInterpretationLLMOutput(
                    research_gaps=[ResearchGapLLMItem(gap="Cross-domain eval", novelty_score=7.5)],
                    future_directions=["Try medical QA"],
                    overall_novelty_score=7.5,
                ),
                {"attempts": 1, "repaired": False},
            )
        if schema in (CrossPaperGapOutput, CrossPaperGapLLMOutput):
            return (
                CrossPaperGapLLMOutput(
                    cross_paper_gaps=[
                        CrossPaperGapLLMItem(
                            gap="BERT not tested on SQuAD",
                            novelty_score=8.0,
                            paper_1="p1.pdf",
                            paper_2="p2.pdf",
                        )
                    ],
                    field_level_insight="Fragmented evals",
                    overall_novelty_score=8.0,
                ),
                {"attempts": 1, "repaired": False},
            )
        if schema is ComparisonOutput:
            return (
                ComparisonOutput(
                    comparison_table={"headers": ["Paper"], "rows": [["p1.pdf"]]},
                    ranking=["p1.pdf"],
                    evolution_trends="Upward",
                    positioning="Leading",
                ),
                {"attempts": 1, "repaired": False},
            )
        if schema is ThemesOutput:
            return ThemesOutput(themes=["Sparse Attention"]), {"attempts": 1, "repaired": False}
        if schema is LiteratureReviewOutput:
            return (
                LiteratureReviewOutput(
                    review_text="Comprehensive review.",
                    research_gaps_summary="Gaps remain.",
                    future_directions="More benchmarks.",
                    overall_quality=8.5,
                ),
                {"attempts": 1, "repaired": False},
            )
        raise AssertionError(f"Unexpected schema: {schema}")

    monkeypatch.setattr(stages.ollama_client, "structured_chat", _struct_router)

    ents = await stages.extract_entities({"abstract": "BERT on GLUE", "tables": "| m | s |"})
    assert ents["repaired"] is False and "prompt_version" in ents

    long_results = (
        "BERT is evaluated extensively on GLUE benchmark and achieves strong accuracy across tasks."
    )
    triples = await stages.extract_triples({"results": long_results}, ents)
    assert len(triples) == 2
    assert triples[0]["relation"] == "ACHIEVES"
    assert triples[1]["relation"] == "USES"

    fake_neo = SimpleNamespace(
        get_edges_by_type=lambda _cid, rel, strict=False: (
            [{"subject": "bert", "object": "glue"}] if rel == "EVALUATED_ON" else []
        )
    )
    gaps = await stages.detect_paper_gaps(
        "c1",
        {"models": ["BERT"], "datasets": ["GLUE", "SQuAD"], "tasks": ["QA"]},
        neo4j=fake_neo,
    )
    edge_pairs = [(e["source"], e["relation"], e["target"]) for e in gaps["missing_edges"]]
    assert ("BERT", "EVALUATED_ON", "GLUE") not in edge_pairs
    assert ("BERT", "EVALUATED_ON", "SQuAD") in edge_pairs
    assert ("BERT", "APPLIED_TO", "QA") in edge_pairs

    # Cross-paper gaps: <2 papers, no candidates, and disjoint shared-entity attribution
    assert (await stages.detect_cross_paper_gaps([{"filename": "only.pdf"}]))[
        "cross_paper_gaps"
    ] == []
    same_ents = [
        {"filename": "a.pdf", "entities": {"models": ["BERT"], "datasets": ["GLUE"]}},
        {"filename": "b.pdf", "entities": {"models": ["BERT"], "datasets": ["GLUE"]}},
    ]
    assert (await stages.detect_cross_paper_gaps(same_ents))["cross_paper_gaps"] == []

    disjoint = [
        {"filename": "p1.pdf", "entities": {"models": ["BERT", "Shared"], "datasets": ["GLUE"]}},
        {
            "filename": "p2.pdf",
            "entities": {"models": ["Shared"], "datasets": ["SQuAD"], "tasks": ["NER"]},
        },
    ]
    cands = stages.find_cross_paper_candidates(disjoint)
    assert any(c["paper_1"] == "p1.pdf" and c["paper_2"] == "p2.pdf" for c in cands)
    assert not any(c["gap"].startswith("Shared ") and "SQuAD" in c["gap"] for c in cands)
    cross = await stages.detect_cross_paper_gaps(disjoint)
    assert cross["overall_novelty_score"] == 8.0

    # compare_papers & generate_literature_review empty + happy paths
    assert (await stages.compare_papers([]))["ranking"] == []
    assert (await stages.generate_literature_review([]))["themes"] == []

    analyses = [
        SimpleNamespace(
            filename="p1.pdf",
            paper_year=2023,
            entities={
                "models": ["BERT"],
                "datasets": ["GLUE"],
                "metrics": ["F1"],
                "methods": ["MLM"],
            },
            refined_summary="Summary one.",
            summaries={"comprehensive": "Summary one."},
            research_gaps=[{"gap": "Needs scaling"}],
        )
    ]
    comp = await stages.compare_papers(analyses)
    assert comp["ranking"] == ["p1.pdf"]

    rev = await stages.generate_literature_review(
        analyses, comparison=comp, bibliography=[{"title": "Attention", "year": 2017}]
    )
    assert rev["themes"] == ["Sparse Attention"]
    assert rev["review_text"] == "Comprehensive review."
    assert rev["bibliography"] == [{"title": "Attention", "year": 2017}]


# ---------------------------------------------------------------------------
# pipeline/analysis_runner.py
# ---------------------------------------------------------------------------


def test_fetch_paper_chunks_sync_paginates_filters_and_sorts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        stage_helpers,
        "scroll_chunks",
        lambda _cid, **_kw: [
            Document(
                page_content="Results text",
                metadata={"section": "Results", "page_number": 2, "chunk_id": "c2"},
            ),
            Document(
                page_content="   ",
                metadata={"section": "body"},
            ),
            Document(
                page_content="Abstract text",
                metadata={"section": "Abstract", "page_number": 1, "start_char": 0},
            ),
        ],
    )
    sections, rich = stage_helpers.fetch_paper_chunks_sync("c1", "p1")
    assert len(rich) == 2
    assert sections["abstract"] == "Abstract text"
    assert sections["results"] == "Results text"


@pytest.mark.asyncio
async def test_analysis_runner_happy_path_two_papers_and_helpers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = SimpleNamespace(
        id=uuid.uuid4(),
        filename="later_paper.pdf",
        paper_year=2024,
        created_at=datetime(2024, 1, 2, tzinfo=UTC),
        entities={},
        summaries={},
        refined_summary="s1",
        quality_score=8.0,
        critic_validated=True,
        missing_entities=[],
        faithfulness_score=0.9,
        hallucination_score=0.1,
        hallucinated_sentences=[],
        summary_sentence_support=[],
        missing_edges=[],
        research_gaps=[{"gap": "g1"}],
        future_directions=[],
        novelty_score=7.0,
    )
    p2 = SimpleNamespace(
        id=uuid.uuid4(),
        filename="earlier_paper.pdf",
        paper_year=2021,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        entities={},
        summaries={},
        refined_summary="s2",
        quality_score=7.5,
        critic_validated=True,
        missing_entities=[],
        faithfulness_score=0.85,
        hallucination_score=0.15,
        hallucinated_sentences=[],
        summary_sentence_support=[],
        missing_edges=[],
        research_gaps=[{"gap": "g2"}],
        future_directions=[],
        novelty_score=6.5,
    )
    papers = {str(p1.id): p1, str(p2.id): p2}
    stage_events: list[tuple[str, str, str | None]] = []
    snapshot_order: list[int | None] = []
    saved_calls: list[str] = []

    class _FakeNeo:
        async def build_paper_graph(self, *_a: Any, **_kw: Any) -> None:
            saved_calls.append("build_graph")
            if _kw.get("references"):
                saved_calls.append(f"cites:{len(_kw['references'])}")

        def create_citation_edges(self, _cid: str, _pid: str, cites: list[Any]) -> int:
            saved_calls.append(f"cites:{len(cites)}")
            return len(cites)

    class _FakeTracker:
        async def rebuild_chat_snapshots(
            self, _db: Any, _cid: str, ordered_papers: list[dict[str, Any]]
        ) -> list[dict[str, Any]]:
            for p in ordered_papers:
                snapshot_order.append(p.get("paper_year"))
            return []

    monkeypatch.setattr(analysis_runner, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(stage_helpers, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(paper_analysis, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(paper_analysis, "Neo4jService", _FakeNeo)
    monkeypatch.setattr(analysis_runner, "Neo4jService", _FakeNeo)
    monkeypatch.setattr(analysis_runner, "GraphEvolutionTracker", _FakeTracker)
    monkeypatch.setattr(paper_analysis, "active_collection_name", lambda: "test_col")
    monkeypatch.setattr(stage_helpers, "is_job_cancelled", lambda _db, _jid: _ret(False))

    async def _start_stage(
        _db: Any, _jid: str, _cid: str, name: str, paper_id: str | None = None, **_kw: Any
    ) -> Any:
        stage_events.append(("start", name, paper_id))
        return SimpleNamespace(id=uuid.uuid4())

    async def _finish_stage(_db: Any, _sid: str, status: str, **_kw: Any) -> None:
        stage_events.append(("finish", status, None))

    monkeypatch.setattr(stage_helpers, "start_job_stage", _start_stage)
    monkeypatch.setattr(stage_helpers, "finish_job_stage", _finish_stage)
    monkeypatch.setattr(analysis_runner, "get_chat_analyses", lambda _db, _cid: _ret([p1, p2]))
    monkeypatch.setattr(paper_analysis, "get_chat_analyses", lambda _db, _cid: _ret([p1, p2]))
    monkeypatch.setattr(paper_analysis, "get_chat_entity_aliases", lambda _db, _cid: _ret([]))
    monkeypatch.setattr(
        stage_helpers,
        "get_paper_analysis",
        lambda _db, pid, **_kw: _ret(papers.get(str(pid))),
    )
    monkeypatch.setattr(
        paper_analysis,
        "get_paper_analysis",
        lambda _db, pid, **_kw: _ret(papers.get(str(pid))),
    )
    monkeypatch.setattr(
        paper_analysis,
        "get_paper_tables",
        lambda _db, _pid, **_kw: _ret([{"markdown": "| a | b |"}]),
    )
    monkeypatch.setattr(
        paper_analysis,
        "fetch_paper_chunks_sync",
        lambda _cid, _pid: (
            {"abstract": "Published 2024"},
            [{"text": "BERT 80 F1", "page": 1, "section": "results"}],
        ),
    )

    async def _update_pa(_db: Any, pid: str, **kw: Any) -> None:
        row = papers[str(pid)]
        for k, v in kw.items():
            if k != "chat_id":
                setattr(row, k, v)

    monkeypatch.setattr(paper_analysis, "update_paper_analysis", _update_pa)
    monkeypatch.setattr(analysis_runner, "update_paper_analysis", _update_pa)
    monkeypatch.setattr(
        paper_analysis,
        "extract_entities",
        lambda _sec, **_kw: _ret(
            {"models": ["BERT"], "datasets": ["GLUE"], "metrics": ["F1"], "year": "2022"}
        ),
    )
    monkeypatch.setattr(
        paper_analysis,
        "extract_paper_year",
        lambda _e, _txt: 2024 if len(snapshot_order) == 0 and p1.entities else 2021,
    )
    monkeypatch.setattr(
        paper_analysis,
        "summarize_paper",
        lambda _s, _e, **_kw: _ret({"comprehensive": "Summary."}),
    )
    monkeypatch.setattr(
        paper_analysis,
        "critique_and_refine",
        lambda *_a, **_kw: _ret(
            {
                "refined_summary": "Refined.",
                "quality_score": 8.0,
                "critic_validated": True,
                "missing_entities": [],
                "faithfulness_score": 0.9,
                "hallucination_score": 0.1,
                "hallucinated_sentences": [],
                "sentence_details": [],
            }
        ),
    )
    monkeypatch.setattr(
        paper_analysis,
        "extract_triples",
        lambda *_a, **_kw: _ret([{"subject": "BERT", "relation": "USES", "object": "attn"}]),
    )
    monkeypatch.setattr(
        paper_analysis,
        "save_triples",
        lambda *_a, **_kw: _ret(saved_calls.append("save_triples")),
    )
    monkeypatch.setattr(
        paper_analysis,
        "filter_triples",
        lambda raw, _chunks, **_kw: [{**t, "is_supported": True} for t in raw],
    )
    monkeypatch.setattr(
        paper_analysis,
        "get_paper_references",
        lambda _db, _pid, **_kw: _ret([{"title": "Sibling", "year": 2021}]),
    )
    monkeypatch.setattr(
        analysis_runner,
        "get_paper_references",
        lambda _db, _pid, **_kw: _ret([{"title": "Sibling", "year": 2021}]),
    )
    monkeypatch.setattr(
        paper_analysis,
        "link_local_papers",
        lambda refs, _meta, pid: [{**refs[0], "linked_paper_id": f"other-{pid[:4]}"}],
    )
    monkeypatch.setattr(
        paper_analysis,
        "save_paper_references",
        lambda *_a, **_kw: _ret(saved_calls.append("save_refs")),
    )
    monkeypatch.setattr(
        paper_analysis,
        "detect_paper_gaps",
        lambda *_a, **_kw: _ret(
            {
                "missing_edges": [],
                "research_gaps": [{"gap": "g"}],
                "future_directions": [],
                "novelty_score": 7.0,
            }
        ),
    )
    monkeypatch.setattr(paper_analysis, "score_gaps", lambda gaps, _chunks: gaps)
    monkeypatch.setattr(
        analysis_runner,
        "compare_papers",
        lambda *_a, **_kw: _ret({"comparison_table": {}, "ranking": ["a"]}),
    )
    monkeypatch.setattr(
        analysis_runner,
        "save_comparison",
        lambda *_a, **_kw: _ret(saved_calls.append("save_comparison")),
    )
    monkeypatch.setattr(
        analysis_runner,
        "detect_cross_paper_gaps",
        lambda *_a, **_kw: _ret(
            {"cross_paper_gaps": [{"gap": "cg"}], "overall_novelty_score": 8.0}
        ),
    )
    monkeypatch.setattr(
        analysis_runner,
        "generate_literature_review",
        lambda *_a, **_kw: _ret(
            {"themes": ["T1"], "review_text": "Review", "overall_quality": 8.0}
        ),
    )
    monkeypatch.setattr(
        analysis_runner,
        "save_literature_review",
        lambda *_a, **_kw: _ret(saved_calls.append("save_lit_review")),
    )
    monkeypatch.setattr(
        analysis_runner,
        "bump_chat_version",
        lambda _cid: _ret(saved_calls.append("bump")),
    )

    # Restore real year ordering across p1 (2024) and p2 (2021)
    years_iter = iter([2024, 2021])
    monkeypatch.setattr(paper_analysis, "extract_paper_year", lambda _e, _t: next(years_iter))
    import src.paperloom.knowledge_graph.graphrag as graphrag_mod

    monkeypatch.setattr(graphrag_mod, "export_chat_triples_for_graphrag", lambda _cid: [])

    res = await analysis_runner.run_full_analysis(
        "c1",
        [str(p1.id), str(p2.id)],
        llm_id="qwen3.5:4b",
        job_id=str(uuid.uuid4()),
        resume=False,
    )
    assert res["status"] == "completed"
    assert len(res["succeeded"]) == 2
    assert snapshot_order == [2021, 2024]  # sorted chronologically!
    assert "save_comparison" in saved_calls and "save_lit_review" in saved_calls
    assert "cites:1" in saved_calls and "bump" in saved_calls

    # Test helper reloaders directly (found & missing rows)
    assert await stage_helpers.reload_field(str(p1.id), "refined_summary", "") == "Refined."
    assert await stage_helpers.reload_field("missing", "refined_summary", "def") == "def"
    assert (await stage_helpers.reload_critic(str(p1.id)))["quality_score"] == 8.0
    assert await stage_helpers.reload_critic("missing") == {}
    monkeypatch.setattr(
        stage_helpers, "get_paper_triples", lambda _db, _pid, supported_only=False: _ret([])
    )
    assert await stage_helpers.reload_triples(str(p1.id), supported_only=True) == []
    assert (await stage_helpers.reload_gaps(str(p1.id)))["novelty_score"] == 7.0
    assert await stage_helpers.reload_gaps("missing") == {}
    assert await stage_helpers.noop_bool() is True
    assert await stage_helpers.noop_int() == 0
    assert await stage_helpers.noop_dict() == {}


@pytest.mark.asyncio
async def test_analysis_runner_resume_skip_non_fatal_cancel_and_all_failed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    p1 = SimpleNamespace(
        id=uuid.uuid4(),
        filename="paper1.pdf",
        paper_year=2023,
        created_at=datetime(2024, 1, 1, tzinfo=UTC),
        entities={"models": ["BERT"]},
        summaries={"comprehensive": "Cached summary"},
        refined_summary="Cached refined",
        quality_score=8.0,
        critic_validated=True,
        missing_entities=[],
        faithfulness_score=0.9,
        hallucination_score=0.1,
        hallucinated_sentences=[],
        summary_sentence_support=[],
        missing_edges=[],
        research_gaps=[],
        future_directions=[],
        novelty_score=5.0,
    )
    pid = str(p1.id)
    paper_stage_names = [
        "entity_extraction",
        "summarization",
        "critic",
        "triple_extraction",
        "triple_filter",
        "knowledge_graph",
        "local_references",
        "gap_detection",
    ]
    cross_stage_names = [
        "comparison",
        "cross_paper_gaps",
        "literature_review",
        "community_summaries",
    ]

    monkeypatch.setattr(analysis_runner, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(stage_helpers, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(paper_analysis, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(stage_helpers, "is_job_cancelled", lambda _db, _jid: _ret(False))
    monkeypatch.setattr(analysis_runner, "get_chat_analyses", lambda _db, _cid: _ret([p1]))
    monkeypatch.setattr(paper_analysis, "get_chat_analyses", lambda _db, _cid: _ret([p1]))
    monkeypatch.setattr(paper_analysis, "get_chat_entity_aliases", lambda _db, _cid: _ret([]))
    monkeypatch.setattr(stage_helpers, "get_paper_analysis", lambda _db, _p, **_kw: _ret(p1))
    monkeypatch.setattr(paper_analysis, "get_paper_analysis", lambda _db, _p, **_kw: _ret(p1))
    monkeypatch.setattr(paper_analysis, "get_paper_tables", lambda _db, _p, **_kw: _ret([]))
    monkeypatch.setattr(stage_helpers, "get_paper_triples", lambda _db, _p, **_kw: _ret([]))
    monkeypatch.setattr(paper_analysis, "get_paper_references", lambda _db, _p, **_kw: _ret([]))
    monkeypatch.setattr(analysis_runner, "get_paper_references", lambda _db, _p, **_kw: _ret([]))
    monkeypatch.setattr(paper_analysis, "update_paper_analysis", lambda *_a, **_kw: _ret(None))
    monkeypatch.setattr(analysis_runner, "update_paper_analysis", lambda *_a, **_kw: _ret(None))
    monkeypatch.setattr(analysis_runner, "bump_chat_version", lambda _cid: _ret(None))
    monkeypatch.setattr(
        paper_analysis,
        "fetch_paper_chunks_sync",
        lambda _c, _p: ({"abstract": "ok"}, [{"text": "chunk", "page": 1}]),
    )
    monkeypatch.setattr(paper_analysis, "extract_paper_year", lambda _e, _t: 2023)

    class _BoomTracker:
        async def rebuild_chat_snapshots(self, *_a: Any, **_kw: Any) -> list[dict[str, Any]]:
            raise RuntimeError("neo4j down")

    monkeypatch.setattr(analysis_runner, "GraphEvolutionTracker", _BoomTracker)

    async def _completed_keys_for_fps(
        _db: Any, _cid: str, expected_fps: dict[tuple[str | None, str], str]
    ) -> set[tuple[str | None, str]]:
        out: set[tuple[str | None, str]] = set()
        for key in expected_fps:
            p_key, st_name = key
            if (
                p_key == pid
                and st_name in paper_stage_names
                or p_key is None
                and st_name in cross_stage_names
            ):
                out.add(key)
        return out

    monkeypatch.setattr(
        analysis_runner, "get_completed_stage_keys_for_fps", _completed_keys_for_fps
    )
    monkeypatch.setattr(stage_helpers, "get_comparison", lambda _db, _cid: _ret(None))
    monkeypatch.setattr(stage_helpers, "get_literature_review", lambda _db, _cid: _ret(None))

    def _should_not_run(*_a: Any, **_kw: Any) -> Any:
        raise AssertionError("Stage should have been skipped on resume")

    monkeypatch.setattr(paper_analysis, "extract_entities", _should_not_run)
    monkeypatch.setattr(paper_analysis, "summarize_paper", _should_not_run)
    monkeypatch.setattr(analysis_runner, "compare_papers", _should_not_run)

    res = await analysis_runner.run_full_analysis("c1", [pid], llm_id="qwen3.5:4b", resume=True)
    assert res["status"] == "completed"
    assert res["succeeded"] == [pid]
    assert res["papers"][pid]["entities"] == {"models": ["BERT"]}

    # Non-fatal stage error continuation + fatal stage error inside run_stage
    statuses: list[str] = []
    monkeypatch.setattr(
        stage_helpers,
        "start_job_stage",
        lambda *_a, **_kw: _ret(SimpleNamespace(id=uuid.uuid4())),
    )
    monkeypatch.setattr(
        stage_helpers,
        "finish_job_stage",
        lambda _db, _sid, st, **_kw: _ret(statuses.append(st)),
    )
    non_fatal_out = await stage_helpers.run_stage(
        job_id="j1",
        chat_id="c1",
        paper_id=pid,
        stage_name="critic",
        fingerprint="fp",
        completed=set(),
        force=False,
        fn=lambda: _raise_async(RuntimeError("minor")),
        on_skip=lambda: _ret(None),
        non_fatal=True,
    )
    assert non_fatal_out is None
    assert statuses[-1] == "failed"

    with pytest.raises(analysis_runner.JobCancelledError):
        await stage_helpers.run_stage(
            job_id="j1",
            chat_id="c1",
            paper_id=pid,
            stage_name="summarization",
            fingerprint="fp",
            completed=set(),
            force=False,
            fn=lambda: _raise_async(analysis_runner.JobCancelledError("stop")),
            on_skip=lambda: _ret(None),
        )
    assert statuses[-1] == "cancelled"

    # check_cancelled tolerates DB error and raises JobCancelledError when cancelled
    monkeypatch.setattr(
        stage_helpers, "is_job_cancelled", lambda _db, _j: _raise_async(RuntimeError("db down"))
    )
    await stage_helpers.check_cancelled("j1")  # logs warning, does not raise
    monkeypatch.setattr(stage_helpers, "is_job_cancelled", lambda _db, _j: _ret(True))
    with pytest.raises(analysis_runner.JobCancelledError):
        await stage_helpers.check_cancelled("j1")

    # run_full_analysis cancellation marks paper cancelled and re-raises
    marked_statuses: list[str] = []

    async def _track_update(_db: Any, _pid: str, **kw: Any) -> None:
        if "analysis_status" in kw:
            marked_statuses.append(kw["analysis_status"])

    monkeypatch.setattr(paper_analysis, "update_paper_analysis", _track_update)
    monkeypatch.setattr(analysis_runner, "update_paper_analysis", _track_update)
    with pytest.raises(analysis_runner.JobCancelledError):
        await analysis_runner.run_full_analysis(
            "c1", [pid], llm_id="qwen3.5:4b", job_id="j1", force=True
        )
    assert "cancelled" in marked_statuses

    # All-papers-failed short circuit (no chunks + missing paper)
    monkeypatch.setattr(stage_helpers, "is_job_cancelled", lambda _db, _j: _ret(False))
    monkeypatch.setattr(paper_analysis, "fetch_paper_chunks_sync", lambda _c, _p: ({}, []))
    monkeypatch.setattr(
        paper_analysis, "get_paper_analysis", lambda _db, p, **_kw: _ret(p1 if p == pid else None)
    )
    failed_res = await analysis_runner.run_full_analysis(
        "c1", [pid, "missing-id"], llm_id="qwen3.5:4b", force=True
    )
    assert failed_res["status"] == "failed"
    assert failed_res["succeeded"] == []
    assert set(failed_res["errors"]) == {pid, "missing-id"}


async def _raise_async(exc: BaseException) -> Any:
    raise exc


# ---------------------------------------------------------------------------
# worker.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_worker_vram_heartbeat_and_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    wid = worker.worker_identity()
    assert wid and ":" not in wid

    # _release_stage_vram tolerates coordinator & CUDA errors
    monkeypatch.setattr(
        worker.coordinator, "release", lambda _name: (_ for _ in ()).throw(RuntimeError("nope"))
    )
    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        _make_torch_stub(available=True, empty_cache_exc=RuntimeError("cuda busy")),
    )
    worker._release_stage_vram()

    # signal_job_cancel sets best-effort Redis hint
    fake_r = FakeRedis()
    monkeypatch.setattr(worker.redis_service, "get_redis", lambda: _ret(fake_r))
    await worker.signal_job_cancel("j1")
    assert await fake_r.get("job:cancel:j1") == "1"

    # _heartbeat_loop retries transient failure then cancels cleanly
    monkeypatch.setattr(worker, "JOB_HEARTBEAT_SEC", 0.001)
    monkeypatch.setattr(worker, "AsyncSessionLocal", _FakeAsyncSession)
    beats = 0
    beat_event = asyncio.Event()

    async def _hb(_db: Any, _jid: str) -> None:
        nonlocal beats
        beats += 1
        if beats == 1:
            raise RuntimeError("transient db error")
        beat_event.set()

    monkeypatch.setattr(worker, "heartbeat_job", _hb)
    task = asyncio.create_task(worker._heartbeat_loop("j1"))
    await asyncio.wait_for(beat_event.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert beats >= 2

    # dispatch_job routes ingest, analyze, and rejects unknown
    monkeypatch.setattr(
        worker,
        "ingest_paper",
        lambda jid, worker_id=None, claimed=False: _ret({"ok": "ingest", "jid": jid}),
    )
    monkeypatch.setattr(
        worker,
        "run_analysis",
        lambda jid, worker_id=None, claimed=False: _ret({"ok": "analyze", "jid": jid}),
    )
    assert await worker.dispatch_job("1", "ingest") == {"ok": "ingest", "jid": "1"}
    assert await worker.dispatch_job("2", "analyze") == {"ok": "analyze", "jid": "2"}
    with pytest.raises(ValueError, match="Unknown job_type"):
        await worker.dispatch_job("3", "bogus")


@pytest.mark.asyncio
async def test_worker_ingest_paper_and_run_analysis_outcomes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(worker, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(worker, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(worker, "_heartbeat_loop", lambda _jid: asyncio.sleep(10))
    monkeypatch.setattr(worker, "_release_stage_vram", lambda: None)

    finished: list[tuple[str, str, str | None]] = []

    async def _finish(
        _db: Any, jid: str, status: str, error: str | None = None, **_kw: Any
    ) -> None:
        finished.append((jid, status, error))

    monkeypatch.setattr(worker, "finish_job", _finish)

    # Missing job
    monkeypatch.setattr(worker, "mark_job_running", lambda *_a: _ret(None))
    monkeypatch.setattr(worker, "get_job", lambda *_a: _ret(None))
    assert (await worker.ingest_paper("miss"))["status"] == "missing"
    assert (await worker.run_analysis("miss"))["status"] == "missing"

    # ingest_paper succeeded & failed
    chat_dir = tmp_path / "c1"
    chat_dir.mkdir()
    pdf_path = chat_dir / "a.pdf"
    pdf_path.write_bytes(b"%PDF-1.4")
    ingest_job = SimpleNamespace(
        chat_id="c1",
        paper_id="p1",
        payload={"file_path": str(pdf_path), "source_filename": "a.pdf", "file_hash": "h"},
    )
    monkeypatch.setattr(worker, "mark_job_running", lambda *_a: _ret(ingest_job))
    monkeypatch.setattr(worker, "ingest_pdf", lambda *_a, **_kw: _ret("p1"))
    assert (await worker.ingest_paper("j-ing-ok"))["status"] == "succeeded"

    monkeypatch.setattr(
        worker, "ingest_pdf", lambda *_a, **_kw: _raise_async(RuntimeError("bad pdf"))
    )
    assert (await worker.ingest_paper("j-ing-fail"))["status"] == "failed"

    # run_analysis succeeded, partial/failed, cancelled, exception
    ana_job = SimpleNamespace(
        chat_id="c1",
        payload={"paper_ids": ["p1"], "llm_id": "qwen3.5:4b", "resume": True, "force": False},
    )
    monkeypatch.setattr(worker, "mark_job_running", lambda *_a: _ret(ana_job))
    monkeypatch.setattr(
        worker,
        "run_full_analysis",
        lambda **_kw: _ret({"status": "completed", "succeeded": ["p1"], "errors": {}}),
    )
    assert (await worker.run_analysis("j-ana-ok"))["status"] == "succeeded"

    monkeypatch.setattr(
        worker,
        "run_full_analysis",
        lambda **_kw: _ret({"status": "partial", "succeeded": ["p1"], "errors": {"p2": "boom"}}),
    )
    assert (await worker.run_analysis("j-ana-partial"))["status"] == "partial"

    monkeypatch.setattr(
        worker,
        "run_full_analysis",
        lambda **_kw: _ret({"status": "failed", "succeeded": [], "errors": {"p1": "no chunks"}}),
    )
    assert (await worker.run_analysis("j-ana-fail"))["status"] == "failed"

    monkeypatch.setattr(
        worker,
        "run_full_analysis",
        lambda **_kw: _raise_async(worker.JobCancelledError("cancelled")),
    )
    assert (await worker.run_analysis("j-ana-cancel"))["status"] == "cancelled"

    monkeypatch.setattr(
        worker,
        "run_full_analysis",
        lambda **_kw: _raise_async(RuntimeError("crash")),
    )
    assert (await worker.run_analysis("j-ana-boom"))["status"] == "failed"

    assert ("j-ing-ok", "succeeded", None) in finished
    assert ("j-ing-fail", "failed", "bad pdf") in finished
    assert ("j-ana-ok", "succeeded", None) in finished
    assert ("j-ana-fail", "failed", "p1: no chunks") in finished
    assert ("j-ana-cancel", "cancelled", "Cancelled by user.") in finished
    assert ("j-ana-boom", "failed", "crash") in finished


@pytest.mark.asyncio
async def test_worker_recover_and_run_job_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(worker, "recover_stale_jobs", lambda *_a, **_kw: _ret(2))
    assert await worker.recover_orphaned_jobs() == 2

    stop = asyncio.Event()
    dispatched: list[tuple[str, str, bool]] = []
    poll_count = 0

    async def _claim(_db: Any, _wid: str) -> Any:
        nonlocal poll_count
        poll_count += 1
        if poll_count == 1:
            raise RuntimeError("db blip")
        if poll_count == 2:
            return SimpleNamespace(id="j1", job_type="ingest")
        stop.set()
        return None

    async def _dispatch(
        job_id: str, job_type: str, worker_id: str | None = None, *, claimed: bool = False
    ) -> dict[str, Any]:
        _ = worker_id
        dispatched.append((job_id, job_type, claimed))
        return {"status": "succeeded"}

    monkeypatch.setattr(worker, "claim_next_job", _claim)
    monkeypatch.setattr(worker, "dispatch_job", _dispatch)
    await worker.run_job_loop(stop, poll_interval=0.001, worker_id="test-host")
    assert dispatched == [("j1", "ingest", True)]


# ---------------------------------------------------------------------------
# knowledge_graph/store.py, queries.py, graph_evolution_tracker.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_neo4j_service_full_surface_and_health(monkeypatch: pytest.MonkeyPatch) -> None:
    assert sanitize_cypher_relation("evaluated-on") == "EVALUATED_ON"
    assert sanitize_cypher_relation("") == "RELATED_TO"
    assert validate_node_label("Paper") == "Paper"
    with pytest.raises(ValueError, match="Unsupported"):
        validate_node_label("Hacker")

    # Singleton driver lifecycle
    fake_drv = _FakeNeo4jDriver()
    monkeypatch.setattr(neo_mod._Neo4jDriver, "_instance", None)
    monkeypatch.setattr(neo_mod.GraphDatabase, "driver", lambda *_a, **_kw: fake_drv)
    assert neo_mod._Neo4jDriver.get() is fake_drv
    assert fake_drv.verified is True
    close_neo4j_driver()
    assert fake_drv.closed is True
    assert neo_mod._Neo4jDriver._instance is None

    # ServiceUnavailable & generic errors propagate from _run
    down_drv = _FakeNeo4jDriver(handler=lambda _q, _p: ServiceUnavailable("down"))
    down_neo = Neo4jService(driver=down_drv)
    assert down_neo.close() is None
    with pytest.raises(ServiceUnavailable):
        down_neo._run("RETURN 1")
    assert down_neo.health_check() is False
    assert down_neo.delete_chat_graph("c1") is False
    assert down_neo.delete_paper_graph("p1", chat_id="c1") is False
    assert down_neo.get_nodes_by_type("c1", "Model") == []
    assert down_neo.get_edges_by_type("c1", "USES", strict=False) == []
    with pytest.raises(ServiceUnavailable):
        down_neo.get_edges_by_type("c1", "USES", strict=True)

    # Writes: paper, entity (skips len<2), links (skips blank), triples (error continues), citations
    drv = _FakeNeo4jDriver()
    neo = Neo4jService(driver=drv)
    neo.create_paper_node("c1", "p1", "a.pdf")
    neo.create_entity_nodes("c1", "p1", {"models": ["X", "BERT"], "datasets": ["GLUE"]})
    neo.link_paper_entities("c1", "p1", {"models": ["", "BERT"], "datasets": ["", "GLUE"]})

    triples_seen = 0

    def _triple_handler(_q: str, p: dict[str, Any]) -> list[dict[str, Any]] | Exception:
        nonlocal triples_seen
        triples_seen += 1
        if p.get("subject") == "Bad":
            return RuntimeError("write error")
        return [{"cnt": 1}]

    triple_drv = _FakeNeo4jDriver(handler=_triple_handler)
    Neo4jService(driver=triple_drv).create_triples_batch(
        "c1",
        "p1",
        [
            {"subject": "", "relation": "USES", "object": "X"},
            {"subject": "Bad", "relation": "USES", "object": "Y"},
            {
                "subject": "BERT",
                "relation": "ACHIEVES",
                "object": "80 F1",
                "faithfulness_score": 0.9,
            },
        ],
    )
    assert triples_seen == 2

    # Citations: empty, skip blank, local match (cnt=1 & cnt=0), external (valid/invalid year)
    assert neo.create_citation_edges("c1", "p1", []) == 0
    cnt = neo.create_citation_edges(
        "c1",
        "p1",
        [
            {},
            {"title": "Local Hit", "linked_paper_id": "p2", "resolved": True},
            {"title": "Ext 1", "year": "2020", "doi": "10.1/x", "resolved": True},
            {"title": "Ext 2", "year": "not-a-year", "resolved": False},
        ],
    )
    assert cnt == 3

    # get_subgraph & get_subgraph_text
    assert neo.get_subgraph("c1", []) == []
    assert neo.get_subgraph_text("c1", []) == ""
    sub_neo = Neo4jService(
        driver=_FakeNeo4jDriver(
            rows=[{"source": "BERT", "relation": "EVALUATED_ON", "target": "GLUE"}]
        )
    )
    assert "bert evaluated on glue" in sub_neo.get_subgraph_text("c1", ["BERT"], depth=0).lower()

    # get_chat_graph: empty & full filtered with truncation
    empty_graph = Neo4jService(driver=_FakeNeo4jDriver(rows=[{"total": 0}])).get_chat_graph("c1")
    assert empty_graph["total_nodes"] == 0 and empty_graph["truncated"] is False

    def _graph_handler(q: str, _p: dict[str, Any]) -> list[dict[str, Any]]:
        if "RETURN count(n)" in q:
            return [{"total": 2}]
        if "elementId(n) AS id" in q:
            return [
                {
                    "id": "1",
                    "name": "BERT",
                    "labels": ["Model"],
                    "paper_id": "p1",
                    "filename": None,
                },
                {
                    "id": "2",
                    "name": "Odd",
                    "labels": ["Custom"],
                    "paper_id": None,
                    "filename": None,
                },
            ]
        if "RETURN count(r)" in q:
            return [{"total": 5}]
        return [
            {
                "source": "1",
                "target": "2",
                "relation": "USES",
                "paper_id": "p1",
                "confidence": None,
                "faithfulness_score": 0.75,
            }
        ]

    g = Neo4jService(driver=_FakeNeo4jDriver(handler=_graph_handler)).get_chat_graph(
        "c1", paper_id="p1", min_confidence=0.5, limit=1, include_citations=False
    )
    assert g["nodes"][1]["type"] == "Entity"
    assert g["edges"][0]["confidence"] == 1.0
    assert g["truncated"] is True

    # get_nodes_by_type, delete_chat_graph, delete_paper_graph (with & without chat_id), list_chat_ids
    assert Neo4jService(
        driver=_FakeNeo4jDriver(rows=[{"name": "BERT"}, {"name": ""}])
    ).get_nodes_by_type("c1", "Model") == ["BERT"]
    assert neo.get_nodes_by_type("c1", "BadLabel") == []
    assert neo.delete_chat_graph("c1") is True
    assert neo.delete_paper_graph("p1", chat_id="c1") is True
    with pytest.raises(ValueError, match="chat_id"):
        neo.delete_paper_graph("p1", chat_id="")
    with pytest.raises(ValueError, match="chat_id"):
        neo.delete_paper_graph("p1", chat_id=None)  # type: ignore[arg-type]
    assert Neo4jService(
        driver=_FakeNeo4jDriver(rows=[{"chat_id": "c1"}, {"chat_id": None}])
    ).list_chat_ids() == ["c1"]
    assert neo.health_check() is True

    # Async check_neo4j_health wrapper (True, False, exception)
    monkeypatch.setattr(neo_mod, "Neo4jService", lambda: neo)
    assert await check_neo4j_health() is True
    monkeypatch.setattr(neo_mod, "Neo4jService", lambda: down_neo)
    assert await check_neo4j_health() is False
    monkeypatch.setattr(
        neo_mod, "Neo4jService", lambda: (_ for _ in ()).throw(RuntimeError("boom"))
    )
    assert await check_neo4j_health() is False

    # close() error tolerance in _Neo4jDriver.close()
    class _CloseFailDriver(_FakeNeo4jDriver):
        def close(self) -> None:
            raise RuntimeError("close fail")

    monkeypatch.setattr(neo_mod._Neo4jDriver, "_instance", _CloseFailDriver())
    close_neo4j_driver()
    assert neo_mod._Neo4jDriver._instance is None


@pytest.mark.asyncio
async def test_neo4j_build_paper_graph_wrapper() -> None:
    drv = _FakeNeo4jDriver()
    neo = Neo4jService(driver=drv)
    await neo.build_paper_graph("c1", "p1", "a.pdf", {"models": ["BERT"]}, [])
    assert not any("EVALUATED_ON" in q for q, _ in drv.log)
    await neo.build_paper_graph(
        "c1",
        "p1",
        "a.pdf",
        {"models": ["BERT"], "datasets": ["GLUE"]},
        [{"subject": "BERT", "relation": "EVALUATED_ON", "object": "GLUE"}],
        references=[{"title": "Ref"}],
    )
    assert any("EVALUATED_ON" in q for q, _ in drv.log)
    assert neo.delete_paper_graph("p1", chat_id="c1") is True
    assert neo.delete_chat_graph("c1") is True


@pytest.mark.asyncio
async def test_evolution_tracker_record_error_abort_and_velocity_trends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _gap_key({"description": "  Missing Eval  "}) == "prose:missing eval"
    assert _gap_key({"source": "BERT", "relation": "USES", "target": "LoRA"}) == (
        "edge:bert|USES|lora"
    )

    # _count_graph_sync delegates to Neo4jService.count_entity_graph
    monkeypatch.setattr(
        evo_mod,
        "Neo4jService",
        lambda: SimpleNamespace(count_entity_graph=lambda _cid, prefix_paper_ids=None: (6, 9)),
    )
    assert _count_graph_sync("c1") == (6, 9)

    tracker = GraphEvolutionTracker()
    saved: list[dict[str, Any]] = []

    async def _save_snap(**kw: Any) -> None:
        saved.append(kw)

    monkeypatch.setattr("src.paperloom.database.repos.snapshots.save_snapshot", _save_snap)

    # First snapshot
    monkeypatch.setattr(evo_mod, "_count_graph_sync", lambda _cid, _prefix=None: (4, 3))
    monkeypatch.setattr(
        "src.paperloom.database.repos.snapshots.get_chat_snapshots",
        lambda _db, _cid: _ret([]),
    )
    res1 = await tracker.record_snapshot(
        _FakeAsyncSession(),
        "c1",
        "p1",
        paper_year=2021,
        research_gaps=[
            {"source": "A", "relation": "USES", "target": "B", "novelty_score": 7.0},
            {"source": "a", "relation": "uses", "target": "b"},
            "Prose Gap",
        ],
    )
    assert res1["snapshot_order"] == 1
    assert res1["gap_count"] == 1  # structured edge gap tracked separately from prose gap
    assert res1["closure_rate"] == 0.0
    assert len(saved[-1]["gaps_detail"]) == 2

    # Second snapshot with monotonic order after deletion (prev order=3 -> next=4)
    prev = SimpleNamespace(
        paper_id="p0",
        snapshot_order=3,
        node_count=4,
        edge_count=3,
        gap_count=2,
        gap_keys=["edge:a|USES|b", "edge:c|BEATS|d"],
    )
    monkeypatch.setattr(evo_mod, "_count_graph_sync", lambda _cid, _prefix=None: (10, 8))
    monkeypatch.setattr(
        "src.paperloom.database.repos.snapshots.get_chat_snapshots",
        lambda _db, _cid: _ret([prev]),
    )
    res2 = await tracker.record_snapshot(
        _FakeAsyncSession(),
        "c1",
        "p2",
        paper_year=2023,
        research_gaps=[
            {"source": "A", "relation": "USES", "target": "B"},
            {"source": "E", "relation": "USES", "target": "F"},
        ],
    )
    assert res2["snapshot_order"] == 4
    assert res2["gaps_closed"] == 1
    assert res2["gaps_opened"] == 1
    assert res2["closure_rate"] == 0.5
    assert res2["velocity"] == 0.5

    # Neo4j failure MUST abort (raise) instead of saving bogus (0, 0) snapshot
    saved_before = len(saved)

    def _boom_count(_cid: str, _prefix: list[str] | None = None) -> tuple[int, int]:
        raise ServiceUnavailable("neo4j offline")

    monkeypatch.setattr(evo_mod, "_count_graph_sync", _boom_count)
    with pytest.raises(ServiceUnavailable):
        await tracker.record_snapshot(_FakeAsyncSession(), "c1", "p3", research_gaps=[])
    assert len(saved) == saved_before

    # Velocity stats: empty, insufficient_data, increasing, decreasing, stable
    assert GraphEvolutionTracker.get_velocity_stats([])["trend"] == "insufficient_data"

    def _snaps(rates: list[float]) -> list[Any]:
        return [
            SimpleNamespace(
                snapshot_order=i + 1,
                closure_rate=r,
                gaps_closed=1,
                gaps_opened=1,
            )
            for i, r in enumerate(rates)
        ]

    assert GraphEvolutionTracker.get_velocity_stats(_snaps([0.1, 0.2, 0.8, 0.9]))["trend"] == (
        "increasing"
    )
    assert GraphEvolutionTracker.get_velocity_stats(_snaps([0.9, 0.8, 0.2, 0.1]))["trend"] == (
        "decreasing"
    )
    assert GraphEvolutionTracker.get_velocity_stats(_snaps([0.5, 0.5, 0.5, 0.5]))["trend"] == (
        "stable"
    )
    assert GraphEvolutionTracker.get_velocity_stats(_snaps([0.2, 0.4]))["trend"] == (
        "insufficient_data"
    )

    # get_evolution_curve & get_persistent_gaps edge cases
    curve_snaps = [
        SimpleNamespace(
            snapshot_order=1,
            paper_id="p1",
            paper_year=2021,
            paper_label="",
            node_count=4,
            edge_count=3,
            gap_count=2,
            node_delta=4,
            edge_delta=3,
            gaps_closed=0,
            gaps_opened=2,
            closure_rate=0.0,
            velocity=0.0,
            gaps_detail=[
                {"key": "", "text": "skip"},
                {
                    "key": "k1",
                    "text": "Gap One",
                    "evidence_score": 0.6,
                    "novelty": 7.0,
                    "paper_id": "p1",
                },
                {"key": "k1", "text": "Dup in same snap", "evidence_score": 0.9, "novelty": 9.0},
                {"key": "k2", "text": "Single", "evidence_score": "bad", "novelty": None},
            ],
        ),
        SimpleNamespace(
            snapshot_order=2,
            paper_id="p2",
            paper_year=None,
            paper_label="Stored B",
            node_count=6,
            edge_count=5,
            gap_count=1,
            node_delta=2,
            edge_delta=2,
            gaps_closed=1,
            gaps_opened=0,
            closure_rate=0.5,
            velocity=0.5,
            gaps_detail=[
                {
                    "key": "k1",
                    "text": "Gap One",
                    "evidence_score": 0.8,
                    "novelty": 9.0,
                    "paper_id": "p2",
                },
                {"key": "k1", "text": "Gap One again", "paper_id": "p1"},
            ],
        ),
    ]
    curve = GraphEvolutionTracker.get_evolution_curve(curve_snaps, paper_names={"p1": "Alpha"})
    assert curve[0]["paper_label"] == "Alpha"
    assert curve[1]["paper_label"] == "Stored B" and curve[1]["year"] == 0

    persistent = GraphEvolutionTracker.get_persistent_gaps(
        curve_snaps, min_appearances=2, paper_names={"p1": "Alpha", "p2": "Beta"}
    )
    assert len(persistent) == 1
    assert persistent[0]["appearances"] == 2
    assert persistent[0]["evidence_score"] == 0.7
    assert persistent[0]["novelty_score"] == 8.0
    assert persistent[0]["supporting_papers"] == ["Alpha", "Beta"]


# ---------------------------------------------------------------------------
# infra/ollama_client.py
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_ollama_client_chat_retries_errors_and_health(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _decode_first_json('preamble {"a": 1} trailing') == {"a": 1}
    assert _decode_first_json("prefix [1, 2]") == [1, 2]
    with pytest.raises(ValueError, match="Empty"):
        _decode_first_json("")
    with pytest.raises(ValueError, match="No valid JSON"):
        _decode_first_json("plain text only")

    assert _figure_priority("System architecture and ablation plot") == 3
    assert _is_high_value_figure(SimpleNamespace(width=1000, height=150)) is False
    assert _is_high_value_figure(SimpleNamespace(width=0, height=0)) is True

    monkeypatch.setattr(ollama_mod.asyncio, "sleep", lambda _s: _ret(None))
    client = OllamaClient()
    attempts = 0

    def _handler(req: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(req.content.decode("utf-8"))
        if req.url.path == "/api/chat":
            if attempts == 1:
                return httpx.Response(503, text="busy")
            if body.get("format") == "json":
                return httpx.Response(
                    200,
                    json={
                        "message": {"content": '{"ok": true}'},
                        "prompt_eval_count": 3,
                        "eval_count": 2,
                    },
                )
            if attempts == 3:
                return httpx.Response(400, text="bad request")
            if attempts == 4:
                raise httpx.ConnectError("refused")
            return httpx.Response(
                200, json={"message": {"content": "hello"}, "prompt_eval_count": 1, "eval_count": 1}
            )
        return httpx.Response(404)

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    try:
        # 503 retry -> 200 with json_mode=True
        msg = await client.chat("hi", json_mode=True)
        assert msg.content == '{"ok": true}'
        assert attempts == 2

        # Non-retryable 400 raises immediately
        with pytest.raises(RuntimeError, match="HTTP 400"):
            await client.chat("bad")

        # Transient ConnectError retries -> succeeds
        msg2 = await client.chat([{"role": "user", "content": "retry"}])
        assert msg2.content == "hello"

        # Exhausted transient errors raise RuntimeError
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ReadTimeout("to")))
        )
        with pytest.raises(RuntimeError, match="Ollama timed out"):
            await client.chat("timeout")

        # Stream HTTP non-200 raises RuntimeError
        client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _r: httpx.Response(500, text="err"))
        )
        with pytest.raises(RuntimeError, match="Ollama stream HTTP 500"):
            _ = [m async for m in client.stream_chat("hi")]
    finally:
        await client.aclose()

    # check_health & check_models reuse pooled client (F-19)
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200))
    )
    pooled_ref = client._client
    assert await client.check_health() is True
    assert client._client is pooled_ref
    await client.aclose()

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500))
    )
    assert await client.check_health() is False
    await client.aclose()

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")))
    )
    assert await client.check_health() is False
    await client.aclose()

    # check_models: all present, missing model warning, 500, exception
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(
                200,
                json={"models": [{"name": "qwen3.5:4b"}, {"name": "embeddinggemma-2:740m"}]},
            )
        )
    )
    res_ok = await client.check_models()
    assert res_ok["reachable"] is True and res_ok["missing_models"] == []
    await client.aclose()

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"models": [{"name": "qwen3.5:4b"}]})
        )
    )
    res_miss = await client.check_models()
    assert res_miss["reachable"] is True
    assert res_miss["missing_models"] == ["embeddinggemma-2:740m"]
    assert "ollama pull embeddinggemma-2:740m" in str(res_miss["warning"])
    await client.aclose()

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500))
    )
    assert (await client.check_models())["reachable"] is False
    await client.aclose()

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: (_ for _ in ()).throw(httpx.ConnectError("down")))
    )
    assert (await client.check_models())["reachable"] is False
    await client.aclose()


@pytest.mark.asyncio
async def test_ollama_stream_chat_yields_ndjson_tokens() -> None:
    client = OllamaClient()
    lines = [
        json.dumps({"message": {"content": "Hello "}, "done": False}),
        json.dumps({"message": {"content": "world."}, "done": False}),
        json.dumps(
            {"message": {"content": ""}, "done": True, "prompt_eval_count": 2, "eval_count": 2}
        ),
    ]
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, text="\n".join(lines) + "\n"))
    )
    try:
        tokens = [m.content async for m in client.stream_chat("hi")]
        assert tokens == ["Hello ", "world."]
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_ollama_structured_embed_and_vlm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ollama_mod.asyncio, "sleep", lambda _s: _ret(None))
    client = OllamaClient()

    # structured_chat: repair failure raises ValueError
    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _r: httpx.Response(200, json={"message": {"content": "not json"}})
        )
    )
    with pytest.raises(ValueError, match="TripleListOutput validation failed"):
        await client.structured_chat("x", TripleListOutput, max_repairs=1)

    # embed_batch: empty returns [], count mismatch & short dim raise, retry succeeds
    assert await client.embed_batch([]) == []

    monkeypatch.setattr(settings, "EMBEDDING_DIM", 4)
    embed_calls = 0

    def _embed_short(_r: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_embed_short))
    with pytest.raises(RuntimeError, match="Embedding dim 2 < expected 4"):
        await client.embed_batch(["hello"])

    client._client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"embeddings": []}))
    )
    with pytest.raises(RuntimeError, match="returned 0 vectors"):
        await client.embed_batch(["hello"])

    def _embed_retry(_r: httpx.Request) -> httpx.Response:
        nonlocal embed_calls
        embed_calls += 1
        if embed_calls == 1:
            return httpx.Response(503, text="loading")
        return httpx.Response(
            200, json={"embeddings": [[3.0, 4.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]}
        )

    client._client = httpx.AsyncClient(transport=httpx.MockTransport(_embed_retry))
    vecs = await client.embed_batch(["a", "b"], batch_size=2)
    assert math.isclose(vecs[0][0], 0.6, rel_tol=1e-5)
    assert math.isclose(vecs[0][1], 0.8, rel_tol=1e-5)
    assert vecs[1] == [0.0, 0.0, 0.0, 0.0]
    assert embed_calls == 2
    await client.aclose()

    # describe_figure & describe_figures_sequential: disabled, cache hit, logo skip, error
    fresh_cache: dict[str, str] = {}
    monkeypatch.setattr(ollama_mod, "_vlm_cache", fresh_cache)
    monkeypatch.setattr(settings, "ENABLE_FIGURE_VLM", False)
    assert await client.describe_figure(b"img") == ""
    assert await client.describe_figures_sequential([SimpleNamespace(image_bytes=b"img")]) == 0

    monkeypatch.setattr(settings, "ENABLE_FIGURE_VLM", True)
    chat_calls = 0

    async def _vlm_chat(prompt: Any, **_kw: Any) -> ChatMessage:
        nonlocal chat_calls
        chat_calls += 1
        if isinstance(prompt, list) and "boom" in prompt[0]["content"]:
            raise RuntimeError("vlm error")
        return ChatMessage(content="Architecture diagram.")

    monkeypatch.setattr(client, "chat", _vlm_chat)
    assert await client.describe_figure(b"same-img", caption="Overview") == "Architecture diagram."
    assert await client.describe_figure(b"same-img", caption="Overview") == "Architecture diagram."
    assert chat_calls == 1

    # Cache eviction at >= 512 entries
    full_cache = {f"k{i}": f"v{i}" for i in range(512)}
    monkeypatch.setattr(ollama_mod, "_vlm_cache", full_cache)
    assert await client.describe_figure(b"evict-trigger") == "Architecture diagram."
    assert len(full_cache) == 512
    assert "k0" not in full_cache

    # _get_client creates and reuses client cleanly
    fresh_client = OllamaClient()
    c1 = await fresh_client._get_client()
    c2 = await fresh_client._get_client()
    assert c1 is c2
    await fresh_client.aclose()

    figs = [
        SimpleNamespace(width=50, height=50, image_bytes=b"logo", ocr_text="", caption="Logo"),
        SimpleNamespace(width=600, height=400, image_bytes=b"done", ocr_text="kept", caption=""),
        SimpleNamespace(width=600, height=400, image_bytes=b"bad", ocr_text="", caption="boom"),
        SimpleNamespace(
            width=600, height=400, image_bytes=b"good", ocr_text="", caption="Ablation results"
        ),
    ]
    described = await client.describe_figures_sequential(figs, max_figures=2)
    assert described == 1
    assert figs[0].ocr_text == ""
    assert figs[1].ocr_text == "kept"
    assert figs[3].ocr_text == "Architecture diagram."


# ---------------------------------------------------------------------------
# infra/resources.py
# ---------------------------------------------------------------------------


def test_priority_semaphore_ordering_and_reentrancy() -> None:
    sem = PriorityGPUSemaphore(max_concurrent=1)

    with (
        sem.slot(Priority.ANALYSIS),
        pytest.raises(RuntimeError, match="Re-entrant"),
        sem.slot(Priority.QA),
    ):
        pass

    order: list[str] = []
    release_gate = threading.Event()
    holder_acquired = threading.Event()

    def _holder() -> None:
        with sem.slot(Priority.INGEST):
            holder_acquired.set()
            release_gate.wait(timeout=2.0)

    def _waiter(label: str, prio: Priority) -> None:
        with sem.slot(prio):
            order.append(label)

    t_hold = threading.Thread(target=_holder)
    t_hold.start()
    assert holder_acquired.wait(timeout=2.0)
    t_low = threading.Thread(target=_waiter, args=("analysis", Priority.ANALYSIS))
    t_high = threading.Thread(target=_waiter, args=("qa", Priority.QA))
    t_low.start()
    time.sleep(0.05)
    t_high.start()
    time.sleep(0.05)
    release_gate.set()
    for t in (t_hold, t_low, t_high):
        t.join(timeout=2.0)
    assert order == ["qa", "analysis"]


@pytest.mark.asyncio
async def test_priority_semaphore_async_slot() -> None:
    sem = PriorityGPUSemaphore(max_concurrent=1)
    async with sem.async_slot(Priority.QA):
        pass
    coord = ResourceCoordinator(budget_gb=3.0)
    async with coord.ollama_slot(priority=Priority.QA):
        pass


def test_gpu_helpers_and_resource_coordinator(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "FORCE_CPU", False)
    torch_stub = _make_torch_stub(available=True)
    monkeypatch.setattr(gpu_utils_mod, "_torch_module", lambda: torch_stub)
    assert cuda_available() is True
    assert resolve_device(prefer_gpu=True) == "cuda"
    assert resolve_device(prefer_gpu=False) == "cpu"

    info = get_gpu_memory_info()
    assert info["cuda_enabled"] is True and info["free_mb"] == 2048.0
    clear_cuda_cache()

    # mem_get_info error & CPU fallback reporting
    err_torch = _make_torch_stub(
        available=True, mem_info=RuntimeError("nvml err"), empty_cache_exc=RuntimeError("busy")
    )
    monkeypatch.setattr(gpu_utils_mod, "_torch_module", lambda: err_torch)
    assert get_gpu_memory_info()["device"] == "cuda"
    clear_cuda_cache()

    monkeypatch.setattr(gpu_utils_mod, "_torch_module", lambda: _make_torch_stub(available=False))
    assert get_gpu_memory_info()["device"] == "cpu"

    monkeypatch.setattr(gpu_utils_mod, "_torch_module", lambda: torch_stub)
    assert _is_cuda_oom(torch_stub.cuda.OutOfMemoryError("oom")) is True
    assert _is_cuda_oom(RuntimeError("cublas_status_alloc_failed")) is True

    # sort_by_length_batches & restore_order
    assert sort_by_length_batches([], 2) == ([], [])
    idx, batches = sort_by_length_batches(["ccc", "a", "bb"], 2)
    assert idx == [1, 2, 0] and batches == [["a", "bb"], ["ccc"]]
    assert restore_order(idx, ["a", "bb", "ccc"]) == ["ccc", "a", "bb"]
    with pytest.raises(ValueError, match="length mismatch"):
        restore_order([0, 1], ["only"])

    # run_with_oom_retry: empty, non-OOM re-raise, halve->CPU fallback, CPU OOM re-raise
    assert run_with_oom_retry(lambda b, _d: b, [], batch_size=4) == []
    with pytest.raises(ValueError, match="bad input"):
        run_with_oom_retry(lambda _b, _d: (_ for _ in ()).throw(ValueError("bad input")), ["a"], 2)

    fallback_called = False

    def _on_fb() -> None:
        nonlocal fallback_called
        fallback_called = True

    def _oom_on_cuda(batch: list[str], dev: str) -> list[str]:
        if dev == "cuda":
            raise RuntimeError("CUDA out of memory")
        return [x.upper() for x in batch]

    assert run_with_oom_retry(
        _oom_on_cuda, ["a", "b", "c", "d"], batch_size=4, device="cuda", on_cpu_fallback=_on_fb
    ) == ["A", "B", "C", "D"]
    assert fallback_called is True

    with pytest.raises(RuntimeError, match="CUDA out of memory"):
        run_with_oom_retry(
            lambda _b, _d: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")),
            ["a"],
            batch_size=1,
            device="cpu",
        )

    # ResourceCoordinator lifecycle: low VRAM -> CPU, acquire/release, resident, status
    monkeypatch.setattr(
        gpu_utils_mod,
        "_torch_module",
        lambda: _make_torch_stub(available=True, mem_info=(100 * 1024**2, 4 * 1024**3)),
    )
    coord = ResourceCoordinator(budget_gb=3.0)
    with pytest.raises(KeyError, match="not registered"):
        coord.get("missing")

    unloaded: list[str] = []

    class _FakeModel:
        def __init__(self, dev: str) -> None:
            self.dev = dev

        def to(self, dev: str) -> None:
            unloaded.append(dev)

    coord.register("stage_m", loader=_FakeModel, approx_gb=1.0, policy="stage")
    coord.register("stage_m", loader=_FakeModel, approx_gb=0.8, policy="stage")  # updates unloaded
    with coord.acquire("stage_m", priority=Priority.ANALYSIS) as mdl:
        assert mdl.dev == "cpu"  # insufficient VRAM forces CPU
        coord.set_device("stage_m", "cpu")
        assert coord.status()["models"]["stage_m"]["in_use"] == 1
        coord.release("stage_m", force=False)  # skipped while in_use > 0
        assert coord.status()["models"]["stage_m"]["loaded"] is True
    assert unloaded == ["cpu"]
    assert coord.status()["models"]["stage_m"]["loaded"] is False

    # Resident model stays loaded until force=True; re-register keeps loaded instance
    coord.register(
        "res_m",
        loader=lambda d: {"d": d},
        approx_gb=0.1,
        policy="resident",
        unloader=lambda _obj: (_ for _ in ()).throw(RuntimeError("unload warn")),
    )
    with coord.acquire("res_m") as obj:
        coord.register("res_m", loader=lambda _d: {"other": True})
        assert coord.get("res_m") is obj
    assert coord.status()["models"]["res_m"]["loaded"] is True
    coord.release("res_m", force=False)
    assert coord.status()["models"]["res_m"]["loaded"] is True
    coord.release("res_m", force=True)
    assert coord.status()["models"]["res_m"]["loaded"] is False

    # FORCE_CPU=True forces CPU device; sufficient free VRAM chooses CUDA
    monkeypatch.setattr(settings, "FORCE_CPU", True)
    assert cuda_available() is False
    assert resolve_device(prefer_gpu=True) == "cpu"
    monkeypatch.setattr(settings, "FORCE_CPU", False)
    monkeypatch.setattr(gpu_utils_mod, "_torch_module", lambda: _make_torch_stub(available=True))
    coord.register("gpu_m", loader=lambda d: {"d": d}, approx_gb=0.5, policy="stage")
    assert coord.get("gpu_m", prefer_gpu=True) == {"d": "cuda"}
    coord.release("gpu_m", force=True)


@pytest.mark.asyncio
async def test_track_b_hardening_helpers_and_regressions(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import logging

    from src.paperloom.domain.prompts import PROMPT_VERSIONS
    from src.paperloom.domain.schemas import SummaryPatch, SummaryPatchOutput
    from src.paperloom.utils import logger as logger_mod
    from src.paperloom.utils.math_utils import cosine_similarity, normalize_embeddings
    from src.paperloom.utils.text_utils import decode_first_json, parse_llm_json

    # math_utils
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert cosine_similarity([], [1.0]) == 0.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    assert math.isclose(cosine_similarity([3.0, 4.0], [6.0, 8.0]), 1.0)
    vecs = normalize_embeddings([[3.0, 4.0, 99.0]], 1, 2, "m")
    assert math.isclose(vecs[0][0], 0.6) and math.isclose(vecs[0][1], 0.8)
    with pytest.raises(ValueError, match="returned 0 vectors"):
        normalize_embeddings([], 1, 2, "m")
    with pytest.raises(ValueError, match="Embedding dim 1 < expected 2"):
        normalize_embeddings([[1.0]], 1, 2, "m")

    # decode_first_json / parse_llm_json
    assert decode_first_json("x [1, 2]", allow_array=True) == [1, 2]
    with pytest.raises(ValueError, match="No JSON object"):
        parse_llm_json("[1, 2]")
    with pytest.raises(ValueError, match="No valid JSON"):
        decode_first_json("no json here", allow_array=True)

    # logger warns on OSError instead of silent pass
    monkeypatch.setenv("LOG_TO_FILE", "1")
    monkeypatch.setattr(logger_mod, "_configured", False)
    monkeypatch.setattr(
        logger_mod.os, "makedirs", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("ro"))
    )
    with caplog.at_level(logging.WARNING):
        logger_mod.configure_logging()
    assert any("File logging disabled" in r.message for r in caplog.records)

    # paper_summary_text fallback (F-12)
    p_fallback = SimpleNamespace(
        filename="f.pdf",
        paper_year=2023,
        entities={},
        refined_summary="",
        summaries={"comprehensive": "Fallback comp summary."},
        research_gaps=[],
    )
    assert stages_common.paper_summary_text(p_fallback) == "Fallback comp summary."
    captured: list[str] = []

    async def _cap_struct(prompt: str, schema: Any, **_kw: Any) -> tuple[Any, dict[str, Any]]:
        captured.append(prompt)
        if schema is ThemesOutput:
            return ThemesOutput(themes=["T1"]), {"attempts": 1}
        return LiteratureReviewOutput(review_text="Rev"), {"attempts": 1}

    monkeypatch.setattr(stages.ollama_client, "structured_chat", _cap_struct)
    await stages.generate_literature_review([p_fallback])
    assert any("Fallback comp summary." in p for p in captured)

    # critic anchored patch: boundary + ambiguous skip + full sentence
    patched, n = stages_critic._apply_surgical_patches(
        "BERT achieves 90 F1. SciBERT achieves 92 F1.",
        SummaryPatchOutput(patches=[SummaryPatch(old="BERT", new="RoBERTa")]),
    )
    assert n == 1 and "RoBERTa achieves 90 F1." in patched and "SciBERT" in patched
    ambig, n_ambig = stages_critic._apply_surgical_patches(
        "Dup phrase here. Dup phrase here.",
        SummaryPatchOutput(patches=[SummaryPatch(old="Dup phrase", new="X")]),
    )
    assert n_ambig == 0 and ambig == "Dup phrase here. Dup phrase here."

    # Per-stage fingerprinting isolation (F-13)
    fp_ent_a = stage_helpers.compute_fingerprint(
        ["p1"], "qwen3.5:4b", stage_name="entity_extraction", file_hash="h1"
    )
    fp_sum_a = stage_helpers.compute_fingerprint(
        ["p1"], "qwen3.5:4b", stage_name="summarization", file_hash="h1"
    )
    fp_tf_a = stage_helpers.compute_fingerprint(
        ["p1"], "qwen3.5:4b", stage_name="triple_filter", file_hash="h1"
    )
    monkeypatch.setitem(PROMPT_VERSIONS, "summary", "summary_changed")
    assert (
        stage_helpers.compute_fingerprint(
            ["p1"], "qwen3.5:4b", stage_name="entity_extraction", file_hash="h1"
        )
        == fp_ent_a
    )
    assert (
        stage_helpers.compute_fingerprint(
            ["p1"], "qwen3.5:4b", stage_name="summarization", file_hash="h1"
        )
        != fp_sum_a
    )
    monkeypatch.setattr(settings, "VERIFIER_TRIPLE_THRESHOLD", 0.99)
    assert (
        stage_helpers.compute_fingerprint(
            ["p1"], "qwen3.5:4b", stage_name="triple_filter", file_hash="h1"
        )
        != fp_tf_a
    )
    assert (
        stage_helpers.compute_fingerprint(
            ["p1"], "qwen3.5:4b", stage_name="entity_extraction", file_hash="h2"
        )
        != fp_ent_a
    )

    # get_completed_stage_keys_for_fps matches exact (paper_id, stage, fp) tuples
    pid_u = uuid.uuid4()
    cid_u = str(uuid.uuid4())

    class _FPDB:
        async def execute(self, _stmt: Any) -> Any:
            return SimpleNamespace(
                all=lambda: [(pid_u, "summarization", "fp_ok"), (None, "comparison", "fp_wrong")]
            )

    matched = await stage_helpers.get_completed_stage_keys_for_fps(
        _FPDB(),  # type: ignore[arg-type]
        cid_u,
        {(str(pid_u), "summarization"): "fp_ok", (None, "comparison"): "fp_expected"},
    )
    assert matched == {(str(pid_u), "summarization")}
    assert await stage_helpers.get_completed_stage_keys_for_fps(_FPDB(), cid_u, {}) == set()  # type: ignore[arg-type]

    # fetch_paper_chunks_sync warns on 5000-doc cap
    caplog.clear()
    monkeypatch.setattr(
        stage_helpers,
        "scroll_chunks",
        lambda *_a, **_kw: [Document(page_content="x", metadata={}) for _ in range(5000)],
    )
    with caplog.at_level(logging.WARNING):
        stage_helpers.fetch_paper_chunks_sync("c1", "p1")
    assert any("5000-chunk scroll cap" in r.message for r in caplog.records)

    # reload_comparison & reload_cross_paper_gaps
    monkeypatch.setattr(stage_helpers, "AsyncSessionLocal", _FakeAsyncSession)
    monkeypatch.setattr(
        stage_helpers,
        "get_comparison",
        lambda _db, _cid: _ret(
            SimpleNamespace(
                comparison_table={"headers": ["P"], "rows": []},
                ranking=["p1"],
                evolution_trends="up",
                positioning="top",
            )
        ),
    )
    monkeypatch.setattr(
        stage_helpers,
        "get_literature_review",
        lambda _db, _cid: _ret(
            SimpleNamespace(
                cross_paper_gaps=[{"gap": "cg1"}],
                cross_paper_novelty=7.2,
                field_insight="insight",
            )
        ),
    )
    assert (await stage_helpers.reload_comparison("c1"))["ranking"] == ["p1"]
    assert (await stage_helpers.reload_cross_paper_gaps("c1"))["cross_paper_gaps"] == [
        {"gap": "cg1"}
    ]
    monkeypatch.setattr(stage_helpers, "get_comparison", lambda _db, _cid: _ret(None))
    monkeypatch.setattr(stage_helpers, "get_literature_review", lambda _db, _cid: _ret(None))
    assert await stage_helpers.reload_comparison("c1") == {}
    assert await stage_helpers.reload_cross_paper_gaps("c1") == {}

    # paper_analysis skips triple_filter (no empty cache write) when triple_extraction failed
    monkeypatch.setattr(paper_analysis, "AsyncSessionLocal", _FakeAsyncSession)
    pa_row = SimpleNamespace(id=pid_u, filename="a.pdf", file_hash="fh1")
    monkeypatch.setattr(paper_analysis, "get_paper_analysis", lambda *_a, **_kw: _ret(pa_row))
    monkeypatch.setattr(paper_analysis, "get_paper_tables", lambda *_a, **_kw: _ret([]))
    monkeypatch.setattr(paper_analysis, "get_chat_analyses", lambda *_a, **_kw: _ret([pa_row]))
    monkeypatch.setattr(paper_analysis, "get_paper_references", lambda *_a, **_kw: _ret([]))
    monkeypatch.setattr(
        paper_analysis,
        "get_chat_entity_aliases",
        lambda *_a, **_kw: _ret([SimpleNamespace(alias_name="bert", canonical_name="BERT")]),
    )
    monkeypatch.setattr(paper_analysis, "update_paper_analysis", lambda *_a, **_kw: _ret(None))
    monkeypatch.setattr(
        paper_analysis,
        "fetch_paper_chunks_sync",
        lambda *_a: ({"abstract": "ok"}, [{"text": "chunk", "page": 1}]),
    )
    monkeypatch.setattr(
        paper_analysis, "extract_entities", lambda *_a, **_kw: _ret({"models": ["bert"]})
    )
    monkeypatch.setattr(paper_analysis, "extract_paper_year", lambda *_a: 2023)
    monkeypatch.setattr(paper_analysis, "save_entity_aliases", lambda *_a, **_kw: _ret(1))
    monkeypatch.setattr(
        paper_analysis, "summarize_paper", lambda *_a, **_kw: _ret({"comprehensive": "sum"})
    )
    monkeypatch.setattr(
        paper_analysis, "critique_and_refine", lambda *_a, **_kw: _ret({"refined_summary": "ref"})
    )
    monkeypatch.setattr(
        paper_analysis,
        "extract_triples",
        lambda *_a, **_kw: _raise_async(RuntimeError("llm fail")),
    )
    filter_called = False

    def _fail_filter(*_a: Any, **_kw: Any) -> list[dict[str, Any]]:
        nonlocal filter_called
        filter_called = True
        return []

    monkeypatch.setattr(paper_analysis, "filter_triples", _fail_filter)
    monkeypatch.setattr(
        paper_analysis,
        "Neo4jService",
        lambda: SimpleNamespace(build_paper_graph=lambda **_kw: _ret(None)),
    )
    monkeypatch.setattr(
        paper_analysis,
        "detect_paper_gaps",
        lambda *_a, **_kw: _ret(
            {
                "missing_edges": [],
                "research_gaps": [],
                "future_directions": [],
                "novelty_score": 0.0,
            }
        ),
    )
    res_pa = await paper_analysis.analyze_single_paper(
        chat_id=cid_u,
        paper_id=str(pid_u),
        model="qwen3.5:4b",
        job_id=None,
        completed=set(),
        force=True,
        chat_paper_meta=[],
    )
    assert filter_called is False
    assert "triple_extraction" in res_pa["failed_stages"]
    assert res_pa["entities"]["models"] == ["BERT"]
