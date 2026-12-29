"""Unit tests for plain-async pipeline stages, ingest rollback, analysis_runner, and worker recovery."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.research_intelligence_system import worker
from src.research_intelligence_system.domain.schemas import (
    ComparisonOutput,
    CriticEvaluation,
    ExtractedEntities,
    GapInterpretationOutput,
    KnowledgeTriple,
    ResearchGapItem,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import ChatMessage
from src.research_intelligence_system.pipeline import analysis_runner, ingest, stages
from src.research_intelligence_system.rag import verifier
from tests.fakes import FakeCrossEncoder, FakeRedis


def test_cross_paper_candidates_h16_set_ownership():
    # H-16: same model in two papers must NOT overwrite ownership of paper_1
    papers = [
        {
            "id": "p1",
            "filename": "paper1.pdf",
            "entities": {"models": ["BERT"], "datasets": ["GLUE"]},
        },
        {
            "id": "p2",
            "filename": "paper2.pdf",
            "entities": {"models": ["BERT"], "datasets": ["SQuAD"]},
        },
    ]
    cands = stages.find_cross_paper_candidates(papers)
    assert isinstance(cands, list)
    # BERT is present in both papers and GLUE is only in p1, SQuAD only in p2 -> no bogus duplicate self-gap
    assert all(c["paper_1"] != c["paper_2"] for c in cands)


@pytest.mark.asyncio
async def test_pipeline_stages_no_recursion_and_re_scores(monkeypatch):
    async def _fake_chat(prompt: str, **_kw) -> ChatMessage:
        return ChatMessage(
            content="SparseSciBERT achieves 74.2 F1 on SciFact using sliding attention."
        )

    async def _fake_struct(prompt: str, schema, **_kw):
        if schema is ExtractedEntities:
            return ExtractedEntities(
                models=["SparseSciBERT"], datasets=["SciFact"], metrics=["F1"], year="2024"
            ), {"attempts": 1, "repaired": False}
        if schema is CriticEvaluation:
            return CriticEvaluation(
                quality_score=5.0,
                is_complete=False,
                missing_entities=["PubMedQA"],
                feedback="Add details",
            ), {"attempts": 1, "repaired": False}
        if schema is TripleListOutput:
            return TripleListOutput(
                triples=[
                    KnowledgeTriple(
                        subject="SparseSciBERT", relation="ACHIEVES", object="74.2 F1 on SciFact"
                    )
                ]
            ), {"attempts": 1, "repaired": False}
        if schema is GapInterpretationOutput:
            return GapInterpretationOutput(
                research_gaps=[ResearchGapItem(gap="Multilingual benchmark", novelty_score=8.0)],
                overall_novelty_score=8.0,
            ), {"attempts": 1, "repaired": False}
        if schema is ComparisonOutput:
            return ComparisonOutput(
                ranking=["1. SparseSciBERT"], evolution_trends="Progress", positioning="Strong"
            ), {"attempts": 1, "repaired": False}
        raise ValueError(f"unexpected {schema}")

    fake_ce = FakeCrossEncoder(fixed_score=2.0)
    monkeypatch.setattr(stages.ollama_client, "chat", _fake_chat)
    monkeypatch.setattr(stages.ollama_client, "structured_chat", _fake_struct)
    monkeypatch.setattr(
        verifier, "score_pairs", lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]
    )

    sections = {
        "abstract": "SparseSciBERT introduces sliding window attention for long scientific documents (2024).",
        "results": "SparseSciBERT achieves 74.2 F1 on SciFact and outperforms SciBERT baselines significantly.",
    }
    chunks = [{"text": "SparseSciBERT achieves 74.2 F1 on SciFact.", "page": 1}]
    ents = await stages.extract_entities(sections)
    assert ents["models"] == ["SparseSciBERT"]
    assert stages.extract_paper_year(ents, sections["abstract"]) == 2024

    sums = await stages.summarize_paper(sections, ents)
    assert sums["comprehensive"]  # C-05: no infinite recursion on short sections!

    crit = await stages.critique_and_refine(sums["comprehensive"], ents, chunks)
    assert "faithfulness_score" in crit and "sentence_details" in crit

    triples = await stages.extract_triples(sections, ents)
    assert len(triples) == 1

    gaps = await stages.detect_paper_gaps("c1", ents, neo4j=None)
    assert gaps["novelty_score"] == 8.0


def test_ingest_sha256_and_analysis_fingerprint(tmp_path: Path):
    p = tmp_path / "doc.pdf"
    p.write_bytes(b"%PDF-1.4\nhello")
    digest = ingest.compute_file_hash(str(p))
    assert len(digest) == 64  # SHA-256 hex

    fp1 = analysis_runner.compute_fingerprint(["p1", "p2"], "qwen3.5:4b", scope="chat")
    fp2 = analysis_runner.compute_fingerprint(["p2", "p1"], "qwen3.5:4b", scope="chat")
    fp3 = analysis_runner.compute_fingerprint(["p1", "p2"], "other-model", scope="chat")
    assert fp1 == fp2
    assert fp1 != fp3


@pytest.mark.asyncio
async def test_worker_reconciles_processing_and_queued_jobs(monkeypatch):
    fake_r = FakeRedis()
    stuck_processing_id = str(uuid.uuid4())
    stranded_queued_id = str(uuid.uuid4())
    await fake_r.rpush(
        worker.JOB_PROCESSING_KEY,
        json.dumps({"job_id": stuck_processing_id, "job_type": "analyze"}),
    )

    jobs = {
        stuck_processing_id: SimpleNamespace(
            id=uuid.UUID(stuck_processing_id),
            status="running",
            job_type="analyze",
            attempts=1,
            max_attempts=3,
        ),
        stranded_queued_id: SimpleNamespace(
            id=uuid.UUID(stranded_queued_id),
            status="queued",
            job_type="ingest",
            attempts=0,
            max_attempts=3,
        ),
    }
    finished: list[tuple[str, str]] = []

    class _FakeScalarResult:
        def __init__(self, rows):
            self._rows = rows

        def scalars(self):
            return self

        def all(self):
            return self._rows

    class _FakeDB:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return None

        async def execute(self, _stmt):
            return _FakeScalarResult([jobs[stranded_queued_id]])

    async def _get_job(_db, jid):
        return jobs.get(jid)

    async def _finish_job(_db, jid, status, **_kw):
        finished.append((jid, status))

    monkeypatch.setattr(worker.redis_service, "get_redis", lambda: _async(fake_r))
    monkeypatch.setattr(worker, "AsyncSessionLocal", lambda: _FakeDB())
    monkeypatch.setattr(worker, "get_job", _get_job)
    monkeypatch.setattr(worker, "finish_job", _finish_job)

    count = await worker._reconcile_queues_on_startup()
    assert count == 2
    assert (stuck_processing_id, "failed") in finished
    assert await fake_r.lrange(worker.JOB_PROCESSING_KEY, 0, -1) == []
    requeued = await fake_r.lrange(worker.JOB_QUEUE_KEY, 0, -1)
    assert len(requeued) == 1
    assert json.loads(requeued[0])["job_id"] == stranded_queued_id


async def _async(val):
    return val
