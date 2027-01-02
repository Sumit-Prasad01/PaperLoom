"""Unit tests for plain-async pipeline stages, ingest rollback, analysis_runner, and Postgres job runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.paperloom.domain.schemas import (
    ComparisonOutput,
    ExtractedEntities,
    GapInterpretationLLMOutput,
    KnowledgeTriple,
    ResearchGapLLMItem,
    SummaryPatchOutput,
    TripleListOutput,
)
from src.paperloom.infra.ollama_client import ChatMessage
from src.paperloom.pipeline import analysis_runner, ingest, job_runner, stages
from src.paperloom.rag import verifier
from tests.fakes import FakeCrossEncoder


def test_cross_paper_candidates_h16_set_ownership():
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
        if schema is SummaryPatchOutput:
            return SummaryPatchOutput(patches=[], missing_additions=[]), {
                "attempts": 1,
                "repaired": False,
            }
        if schema is TripleListOutput:
            return TripleListOutput(
                triples=[
                    KnowledgeTriple(
                        subject="SparseSciBERT", relation="ACHIEVES", object="74.2 F1 on SciFact"
                    )
                ]
            ), {"attempts": 1, "repaired": False}
        if schema is GapInterpretationLLMOutput:
            return GapInterpretationLLMOutput(
                research_gaps=[ResearchGapLLMItem(gap="Multilingual benchmark", novelty_score=8.0)],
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
    assert sums["comprehensive"]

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
    assert len(digest) == 64

    fp1 = analysis_runner.compute_fingerprint(["p1", "p2"], "qwen3.5:4b", scope="chat")
    fp2 = analysis_runner.compute_fingerprint(["p2", "p1"], "qwen3.5:4b", scope="chat")
    fp3 = analysis_runner.compute_fingerprint(["p1", "p2"], "other-model", scope="chat")
    assert fp1 == fp2
    assert fp1 != fp3


def test_job_runner_worker_identity_omits_pid():
    wid = job_runner.worker_identity()
    assert wid
    assert ":" not in wid
