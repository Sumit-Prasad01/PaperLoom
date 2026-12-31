"""Phase 0 characterization / contract tests locking in known defects from IMPROVEMENT_PLAN.md.

Each `xfail(strict=True)` test captures a real broken contract on HEAD and will flip green
when its corresponding fix lands in Phases 1-3 (do NOT weaken these assertions).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.documents import Document

from frontend import analysis_ui
from src.research_intelligence_system.domain.schemas import LiteratureReviewOutput, ThemesOutput
from src.research_intelligence_system.knowledge_graph import (
    graph_evolution_tracker as evo_mod,
)
from src.research_intelligence_system.knowledge_graph import graphrag
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.pipeline import ingest, stages
from src.research_intelligence_system.rag import qa, retriever, verifier
from src.research_intelligence_system.rag.pdf_backends import ParsedDocument
from tests.fakes import FakeCrossEncoder


@pytest.mark.xfail(
    strict=True,
    reason="F-01: snapshots count full graph after all papers are built and scramble order on rerun",
)
@pytest.mark.asyncio
async def test_f01_evolution_snapshots_are_cumulative_and_order_stable(monkeypatch) -> None:
    saved: dict[str, dict[str, Any]] = {}

    async def _get_snaps(_db: Any, _cid: str) -> list[Any]:
        rows = sorted(saved.values(), key=lambda r: r["snapshot_order"])
        return [SimpleNamespace(**r) for r in rows]

    async def _save_snap(db: Any, chat_id: str, paper_id: str, **kw: Any) -> Any:
        saved[paper_id] = {"chat_id": chat_id, "paper_id": paper_id, **kw}
        return SimpleNamespace(**saved[paper_id])

    # Simulate a Neo4j graph that already contains all 3 papers (2 unique nodes per paper = 6 total)
    # and respects a prefix paper_id filter if the query supplies one.
    class _PrefixAwareNeo4j:
        def _run(self, query: str, **params: Any) -> list[dict[str, int]]:
            all_papers = {"p1": 2, "p2": 2, "p3": 2}
            prefix = params.get("paper_ids") or params.get("prefix_ids")
            if prefix:
                total = sum(v for k, v in all_papers.items() if k in set(prefix))
            elif "paper_id" in params and "$paper_id" in query:
                total = all_papers.get(str(params["paper_id"]), 6)
            else:
                total = sum(all_papers.values())
            key = "node_count" if "node_count" in query else "edge_count"
            return [{key: total}]

    import src.research_intelligence_system.database.paper_repository as paper_repo
    import src.research_intelligence_system.knowledge_graph.neo4j_service as neo_mod

    monkeypatch.setattr(neo_mod, "Neo4jService", _PrefixAwareNeo4j)
    monkeypatch.setattr(paper_repo, "get_chat_snapshots", _get_snaps)
    monkeypatch.setattr(paper_repo, "save_snapshot", _save_snap)

    tracker = GraphEvolutionTracker()
    await tracker.record_snapshot(
        db=SimpleNamespace(),
        chat_id="c1",
        paper_id="p1",
        paper_year=2020,
        research_gaps=[
            {"gap": "gap a", "source": "M1", "relation": "EVALUATED_ON", "target": "D1"}
        ],
    )
    await tracker.record_snapshot(
        db=SimpleNamespace(),
        chat_id="c1",
        paper_id="p2",
        paper_year=2021,
        research_gaps=[
            {"gap": "gap b", "source": "M2", "relation": "EVALUATED_ON", "target": "D2"}
        ],
    )
    await tracker.record_snapshot(
        db=SimpleNamespace(),
        chat_id="c1",
        paper_id="p3",
        paper_year=2022,
        research_gaps=[
            {"gap": "gap c", "source": "M3", "relation": "EVALUATED_ON", "target": "D3"}
        ],
    )

    assert saved["p1"]["node_count"] == 2
    assert saved["p2"]["node_count"] == 4
    assert saved["p3"]["node_count"] == 6
    assert saved["p2"]["node_delta"] == 2
    assert saved["p3"]["node_delta"] == 2

    # Re-running snapshot for p1 must keep its chronological snapshot_order == 1
    await tracker.record_snapshot(
        db=SimpleNamespace(),
        chat_id="c1",
        paper_id="p1",
        paper_year=2020,
        research_gaps=[],
    )
    assert saved["p1"]["snapshot_order"] == 1
    evo_mod.close_evolution_pool()


@pytest.mark.xfail(
    strict=True,
    reason="F-02: ingest_pdf skips cleanup when paper_id is pre-reserved by API/worker",
)
@pytest.mark.asyncio
async def test_f02_prereserved_ingest_failure_rolls_back_all_artifacts(
    monkeypatch, tmp_path: Path
) -> None:
    pdf_path = tmp_path / "reserved.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nfake")
    figures_dir = tmp_path / "figs"
    figures_dir.mkdir()
    (figures_dir / "fig0.png").write_bytes(b"\x89PNG")

    reserved_pid = str(uuid.uuid4())
    deleted_vectors: list[str] = []
    db_executes: list[Any] = []

    class _FakeDB:
        async def rollback(self) -> None:
            return None

        async def execute(self, stmt: Any) -> None:
            db_executes.append(stmt)

        async def commit(self) -> None:
            return None

    async def _fake_parse(*_a: Any, **_kw: Any):
        return [
            Document(page_content="Chunk text content", metadata={"page": 0, "type": "text"})
        ], ParsedDocument()

    async def _boom_add(*_a: Any, **_kw: Any) -> None:
        raise RuntimeError("Ollama unreachable mid-batch")

    async def _fake_del_vec(pid: str, chat_id: str | None = None) -> None:
        deleted_vectors.append(pid)

    monkeypatch.setattr(ingest, "BASE_DIR", str(tmp_path))
    monkeypatch.setattr(ingest, "parse_pdf_document", _fake_parse)
    monkeypatch.setattr(ingest, "async_add_documents", _boom_add)
    monkeypatch.setattr(ingest, "async_delete_by_paper", _fake_del_vec)

    with pytest.raises(Exception):  # noqa: B017
        await ingest.ingest_pdf(
            chat_id="c1",
            pdf_path=str(pdf_path),
            db=_FakeDB(),  # type: ignore[arg-type]
            paper_id=reserved_pid,
            source_filename="reserved.pdf",
        )

    assert deleted_vectors == [reserved_pid]
    assert len(db_executes) >= 1
    assert not pdf_path.exists()


@pytest.mark.xfail(
    strict=True,
    reason="F-03: analysis_ui reads sentence/entailment instead of verifier claim/score keys",
)
def test_f03_summary_expander_renders_verifier_sentence_details(monkeypatch) -> None:
    fake_ce = FakeCrossEncoder(fixed_score=2.0)
    monkeypatch.setattr(
        verifier, "score_pairs", lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]
    )
    claim_text = "SparseSciBERT achieves 74.2 F1 on SciFact."
    ver = verifier.verify_summary(
        claim_text,
        [{"text": claim_text, "page": 2, "chunk_id": "p1:p2:c0"}],
    )
    assert ver["sentence_details"]

    rendered: list[str] = []

    class _DummyCtx:
        def __enter__(self) -> _DummyCtx:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

    class _DummyMetric:
        def metric(self, *_a: Any, **_kw: Any) -> None:
            return None

    class _DummySt:
        def columns(self, spec: Any) -> list[_DummyMetric]:
            n = spec if isinstance(spec, int) else len(spec)
            return [_DummyMetric() for _ in range(n)]

        def expander(self, *_a: Any, **_kw: Any) -> _DummyCtx:
            return _DummyCtx()

        def markdown(self, body: Any, **_kw: Any) -> None:
            rendered.append(str(body))

        def caption(self, body: Any, **_kw: Any) -> None:
            rendered.append(str(body))

        def info(self, body: Any, **_kw: Any) -> None:
            rendered.append(str(body))

        def warning(self, body: Any, **_kw: Any) -> None:
            rendered.append(str(body))

        def button(self, *_a: Any, **_kw: Any) -> bool:
            return False

    monkeypatch.setattr(analysis_ui, "st", _DummySt())
    monkeypatch.setattr(analysis_ui, "render_export_button", lambda *_a, **_kw: None)

    analysis = {
        "papers": [
            {
                "paper_id": "p1",
                "filename": "sample.pdf",
                "entities": {},
                "summaries": {},
                "refined_summary": claim_text,
                "quality_score": 8.0,
                "faithfulness_score": ver["faithfulness_score"],
                "hallucination_score": ver["hallucination_score"],
                "summary_sentence_support": ver["sentence_details"],
            }
        ]
    }
    analysis_ui._render_overview_tab(
        analysis, analysis["papers"], backend_url="", headers=None, chat_id="c1"
    )
    assert any("SparseSciBERT achieves 74.2 F1" in line for line in rendered)


@pytest.mark.xfail(
    strict=True,
    reason="F-05: retrieve_graphrag_parts exports Neo4j triples and runs PPR twice per comparative query",
)
@pytest.mark.asyncio
async def test_f05_graphrag_retrieval_exports_triples_once_and_forwards_route(monkeypatch) -> None:
    export_calls = 0
    fake_triples = [
        {
            "subject": "BERT",
            "relation": "EVALUATED_ON",
            "object": "GLUE",
            "paper_id": "p1",
            "confidence": 1.0,
            "faithfulness_score": 0.9,
        }
    ]

    def _fake_export(_chat_id: str, neo4j: Any = None, **_kw: Any) -> list[dict[str, Any]]:
        nonlocal export_calls
        export_calls += 1
        return fake_triples

    async def _fake_hybrid(_query: str, _chat_id: str, paper_ids: Any = None):
        docs = [
            Document(
                page_content="BERT evaluated on GLUE",
                metadata={"chunk_id": "c1", "paper_id": "p1", "page_number": 1},
            ),
            Document(
                page_content="Other paper chunk",
                metadata={"chunk_id": "c2", "paper_id": "p2", "page_number": 1},
            ),
        ]
        graph_ctx = graphrag.format_triples_context(
            graphrag.personalized_pagerank_triples(_fake_export(_chat_id), ["BERT"])
        )
        return docs, graph_ctx

    monkeypatch.setattr(graphrag, "export_chat_triples_for_graphrag", _fake_export)
    monkeypatch.setattr(retriever, "_hybrid_fetch", _fake_hybrid)
    monkeypatch.setattr(
        retriever,
        "rerank_documents_with_scores",
        lambda _q, docs, top_k=5: [(i, d, 0.5) for i, d in enumerate(docs)][:top_k],
    )
    monkeypatch.setattr(retriever, "_extract_query_entities", lambda _q: ["BERT"])

    await retriever.retrieve_graphrag_parts(
        "Compare BERT and RoBERTa", "c1", top_k=5, query_type="comparative"
    )
    assert export_calls == 1


@pytest.mark.xfail(
    strict=True,
    reason="F-05: stream_qa_with_sources never forwards query_type/alias_map to retrieve_graphrag_parts",
)
@pytest.mark.asyncio
async def test_f05_stream_qa_forwards_query_type_and_alias_map(monkeypatch) -> None:
    seen_kwargs: list[dict[str, Any]] = []

    async def _fake_entities(_cid: str) -> tuple[list[str], dict[str, str]]:
        return ["BERT", "RoBERTa"], {"roberta-base": "RoBERTa"}

    async def _fake_parts(query: str, chat_id: str, **kw: Any):
        seen_kwargs.append(kw)
        return "[1] BERT vs RoBERTa", "", [{"index": 1, "paper_id": "p1", "page": 1, "score": 0.9}]

    async def _fake_paper_ctx(_cid: str) -> str:
        return ""

    async def _fake_stream(_prompt: str, **_kw: Any):
        yield SimpleNamespace(content="Answer [1].")

    monkeypatch.setattr(qa, "_get_chat_entities_for_routing", _fake_entities)
    monkeypatch.setattr(qa, "_get_paper_context", _fake_paper_ctx)
    monkeypatch.setattr(retriever, "retrieve_graphrag_parts", _fake_parts)
    monkeypatch.setattr(qa.ollama_client, "stream_chat", _fake_stream)

    _ = [ev async for ev in qa.stream_qa_with_sources("Compare BERT and RoBERTa", "c1")]
    assert seen_kwargs and seen_kwargs[0].get("query_type") == "comparative"
    assert seen_kwargs[0].get("alias_map") == {"roberta-base": "RoBERTa"}


@pytest.mark.xfail(
    strict=True,
    reason="F-06: verifier slices chunks[:48] dropping late-paper evidence",
)
def test_f06_verifier_reaches_chunk_58_in_60_chunk_paper(monkeypatch) -> None:
    fake_ce = FakeCrossEncoder()
    monkeypatch.setattr(
        verifier, "score_pairs", lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]
    )
    chunks = [
        {"text": f"Unrelated filler paragraph number {i} about background work.", "page": i // 4}
        for i in range(60)
    ]
    chunks[57] = {
        "text": "UniqueLateModel achieves 91.3 F1 on RareLateBench in final ablation table.",
        "page": 15,
        "chunk_id": "p1:p15:t1",
    }
    res = verifier.verify_summary(
        "UniqueLateModel achieves 91.3 F1 on RareLateBench.",
        chunks,
    )
    assert res["verifier_available"] is True
    assert res["faithfulness_score"] == 1.0


@pytest.mark.xfail(
    strict=True,
    reason="F-06: filter_triples fails open marking unverified triples is_supported=True",
)
def test_f06_filter_triples_fails_closed_when_reranker_errors(monkeypatch) -> None:
    def _boom(*_a: Any, **_kw: Any) -> list[float]:
        raise RuntimeError("CUDA OOM")

    monkeypatch.setattr(verifier, "score_pairs", _boom)
    triples = [{"subject": "ModelA", "relation": "EVALUATED_ON", "object": "DataB"}]
    chunks = [{"text": "ModelA evaluated on DataB.", "page": 1}]
    out = verifier.filter_triples(triples, chunks)
    assert out[0]["is_supported"] is not True


@pytest.mark.xfail(
    strict=True,
    reason="F-08: ACHIEVES materialization merges EVALUATED_ON by paper_id only, overwriting multi-metric edges",
)
def test_f08_multi_metric_achieves_edges_are_keyed_by_metric() -> None:
    queries: list[tuple[str, dict[str, Any]]] = []

    class _Tx:
        def __enter__(self) -> _Tx:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def run(self, q: str, **params: Any) -> None:
            queries.append((q, params))

        def commit(self) -> None:
            return None

    class _Session:
        def __enter__(self) -> _Session:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def begin_transaction(self) -> _Tx:
            return _Tx()

    class _Driver:
        def session(self) -> _Session:
            return _Session()

    neo = Neo4jService(driver=_Driver())  # type: ignore[arg-type]
    neo.create_triples_batch(
        "c1",
        "p1",
        [
            {"subject": "Transformer", "relation": "ACHIEVES", "object": "28.4 BLEU on WMT14"},
            {"subject": "Transformer", "relation": "ACHIEVES", "object": "0.83 COMET on WMT14"},
        ],
    )
    eval_merges = [q for q, _ in queries if "MERGE (s)-[ev:EVALUATED_ON" in q]
    assert len(eval_merges) == 2
    assert all("metric:" in q for q in eval_merges)


@pytest.mark.xfail(
    strict=True,
    reason="F-10: generate_literature_review leaks literal [PARA] markers into review_text",
)
@pytest.mark.asyncio
async def test_f10_literature_review_contains_no_literal_para_markers(monkeypatch) -> None:
    async def _fake_struct(_prompt: str, schema: Any, **_kw: Any):
        if schema is ThemesOutput:
            return ThemesOutput(themes=["Theme A"]), {"attempts": 1, "repaired": False}
        if schema is LiteratureReviewOutput:
            return LiteratureReviewOutput(
                review_text="Paragraph one. [PARA] Paragraph two.",
                research_gaps_summary="Gap summary.",
                future_directions="Future work.",
                overall_quality=7.5,
            ), {"attempts": 1, "repaired": False}
        raise ValueError(schema)

    monkeypatch.setattr(stages.ollama_client, "structured_chat", _fake_struct)
    paper = SimpleNamespace(
        filename="paper_a.pdf",
        paper_year=2024,
        entities={"methods": ["M1"], "datasets": ["D1"]},
        refined_summary="Summary text.",
        summaries={"comprehensive": "Summary text."},
        research_gaps=[],
    )
    res = await stages.generate_literature_review([paper])
    assert "[PARA]" not in res["review_text"]
    assert "\n\n" in res["review_text"]
