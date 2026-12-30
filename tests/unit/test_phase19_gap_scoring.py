"""Unit tests for Phase 19 link plausibility, domain filter, offline novelty, and gap eval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.runners.gap_runner import (
    _evaluate_folds,
    _rank_metrics,
    run_gap_eval,
)
from src.research_intelligence_system.domain.prompts import PROMPT_VERSIONS
from src.research_intelligence_system.domain.schemas import (
    CrossPaperGapItem,
    CrossPaperGapOutput,
    GapInterpretationOutput,
    ResearchGapItem,
)
from src.research_intelligence_system.knowledge_graph.gap_scoring import (
    build_adjacency,
    compute_gap_composite_score,
    compute_heuristic_scores,
    infer_domain,
    is_domain_compatible,
    load_corpus_reference_texts,
    rank_candidate_edges,
    score_offline_novelty,
    score_plausibility,
)
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.pipeline import stages


def test_domain_inference_and_compatibility():
    assert infer_domain("ResNet-50") == "vision"
    assert infer_domain("SQuAD v1.1") == "nlp"
    assert infer_domain("TransE") == "graph_kg"
    assert infer_domain("CLIP") == "multimodal"
    assert infer_domain("MyNovelArch") == "general"
    assert infer_domain("X", context="evaluated on CIFAR-10") == "vision"

    assert is_domain_compatible("BERT", "SQuAD v1.1")[0] is True
    assert is_domain_compatible("BERT", "FB15k-237")[0] is True  # NLP <-> KG overlap allowed
    assert is_domain_compatible("CLIP", "ImageNet")[0] is True  # multimodal wildcard
    assert is_domain_compatible("MyModel", "WN18RR")[0] is True  # general wildcard

    ok, reason = is_domain_compatible("ResNet-50", "SQuAD v1.1")
    assert ok is False and "domain_mismatch" in reason
    assert is_domain_compatible("BERT", "CIFAR-10")[0] is False


def test_link_heuristics_and_candidate_ranking():
    edges = [
        {"subject": "TransE", "object": "FB15k-237"},
        {"subject": "TransE", "object": "WN18RR"},
        {"subject": "DistMult", "object": "FB15k-237"},
        {"subject": "DistMult", "object": "WN18RR"},
        {"subject": "RotatE", "object": "FB15k-237"},
        {"subject": "IsolatedModel", "object": "IsolatedDataset"},
        {"subject": "Self", "object": "Self"},
    ]
    adj = build_adjacency(edges)
    # Bipartite 3-hop path: RotatE -> FB15k-237 -> {TransE, DistMult} -> WN18RR
    feats = compute_heuristic_scores("RotatE", "WN18RR", adj)
    assert feats["common_neighbors"] == 0.0
    assert feats["peer_count"] == 2.0
    assert feats["peer_closure_aa"] > 0.0
    assert feats["peer_closure_ra"] > 0.0
    assert feats["preferential_attachment"] == 2.0
    assert feats["hop_proximity"] == pytest.approx(1.0 / 3.0, abs=0.01)

    for m in (
        "hybrid",
        "adamic_adar",
        "resource_allocation",
        "preferential_attachment",
        "common_neighbors",
    ):
        val, _ = score_plausibility("RotatE", "WN18RR", adj, method=m)
        assert val > 0.0
    assert score_plausibility("RotatE", "WN18RR", adj, method="jaccard")[0] == 0.0

    # Non-bipartite direct triangle: A - C - B -> direct common_neighbors == 1
    tri_adj = build_adjacency([{"source": "A", "target": "C"}, {"source": "C", "target": "B"}])
    tri_feats = compute_heuristic_scores("A", "B", tri_adj)
    assert tri_feats["common_neighbors"] == 1.0
    assert tri_feats["jaccard"] == 1.0
    assert tri_feats["adamic_adar"] > 0.0

    candidates = [
        {"source": "ResNet-50", "relation": "EVALUATED_ON", "target": "SQuAD v1.1"},
        {"source": "IsolatedModel", "relation": "EVALUATED_ON", "target": "WN18RR"},
        {"source": "RotatE", "relation": "EVALUATED_ON", "target": "WN18RR"},
    ]
    ranked, filtered = rank_candidate_edges(candidates, edges, limit=10, drop_incompatible=True)
    assert filtered == 1
    assert len(ranked) == 2
    assert ranked[0]["source"] == "RotatE"
    assert ranked[0]["plausibility_score"] > ranked[1]["plausibility_score"]


@pytest.mark.asyncio
async def test_offline_novelty_and_composite_score(tmp_path: Path):
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        "arxiv_id,title,year,abstract\n"
        "2001.0001,RotatE on WN18RR,2020,Link prediction study\n"
        "2001.0002,Vision Transformers,2021,Image classification study\n",
        encoding="utf-8",
    )
    loaded = load_corpus_reference_texts(manifest)
    assert len(loaded) == 2

    async def _fake_embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            tl = t.lower()
            if "rotate" in tl or "wn18rr" in tl:
                out.append([1.0, 0.0])
            elif "vision" in tl:
                out.append([0.0, 1.0])
            else:
                out.append([0.0, -1.0])
        return out

    rows = await score_offline_novelty(
        ["RotatE evaluated on WN18RR", "Novel bio benchmark"],
        corpus_entries=loaded,
        references=[{"title": "Graph Survey", "year": "2022", "raw_text": "vision survey"}],
        embed_fn=_fake_embed,
    )
    assert rows[0]["offline_novelty_score"] == pytest.approx(0.0, abs=0.01)
    assert rows[0]["nearest_corpus_ref"] == "RotatE on WN18RR"
    assert rows[1]["offline_novelty_score"] == pytest.approx(10.0, abs=0.01)

    async def _boom(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("ollama down")

    fallback = await score_offline_novelty(["gap"], corpus_entries=loaded, embed_fn=_boom)
    assert fallback[0]["offline_novelty_score"] is None

    assert compute_gap_composite_score(
        plausibility_score=0.9, offline_novelty_score=9.0, evidence_score=0.1
    ) > compute_gap_composite_score(
        plausibility_score=0.2, offline_novelty_score=2.0, evidence_score=0.9
    )
    assert compute_gap_composite_score(llm_novelty_score=7.5) == 7.5
    assert compute_gap_composite_score() == 0.0


@pytest.mark.asyncio
async def test_detect_paper_and_cross_paper_gaps_phase19(monkeypatch):
    assert PROMPT_VERSIONS["gap_interpretation"].endswith("_v4")
    assert PROMPT_VERSIONS["cross_paper_gaps"].endswith("_v4")

    class _FakeNeo:
        def get_edges_by_type(self, _cid, rel, strict=False):
            if rel == "EVALUATED_ON":
                return [
                    {"subject": "TransE", "object": "FB15k-237"},
                    {"subject": "TransE", "object": "WN18RR"},
                    {"subject": "RotatE", "object": "FB15k-237"},
                ]
            return []

    class _FakeLLM:
        async def structured_chat(self, prompt, schema, **_kw):
            if schema is GapInterpretationOutput:
                assert "plaus=" in prompt
                assert "nov=" in prompt
                assert "ev=" in prompt
                assert "p.3" in prompt
                return GapInterpretationOutput(
                    research_gaps=[
                        ResearchGapItem(
                            gap="Evaluate RotatE on WN18RR",
                            source="RotatE",
                            relation="EVALUATED_ON",
                            target="WN18RR",
                            novelty_score=6.0,
                            cited_pages=[3],
                        )
                    ],
                    overall_novelty_score=7.5,
                ), {"attempts": 1}
            if schema is CrossPaperGapOutput:
                return CrossPaperGapOutput(
                    cross_paper_gaps=[
                        CrossPaperGapItem(
                            gap="RotatE from p1 on WN18RR from p2",
                            source="RotatE",
                            relation="EVALUATED_ON",
                            target="WN18RR",
                            paper_1="p1.pdf",
                            paper_2="p2.pdf",
                            novelty_score=7.0,
                        )
                    ],
                    overall_novelty_score=7.0,
                ), {"attempts": 1}
            raise AssertionError(f"Unexpected schema {schema}")

    async def _embed(texts: list[str]) -> list[list[float]]:
        return [[0.6, 0.8] if i % 2 == 0 else [0.8, 0.6] for i, _ in enumerate(texts)]

    def _verifier(gaps, _chunks):
        return [
            {**g, "evidence_score": 0.2, "best_page": 3, "best_evidence": "Missing on WN18RR."}
            for g in gaps
        ]

    res = await stages.detect_paper_gaps(
        "c1",
        {
            "models": ["TransE", "RotatE", "ResNet-50"],
            "datasets": ["FB15k-237", "WN18RR", "SQuAD v1.1"],
            "tasks": [],
        },
        neo4j=_FakeNeo(),
        chunks=[{"text": "Missing evaluation on WN18RR.", "page": 3}],
        corpus_entries=[{"title": "Prior KG", "year": "2020", "text": "KG baseline"}],
        embed_fn=_embed,
        verifier_fn=_verifier,
        client=_FakeLLM(),
    )
    assert res["filtered_incompatible"] >= 1
    assert res["prompt_version"] == PROMPT_VERSIONS["gap_interpretation"]
    g0 = res["research_gaps"][0]
    assert g0["plausibility_score"] is not None and g0["plausibility_score"] > 0.0
    assert g0["offline_novelty_score"] is not None
    assert g0["evidence_score"] == 0.2
    assert g0["combined_score"] is not None
    assert 3 in g0["cited_pages"]

    cross = await stages.detect_cross_paper_gaps(
        [
            {"filename": "p1.pdf", "entities": {"models": ["RotatE", "ResNet-50"]}},
            {"filename": "p2.pdf", "entities": {"datasets": ["WN18RR", "SQuAD v1.1"]}},
        ],
        chat_id="c1",
        neo4j=_FakeNeo(),
        chunks=[{"text": "WN18RR benchmark.", "page": 2}],
        corpus_entries=[{"title": "Prior KG", "year": "2020", "text": "KG baseline"}],
        embed_fn=_embed,
        verifier_fn=_verifier,
        client=_FakeLLM(),
    )
    assert cross["filtered_incompatible"] >= 1
    assert cross["cross_paper_gaps"][0]["combined_score"] is not None


def test_persistent_gaps_includes_plausibility_and_offline_novelty():
    snaps = [
        SimpleNamespace(
            snapshot_order=1,
            paper_id="p1",
            gaps_detail=[
                {
                    "key": "g1",
                    "text": "Gap 1",
                    "evidence_score": 0.2,
                    "plausibility_score": 0.6,
                    "offline_novelty_score": 7.5,
                    "novelty": 7.0,
                }
            ],
        ),
        SimpleNamespace(
            snapshot_order=2,
            paper_id="p2",
            gaps_detail=[
                {
                    "key": "g1",
                    "text": "Gap 1",
                    "evidence_score": 0.3,
                    "plausibility_score": 0.8,
                    "offline_novelty_score": 8.5,
                    "novelty": 8.0,
                }
            ],
        ),
    ]
    rows = GraphEvolutionTracker.get_persistent_gaps(snaps, min_appearances=2)
    assert len(rows) == 1
    assert rows[0]["plausibility_score"] == 0.7
    assert rows[0]["offline_novelty_score"] == 8.0


@pytest.mark.asyncio
async def test_gap_runner_historical_validation_fake():
    res = await run_gap_eval(mode="fake", seed=42)
    methods = res["metrics"]["methods"]
    assert "random" in methods
    assert "naive_missing" in methods
    assert "hybrid_plausibility" in methods
    assert methods["hybrid_plausibility"]["mrr"] >= methods["random"]["mrr"]
    assert len(res["metrics"]["folds"]) == 2
    assert _rank_metrics([], set())["mrr"] == 0.0

    # Empty temporal map handles cleanly
    empty_summary, empty_folds, _ = _evaluate_folds({2020: {("TransE", "FB15k-237")}})
    assert empty_folds == []
    assert empty_summary["random"]["p@10"] == 0.0
