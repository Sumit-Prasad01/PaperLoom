"""Unit tests for Phase 19 chat-scoped gaps, 2-tier domain filter, heuristics, and gap eval."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from evaluation.runners.gap_runner import (
    _evaluate_folds,
    _rank_metrics,
    run_gap_eval,
)
from src.paperloom.domain.prompts import PROMPT_VERSIONS
from src.paperloom.domain.schemas import (
    CrossPaperGapLLMItem,
    CrossPaperGapLLMOutput,
    GapInterpretationLLMOutput,
    ResearchGapLLMItem,
)
from src.paperloom.knowledge_graph.gap_scoring import (
    assess_domain_compatibility,
    build_adjacency,
    compute_gap_composite_score,
    compute_heuristic_scores,
    infer_domain,
    is_domain_compatible,
    rank_candidate_edges,
    score_plausibility,
    score_workspace_novelty,
)
from src.paperloom.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.paperloom.pipeline import stages


def test_zero_eval_corpus_coupling_in_runtime_src():
    """Guardrail: `artifacts/corpus` must NEVER leak into `src/` or runtime settings."""
    src_root = Path("src")
    offenders: list[str] = []
    for py_file in src_root.rglob("*.py"):
        txt = py_file.read_text(encoding="utf-8")
        if "artifacts/corpus" in txt or "GAP_CORPUS_MANIFEST_PATH" in txt:
            offenders.append(str(py_file))
    assert offenders == []


def test_two_tier_domain_compatibility():
    assert infer_domain("ResNet-50") == "vision"
    assert infer_domain("SQuAD v1.1") == "nlp"
    assert infer_domain("TransE") == "graph_kg"
    assert infer_domain("SimplE") == "graph_kg"
    assert infer_domain("Simple Linear Regression") == "general"
    assert infer_domain("CLIP") == "multimodal"
    assert infer_domain("MyNovelArch") == "general"
    assert infer_domain("X", context="evaluated on CIFAR-10") == "vision"


def test_section_classification_and_gap_schema_and_canon_name():
    from src.paperloom.domain.schemas import classify_section
    from src.paperloom.pipeline.stages.gap_helpers import _canon_name

    assert classify_section("5. Limitations") == "limitations"
    assert classify_section("6. Future Work") == "future_work"
    assert classify_section("7. Conclusion") == "conclusion"
    assert ResearchGapLLMItem(gap="A valid gap item").gap_source == "missing_edge"
    assert CrossPaperGapLLMItem(gap="A valid cross gap").gap_source == "cross_paper"
    assert _canon_name("bert", {"bert": {"canonical": "BERT"}}) == "BERT"
    assert _canon_name("bert", {"bert": {"canonical_name": "SciBERT"}}) == "SciBERT"

    # Natural overlaps & wildcards
    assert assess_domain_compatibility("BERT", "SQuAD v1.1")[:2] == (True, 1.0)
    assert assess_domain_compatibility("BERT", "FB15k-237")[:2] == (True, 1.0)
    assert assess_domain_compatibility("AlphaFold", "Link Prediction")[:2] == (True, 1.0)
    assert assess_domain_compatibility("CLIP", "ImageNet")[:2] == (True, 1.0)
    assert assess_domain_compatibility("MyModel", "WN18RR")[0] is True

    # Unambiguous cross-modality contradictions hard-blocked when unbridged
    ok, score, reason = assess_domain_compatibility("ResNet-50", "SQuAD v1.1")
    assert ok is False and score == 0.0 and "domain_mismatch" in reason
    assert is_domain_compatible("BERT", "CIFAR-10")[0] is False
    assert is_domain_compatible("Whisper", "AlphaFold")[0] is False

    # Graph-first override keeps bridged pairs even across modalities
    bridged_adj = build_adjacency(
        [
            {"source": "ResNet-50", "target": "MultimodalAdapter"},
            {"source": "MultimodalAdapter", "target": "SQuAD v1.1"},
        ]
    )
    ok_b, score_b, reason_b = assess_domain_compatibility(
        "ResNet-50", "SQuAD v1.1", adj=bridged_adj
    )
    assert ok_b is True and score_b == 0.8 and reason_b.startswith("graph_bridged:")

    # Weak cross-domain pairs survive with soft penalty + warning
    ok_w, score_w, reason_w = assess_domain_compatibility("ResNet-50", "AlphaFold")
    assert ok_w is True and score_w == 0.55 and reason_w.startswith("weak_cross_domain:")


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
        "hybrid_low_pa",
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
        {"source": "ResNet-50", "relation": "EVALUATED_ON", "target": "AlphaFold"},
        {"source": "IsolatedModel", "relation": "EVALUATED_ON", "target": "WN18RR"},
        {"source": "RotatE", "relation": "EVALUATED_ON", "target": "WN18RR"},
    ]
    ranked, filtered = rank_candidate_edges(candidates, edges, limit=10, drop_incompatible=True)
    assert filtered == 1
    assert len(ranked) == 3
    assert ranked[0]["source"] == "RotatE"
    assert ranked[0]["plausibility_score"] > ranked[1]["plausibility_score"]
    weak = next(c for c in ranked if c["target"] == "AlphaFold")
    assert weak["domain_warning"].startswith("Weak cross-domain pairing")


@pytest.mark.asyncio
async def test_workspace_novelty_and_composite_score():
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

    # Empty workspace returns None cleanly
    empty_rows = await score_workspace_novelty(["Some gap"], embed_fn=_fake_embed)
    assert empty_rows[0]["workspace_novelty_score"] is None

    rows = await score_workspace_novelty(
        ["RotatE evaluated on WN18RR", "Novel bio benchmark"],
        references=[{"title": "RotatE on WN18RR", "raw_text": "Link prediction benchmark"}],
        sibling_summaries=[{"filename": "vis.pdf", "summary": "Vision transformer study"}],
        embed_fn=_fake_embed,
    )
    assert rows[0]["workspace_novelty_score"] == pytest.approx(0.0, abs=0.01)
    assert rows[0]["nearest_workspace_ref"] == "RotatE on WN18RR"
    assert rows[0]["nearest_workspace_source"] == "reference"
    assert rows[1]["workspace_novelty_score"] == pytest.approx(10.0, abs=0.01)

    async def _boom(_texts: list[str]) -> list[list[float]]:
        raise RuntimeError("ollama down")

    fallback = await score_workspace_novelty(
        ["gap"],
        references=[{"title": "Ref A"}],
        embed_fn=_boom,
    )
    assert fallback[0]["workspace_novelty_score"] is None

    # Missing-edge rewards LOW evidence; author-stated rewards HIGH evidence
    assert compute_gap_composite_score(
        plausibility_score=0.9, workspace_novelty_score=9.0, evidence_score=0.1
    ) > compute_gap_composite_score(
        plausibility_score=0.2, workspace_novelty_score=2.0, evidence_score=0.9
    )
    assert compute_gap_composite_score(
        evidence_score=0.95,
        workspace_novelty_score=8.0,
        llm_novelty_score=8.0,
        gap_source="author_stated",
    ) > compute_gap_composite_score(
        evidence_score=0.1,
        workspace_novelty_score=8.0,
        llm_novelty_score=8.0,
        gap_source="author_stated",
    )
    assert compute_gap_composite_score(llm_novelty_score=7.5) == 7.5
    assert compute_gap_composite_score() == 0.0


def test_extract_author_limitation_snippets():
    chunks = [
        {
            "chunk_id": "c1",
            "page": 1,
            "section": "abstract",
            "text": "Intro text without cues here.",
        },
        {
            "chunk_id": "c2",
            "page": 7,
            "section": "limitations",
            "text": "A key limitation is that our model does not scale beyond 4k tokens.",
        },
        {
            "chunk_id": "c3",
            "page": 8,
            "section": "results",
            "text": "Generalization to low-resource languages remains unexplored in this study.",
        },
    ]
    picked = stages.extract_author_limitation_snippets(chunks)
    assert [p["chunk_id"] for p in picked] == ["c2", "c3"]
    assert picked[0]["page"] == 7


@pytest.mark.asyncio
async def test_detect_paper_and_cross_paper_gaps_chat_scoped():
    assert PROMPT_VERSIONS["gap_interpretation"].endswith("_v6")
    assert PROMPT_VERSIONS["cross_paper_gaps"].endswith("_v6")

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
            if schema is GapInterpretationLLMOutput:
                assert "Author-stated limitation / future-work excerpts:" in prompt
                assert "4k tokens" in prompt
                assert "plaus=" in prompt
                assert "ws_nov=" in prompt
                assert "ev=" in prompt
                assert "p.3" in prompt
                return GapInterpretationLLMOutput(
                    research_gaps=[
                        ResearchGapLLMItem(
                            gap="Scaling beyond 4k tokens remains a limitation.",
                            gap_source="author_stated",
                            novelty_score=8.0,
                            cited_pages=[7],
                        ),
                        ResearchGapLLMItem(
                            gap="Evaluate RotatE on WN18RR",
                            gap_source="missing_edge",
                            source="RotatE",
                            relation="EVALUATED_ON",
                            target="WN18RR",
                            novelty_score=6.0,
                            cited_pages=[3],
                        ),
                    ],
                    overall_novelty_score=7.5,
                ), {"attempts": 1}
            if schema is CrossPaperGapLLMOutput:
                return CrossPaperGapLLMOutput(
                    cross_paper_gaps=[
                        CrossPaperGapLLMItem(
                            gap="RotatE from p1 on WN18RR from p2",
                            gap_source="cross_paper",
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
            {
                **g,
                "evidence_score": 0.9 if g.get("gap_source") == "author_stated" else 0.2,
                "best_page": 7 if g.get("gap_source") == "author_stated" else 3,
                "best_evidence": "Paper snippet.",
            }
            for g in gaps
        ]

    chunks = [
        {
            "chunk_id": "c1",
            "page": 3,
            "section": "results",
            "text": "Missing evaluation on WN18RR.",
        },
        {
            "chunk_id": "c2",
            "page": 7,
            "section": "limitations",
            "text": "Our main limitation is scaling beyond 4k tokens.",
        },
    ]
    res = await stages.detect_paper_gaps(
        "c1",
        {
            "models": ["TransE", "RotatE", "ResNet-50"],
            "methods": ["Self-Adversarial Sampling"],
            "datasets": ["FB15k-237", "WN18RR", "SQuAD v1.1"],
            "tasks": [],
        },
        neo4j=_FakeNeo(),
        chunks=chunks,
        references=[{"title": "Prior KG Survey", "raw_text": "KG baseline"}],
        sibling_summaries=[{"filename": "sib.pdf", "summary": "Sibling KG paper"}],
        embed_fn=_embed,
        verifier_fn=_verifier,
        client=_FakeLLM(),
    )
    assert res["filtered_incompatible"] >= 1
    assert res["prompt_version"] == PROMPT_VERSIONS["gap_interpretation"]
    assert any(e["source"] == "Self-Adversarial Sampling" for e in res["missing_edges"])
    by_src = {g["gap_source"]: g for g in res["research_gaps"]}
    assert "author_stated" in by_src and by_src["author_stated"]["evidence_score"] == 0.9
    assert 7 in by_src["author_stated"]["cited_pages"]
    assert by_src["missing_edge"]["plausibility_score"] > 0.0
    assert by_src["missing_edge"]["workspace_novelty_score"] is not None
    assert 3 in by_src["missing_edge"]["cited_pages"]

    cross = await stages.detect_cross_paper_gaps(
        [
            {
                "filename": "p1.pdf",
                "entities": {"models": ["RotatE", "ResNet-50"], "methods": ["RotSym"]},
            },
            {"filename": "p2.pdf", "entities": {"datasets": ["WN18RR", "SQuAD v1.1"]}},
        ],
        chat_id="c1",
        neo4j=_FakeNeo(),
        chunks=chunks,
        references=[{"title": "Prior KG", "raw_text": "KG baseline"}],
        sibling_summaries=[{"filename": "p1.pdf", "summary": "RotatE summary"}],
        embed_fn=_embed,
        verifier_fn=_verifier,
        client=_FakeLLM(),
    )
    assert cross["filtered_incompatible"] >= 1
    assert cross["cross_paper_gaps"][0]["combined_score"] is not None


def test_persistent_gaps_includes_plausibility_and_workspace_novelty():
    snaps = [
        SimpleNamespace(
            snapshot_order=1,
            paper_id="p1",
            gaps_detail=[
                {
                    "key": "g1",
                    "text": "Gap 1",
                    "gap_source": "missing_edge",
                    "evidence_score": 0.2,
                    "plausibility_score": 0.6,
                    "workspace_novelty_score": 7.5,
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
                    "gap_source": "missing_edge",
                    "evidence_score": 0.3,
                    "plausibility_score": 0.8,
                    "workspace_novelty_score": 8.5,
                    "novelty": 8.0,
                }
            ],
        ),
    ]
    rows = GraphEvolutionTracker.get_persistent_gaps(snaps, min_appearances=2)
    assert len(rows) == 1
    assert rows[0]["plausibility_score"] == 0.7
    assert rows[0]["workspace_novelty_score"] == 8.0


@pytest.mark.asyncio
async def test_gap_runner_historical_validation_fake():
    res = await run_gap_eval(mode="fake", seed=42)
    methods = res["metrics"]["methods"]
    assert "random" in methods
    assert "naive_missing" in methods
    assert "hybrid_low_pa" in methods
    assert "hybrid_plausibility" in methods
    assert methods["hybrid_plausibility"]["mrr"] >= methods["random"]["mrr"]
    assert len(res["metrics"]["folds"]) == 2
    assert _rank_metrics([], set())["mrr"] == 0.0

    empty_summary, _empty_cis, empty_folds, _empty_items, _ = _evaluate_folds(
        {2020: {("TransE", "FB15k-237")}}
    )
    assert empty_folds == []
    assert empty_summary["random"]["p@10"] == 0.0
