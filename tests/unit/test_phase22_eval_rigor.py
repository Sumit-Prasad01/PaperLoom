"""Unit tests for Phase 22 evaluation rigor upgrades."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.compare import compare_runs
from evaluation.datasets import load_jsonl, verify_dataset_manifest
from evaluation.error_analysis import analyze_report
from evaluation.judge_validation import export_sample, score_labeled_file
from evaluation.metrics import (
    cluster_bootstrap_ci,
    cohen_kappa,
    paired_bootstrap_delta,
    triple_precision_recall_f1,
)
from evaluation.regression_gate import run_regression_gate
from evaluation.run import AUTO_BEGIN, AUTO_END, execute_suite, merge_evaluation_doc
from evaluation.runners import answer_runner, gap_runner, retrieval_runner, triple_runner


def test_dataset_manifest_checksums_and_paper_split_isolation() -> None:
    ok, errors = verify_dataset_manifest()
    assert ok, f"manifest verification failed: {errors}"

    papers = load_jsonl("papers.jsonl")
    dev_papers = {p["paper_id"] for p in papers if p["split"] == "dev"}
    test_papers = {p["paper_id"] for p in papers if p["split"] == "test"}
    assert dev_papers and test_papers
    assert dev_papers.isdisjoint(test_papers)

    for fname in ("qa_benchmark.jsonl", "triples_gold.jsonl", "summaries_gold.jsonl"):
        rows = load_jsonl(fname)
        for r in rows:
            sp = r.get("split")
            assert sp in ("dev", "test"), f"{fname} row missing split: {r}"
            expected = "dev" if r["paper_id"] in dev_papers else "test"
            assert sp == expected, f"split mismatch in {fname} for {r['paper_id']}"

    assert len(load_jsonl("qa_benchmark.jsonl", split="dev")) > 0
    assert len(load_jsonl("qa_benchmark.jsonl", split="test")) > 0
    with pytest.raises(ValueError, match="Unsupported dataset split"):
        load_jsonl("papers.jsonl", split="invalid")

    aliases = load_jsonl("aliases_gold.jsonl")
    assert {a["split"] for a in aliases} == {"dev", "test"}


def test_bootstrap_ci_paired_delta_and_cohen_kappa() -> None:
    ci = cluster_bootstrap_ci(
        [0.8, 0.85, 0.9, 0.75, 0.95, 0.82],
        groups=["p1", "p1", "p2", "p2", "p3", "p3"],
        n_resamples=500,
        seed=42,
    )
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]
    assert ci["n_clusters"] == 3.0

    same = paired_bootstrap_delta([0.5, 0.6, 0.7], [0.5, 0.6, 0.7], ["a", "b", "c"], seed=42)
    assert same["within_noise"] is True
    assert same["significant"] is False

    diff = paired_bootstrap_delta(
        [0.1, 0.12, 0.11, 0.13, 0.10],
        [0.9, 0.92, 0.88, 0.91, 0.89],
        ["a", "b", "c", "d", "e"],
        seed=42,
    )
    assert diff["significant"] is True
    assert diff["within_noise"] is False

    k_perf = cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0])
    assert k_perf["kappa"] == 1.0
    assert k_perf["accuracy"] == 1.0
    k_single = cohen_kappa(["yes", "yes"], ["yes", "yes"])
    assert k_single["kappa"] == 1.0
    k_mixed = cohen_kappa(["1", "1", "0", "0"], ["1", "0", "0", "1"])
    assert k_mixed["kappa"] == 0.0
    assert k_mixed["accuracy"] == 0.5


def test_merge_evaluation_doc_preserves_manual_notes() -> None:
    existing = (
        "# Report\n\n"
        f"{AUTO_BEGIN}\nold auto content\n{AUTO_END}\n\n"
        "## Phase 17 Decision Record\nKeep surgical critic.\n"
    )
    new_block = f"{AUTO_BEGIN}\nnew auto content\n{AUTO_END}\n"
    merged = merge_evaluation_doc(existing, new_block)
    assert "new auto content" in merged
    assert "old auto content" not in merged
    assert "## Phase 17 Decision Record" in merged


def test_answer_parse_judge_json_handles_malformed() -> None:
    scores, ok = answer_runner._parse_judge_json("{not valid json")
    assert ok is False
    assert scores["faithfulness"] == 0.0
    scores2, ok2 = answer_runner._parse_judge_json(
        '```json\n{"faithfulness": 0.8, "answer_relevance": 0.9, "context_precision": 0.7, "context_recall": 0.6}\n```'
    )
    assert ok2 is True
    assert scores2["faithfulness"] == 0.8


def test_triple_materialization_and_unified_matcher() -> None:
    triples = [
        {"subject": "Transformer", "relation": "ACHIEVES", "object": "28.4 BLEU on WMT 2014 EN-DE"}
    ]
    mat = triple_runner._materialize_evaluated_on(triples)
    assert any(t["relation"] == "EVALUATED_ON" and "WMT 2014" in t["object"] for t in mat)

    gold = [{"subject": "Transformer", "relation": "EVALUATED_ON", "object": "WMT 2014 EN-DE"}]
    head = triple_precision_recall_f1(
        [{"subject": "Transformer", "relation": "EVALUATED_ON", "object": "WMT 2014 EN-DE"}],
        gold,
    )
    rel_stats, _ = triple_runner._per_relation_stats(
        [
            (
                [
                    {
                        "subject": "Transformer",
                        "relation": "EVALUATED_ON",
                        "object": "WMT 2014 EN-DE",
                    }
                ],
                gold,
            )
        ]
    )
    assert rel_stats["EVALUATED_ON"]["tp"] == head["tp"]
    assert rel_stats["EVALUATED_ON"]["fp"] == head["fp"]
    assert rel_stats["EVALUATED_ON"]["fn"] == head["fn"]


@pytest.mark.asyncio
async def test_single_suite_json_not_duplicated_and_error_analysis(tmp_path: Path) -> None:
    res = await execute_suite(
        suite="retrieval",
        mode="fake",
        split="dev",
        out_dir=tmp_path,
        bootstrap_resamples=100,
    )
    parsed = json.loads(Path(res["json_path"]).read_text(encoding="utf-8"))
    assert "suites" not in parsed
    assert parsed["metadata"]["split"] == "dev"
    assert parsed["metadata"]["dataset_schema_version"] == "1.2.0"
    assert parsed["metadata"]["prompt_versions"]
    assert len(parsed["per_item"]) > 0

    ea = analyze_report(parsed)
    assert ea["counts"]["router_misroute"] >= 1
    assert "| Category | Count | Sample Excerpt |" in ea["markdown"]

    cmp = compare_runs(parsed, parsed, config_key="hybrid_rerank_ppr", n_resamples=100)
    assert cmp["shared_items"] > 0
    assert cmp["comparisons"]["mrr"]["within_noise"] is True


@pytest.mark.asyncio
async def test_gap_runner_live_fails_fast_when_manifest_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="refusing fake fallback"):
        await gap_runner.run_gap_eval(mode="live", manifest_path=tmp_path / "missing.csv")


@pytest.mark.asyncio
async def test_answer_and_triple_runners_rigor(tmp_path: Path) -> None:
    ans = await answer_runner.run_answer_eval(
        mode="fake", split="all", context_mode="retrieved", n_resamples=100
    )
    assert ans["metadata"]["context_mode"] == "retrieved"
    assert ans["metadata"]["unanswerable_count"] == 6
    assert "abstention_rate_unanswerable" in ans["metrics"]["rag_only"]
    assert "paired_vs_rag_only" in ans

    tri = await triple_runner.run_triple_eval(mode="fake", split="all", n_resamples=100)
    assert tri["metadata"]["negative_count"] == 15
    assert len(tri["metrics"]["threshold_sweep"]) == 6
    assert "after_filter_materialized" in tri["metrics"]


@pytest.mark.asyncio
async def test_retrieval_uses_predicted_route_not_gold() -> None:
    # Verify retrieval runner stores both gold and predicted query types separately.
    out = await retrieval_runner.run_retrieval_eval(mode="fake", split="all", n_resamples=100)
    mismatches = [
        r
        for r in out["per_item"]
        if r["config"] == "hybrid_rerank_ppr" and r["gold_query_type"] != r["predicted_query_type"]
    ]
    assert len(mismatches) >= 2


def test_judge_validation_export_and_score(tmp_path: Path) -> None:
    jp, cp = export_sample(out_prefix=tmp_path / "sample", limit=24)
    assert jp.exists() and cp.exists()
    rows = [json.loads(ln) for ln in jp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) == 24
    # Never fabricate human labels
    assert all(r["human_label"] == "" for r in rows)

    labeled = tmp_path / "labeled.jsonl"
    for i, r in enumerate(rows[:10]):
        r["human_label"] = "1" if i % 2 == 0 else "0"
        r["model_label"] = "1" if i % 2 == 0 else "0"
    labeled.write_text("\n".join(json.dumps(r) for r in rows[:10]) + "\n", encoding="utf-8")
    scored = score_labeled_file(labeled)
    assert scored["n"] == 10
    assert scored["kappa"] == 1.0


@pytest.mark.asyncio
async def test_regression_gate_passes_and_catches_random_reranker() -> None:
    ok_res = await run_regression_gate(n_resamples=50)
    assert ok_res["passed"] is True, f"gate unexpectedly failed: {ok_res['failures']}"

    bad_res = await run_regression_gate(simulate_degraded="random_reranker", n_resamples=50)
    assert bad_res["passed"] is False
    assert any("retrieval.hybrid_rerank_ppr" in f for f in bad_res["failures"])
