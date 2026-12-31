"""Categorized error taxonomy analyzer over evaluation run JSON artifacts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from evaluation.metrics import format_markdown_table

TAXONOMY_CATEGORIES: tuple[str, ...] = (
    "retrieval_miss",
    "wrong_chunk_ranked",
    "router_misroute",
    "over_abstention",
    "under_abstention",
    "judge_parse_error",
    "numeric_or_entity_mismatch",
    "extraction_error",
    "schema_error",
    "context_truncation",
)


def _iter_suites(report: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    if "suites" in report and isinstance(report["suites"], dict):
        return [(k, v) for k, v in report["suites"].items() if isinstance(v, dict)]
    suite_name = str((report.get("metadata") or {}).get("suite") or "unknown")
    return [(suite_name, report)]


def analyze_report(report: dict[str, Any], *, max_examples: int = 3) -> dict[str, Any]:
    """Tag failing `per_item` records by error category and summarize counts + excerpts."""
    counts: dict[str, int] = dict.fromkeys(TAXONOMY_CATEGORIES, 0)
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    def _add(cat: str, suite: str, item_id: str, detail: str) -> None:
        counts[cat] = counts.get(cat, 0) + 1
        if len(examples[cat]) < max_examples:
            examples[cat].append({"suite": suite, "item_id": item_id, "detail": detail[:220]})

    for suite_name, data in _iter_suites(report):
        # Schema errors from structured_output_metrics
        for schema_name, st in (data.get("structured_output_metrics") or {}).items():
            failed = int(st.get("failed") or 0)
            if failed > 0:
                _add(
                    "schema_error",
                    suite_name,
                    schema_name,
                    f"{failed}/{st.get('total', 0)} calls failed Pydantic validation",
                )

        for item in data.get("per_item") or []:
            iid = str(item.get("item_id") or item.get("question_id") or item.get("paper_id") or "?")
            cfg = str(item.get("config") or item.get("strategy") or "")
            scores = item.get("scores") or {}

            if item.get("ok") is False:
                _add("schema_error", suite_name, f"{cfg}:{iid}", str(item.get("error") or "failed"))

            gold_qt = item.get("gold_query_type")
            pred_qt = item.get("predicted_query_type")
            # Count each router misroute once per question (prefer primary strategy)
            if (
                gold_qt
                and pred_qt
                and gold_qt != pred_qt
                and cfg in ("", "hybrid_rerank_ppr", "rag_only")
            ):
                _add(
                    "router_misroute",
                    suite_name,
                    iid,
                    f"gold={gold_qt} pred={pred_qt} | {item.get('question', '')}",
                )

            rel = set(item.get("relevant_chunk_ids") or [])
            top_k = list(item.get("top_k_chunk_ids") or [])
            if rel and cfg in ("hybrid_rerank_ppr", "hybrid_rerank", "rag_only"):
                if not (rel & set(top_k)):
                    _add(
                        "retrieval_miss",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"expected={sorted(rel)} got={top_k[:5]}",
                    )
                elif "mrr" in scores and float(scores["mrr"]) < 1.0:
                    _add(
                        "wrong_chunk_ranked",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"mrr={scores['mrr']} expected={sorted(rel)} top3={top_k[:3]}",
                    )

            if suite_name == "answer":
                is_unans = bool(item.get("unanswerable"))
                abstained = bool(item.get("abstained"))
                if item.get("judge_parse_ok") is False:
                    _add(
                        "judge_parse_error",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"unparseable judge output; excerpt={item.get('answer_excerpt', '')}",
                    )
                if not is_unans and abstained:
                    _add(
                        "over_abstention",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"abstained on answerable question: {item.get('question', '')}",
                    )
                if is_unans and not abstained:
                    _add(
                        "under_abstention",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"answered unanswerable question: {item.get('answer_excerpt', '')}",
                    )
                if (
                    not is_unans
                    and "context_recall" in scores
                    and float(scores["context_recall"]) < 0.5
                ):
                    _add(
                        "context_truncation",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"context_recall={scores['context_recall']} | {item.get('question', '')}",
                    )

            if suite_name == "triples":
                for rej in item.get("rejected_triples") or []:
                    reason = str(rej.get("reason") or "")
                    if "numeric_mismatch" in reason or "entity_missing" in reason:
                        _add(
                            "numeric_or_entity_mismatch",
                            suite_name,
                            iid,
                            f"{rej.get('subject')} {rej.get('relation')} {rej.get('object')} ({reason})",
                        )
                if (
                    float(scores.get("recall", 1.0)) < 0.5
                    or float(scores.get("precision", 1.0)) < 0.5
                ):
                    _add(
                        "extraction_error",
                        suite_name,
                        iid,
                        f"P={scores.get('precision')} R={scores.get('recall')} kept={item.get('kept_count')}",
                    )

            if suite_name == "summary":
                for sent in item.get("hallucinated_sentences") or []:
                    _add(
                        "numeric_or_entity_mismatch",
                        suite_name,
                        f"{cfg}:{iid}",
                        f"unsupported summary sentence: {sent}",
                    )

    rows = [
        [
            cat,
            str(counts[cat]),
            (examples[cat][0]["detail"].replace("|", "/") if examples[cat] else "-"),
        ]
        for cat in TAXONOMY_CATEGORIES
    ]
    md = format_markdown_table(["Category", "Count", "Sample Excerpt"], rows)
    return {
        "counts": counts,
        "total_flagged": sum(counts.values()),
        "examples": dict(examples),
        "markdown": md,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze PaperLoom evaluation run failures.")
    parser.add_argument("run_json", type=Path, help="Path to evaluation/results/*.json")
    parser.add_argument("--max-examples", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    report = json.loads(args.run_json.read_text(encoding="utf-8"))
    res = analyze_report(report, max_examples=args.max_examples)
    print(res["markdown"])
    if args.out:
        args.out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
