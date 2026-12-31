"""Deterministic fake-mode regression gate with explicit metric floors."""

from __future__ import annotations

import argparse
import asyncio
import random
from typing import Any

from evaluation.metrics import format_markdown_table
from evaluation.runners.answer_runner import run_answer_eval
from evaluation.runners.gap_runner import run_gap_eval
from evaluation.runners.retrieval_runner import run_retrieval_eval
from evaluation.runners.summary_runner import run_summary_eval
from evaluation.runners.triple_runner import run_triple_eval

DEFAULT_FLOORS: dict[str, dict[str, float]] = {
    "retrieval.hybrid_rerank_ppr": {
        "mrr": 0.38,
        "recall_at_5": 0.45,
        "ndcg_at_5": 0.35,
        "router_accuracy": 0.85,
    },
    "answer.rag_only": {
        "faithfulness": 0.70,
        "token_f1": 0.12,
        "abstention_rate_unanswerable": 0.50,
        "non_over_abstention_rate": 0.65,
    },
    "triples.after_filter": {
        "f1": 0.10,
        "alias_precision": 0.90,
        "neg_reject_rate_at_55": 0.50,
    },
    "summary.ollama_plus_critic": {
        "faithfulness": 0.70,
        "rouge_1": 0.15,
    },
    "gaps.hybrid_plausibility": {
        "p@5": 0.50,
        "mrr": 0.75,
    },
}


class _RandomReranker:
    """Deliberately degraded reranker (negative control for proving the gate fails)."""

    name = "RandomReranker(degraded)"

    def __init__(self, seed: int = 123) -> None:
        self._rng = random.Random(seed)

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [self._rng.uniform(-5.0, 5.0) for _ in pairs]


async def run_regression_gate(
    *,
    simulate_degraded: str | None = None,
    seed: int = 42,
    n_resamples: int = 200,
    floors: dict[str, dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Run deterministic fake-mode subset checks against explicit metric floors."""
    active_floors = floors or DEFAULT_FLOORS
    reranker_override = (
        _RandomReranker(seed=seed) if simulate_degraded == "random_reranker" else None
    )

    ret = await run_retrieval_eval(
        mode="fake",
        seed=seed,
        n_resamples=n_resamples,
        reranker_override=reranker_override,
    )
    ans = await run_answer_eval(mode="fake", seed=seed, n_resamples=n_resamples)
    tri = await run_triple_eval(mode="fake", seed=seed, n_resamples=n_resamples)
    summ = await run_summary_eval(mode="fake", limit=4, seed=seed, n_resamples=n_resamples)
    gap = await run_gap_eval(mode="fake", seed=seed, n_resamples=n_resamples)

    observed: dict[str, dict[str, float]] = {
        "retrieval.hybrid_rerank_ppr": {
            "mrr": float(ret["metrics"]["hybrid_rerank_ppr"]["mrr"]),
            "recall_at_5": float(ret["metrics"]["hybrid_rerank_ppr"]["recall_at_5"]),
            "ndcg_at_5": float(ret["metrics"]["hybrid_rerank_ppr"]["ndcg_at_5"]),
            "router_accuracy": float(ret["router_accuracy"]),
        },
        "answer.rag_only": {
            "faithfulness": float(ans["metrics"]["rag_only"]["faithfulness"]),
            "token_f1": float(ans["metrics"]["rag_only"]["token_f1"]),
            "abstention_rate_unanswerable": float(
                ans["metrics"]["rag_only"]["abstention_rate_unanswerable"]
            ),
            "non_over_abstention_rate": round(
                1.0 - float(ans["metrics"]["rag_only"]["over_abstention_rate"]), 4
            ),
        },
        "triples.after_filter": {
            "f1": float(tri["metrics"]["after_filter"]["f1"]),
            "alias_precision": float(tri["alias_metrics"]["precision"]),
            "neg_reject_rate_at_55": float(
                next(
                    (
                        r["neg_reject_rate"]
                        for r in tri["metrics"]["threshold_sweep"]
                        if abs(float(r["threshold"]) - 0.55) < 1e-6
                    ),
                    0.0,
                )
            ),
        },
        "summary.ollama_plus_critic": {
            "faithfulness": float(summ["metrics"]["ollama_plus_critic"]["faithfulness"]),
            "rouge_1": float(summ["metrics"]["ollama_plus_critic"]["rouge_1"]),
        },
        "gaps.hybrid_plausibility": {
            "p@5": float(gap["metrics"]["methods"]["hybrid_plausibility"]["p@5"]),
            "mrr": float(gap["metrics"]["methods"]["hybrid_plausibility"]["mrr"]),
        },
    }

    checks: list[dict[str, Any]] = []
    rows: list[list[str]] = []
    failures: list[str] = []
    for section, reqs in active_floors.items():
        for metric, floor in reqs.items():
            val = float((observed.get(section) or {}).get(metric, 0.0))
            ok = val >= floor
            if not ok:
                failures.append(f"{section}.{metric}: {val:.3f} < floor {floor:.3f}")
            checks.append(
                {
                    "section": section,
                    "metric": metric,
                    "value": val,
                    "floor": floor,
                    "passed": ok,
                }
            )
            rows.append([section, metric, f"{val:.3f}", f"{floor:.3f}", "PASS" if ok else "FAIL"])

    return {
        "passed": len(failures) == 0,
        "simulate_degraded": simulate_degraded,
        "failures": failures,
        "checks": checks,
        "markdown": format_markdown_table(
            ["Suite.Config", "Metric", "Value", "Floor", "Status"], rows
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="PaperLoom deterministic fake-mode regression gate."
    )
    parser.add_argument(
        "--simulate-degraded",
        choices=["random_reranker"],
        default=None,
        help="Inject a degraded component to verify the gate fails.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    res = asyncio.run(run_regression_gate(simulate_degraded=args.simulate_degraded, seed=args.seed))
    print(res["markdown"])
    if not res["passed"]:
        print("\nGATE FAILED:")
        for f in res["failures"]:
            print(f"  - {f}")
        raise SystemExit(1)
    print("\nGATE PASSED.")


if __name__ == "__main__":
    main()
