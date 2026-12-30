"""Triple extraction runner measuring Precision/Recall/F1 before and after faithfulness filter."""

from __future__ import annotations

import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    triple_precision_recall_f1,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import (
    VALID_RELATIONS,
    KnowledgeTriple,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import ollama_client
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from tests.fakes import FakeCrossEncoder, _ScoreArray


async def run_triple_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    gold_rows = load_jsonl("triples_gold.jsonl", limit=limit)

    orig_struct = ollama_client.structured_chat
    orig_score_pairs = verifier.score_pairs

    if mode == "fake":

        async def _fake_structured(prompt: str, schema: Any, **_kw: Any):
            matched: list[KnowledgeTriple] = []
            for p in papers.values():
                if p["title"].split(":")[0].lower() in prompt.lower():
                    for tr in p.get("graph_triples", []):
                        rel = str(tr["relation"]).upper()
                        matched.append(
                            KnowledgeTriple(
                                subject=tr["subject"],
                                relation=rel if rel in VALID_RELATIONS else "USES",
                                object=tr["object"],
                                confidence=0.95,
                            )
                        )
                    matched.append(
                        KnowledgeTriple(
                            subject="Zzzzqxmv",
                            relation="ACHIEVES",
                            object="xqzvphrm ungrounded fabricated",
                            confidence=0.75,
                        )
                    )
                    break
            if not matched:
                matched.append(
                    KnowledgeTriple(
                        subject="Transformer",
                        relation="USES",
                        object="multi-head self-attention",
                        confidence=0.9,
                    )
                )
            return TripleListOutput(triples=matched), {"attempts": 1, "repaired": False}

        class _FakeTripleCE(FakeCrossEncoder):
            def predict(self, pairs):
                pair_list = list(pairs)
                base = super().predict(pair_list)
                return _ScoreArray(
                    [
                        -4.0 if "xqzvphrm" in q.lower() else s
                        for (q, _), s in zip(pair_list, base, strict=True)
                    ]
                )

        fake_ce = _FakeTripleCE()
        ollama_client.structured_chat = _fake_structured  # type: ignore[method-assign]
        verifier.score_pairs = lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]  # type: ignore[assignment]
        model_label = "FakeOllama + FakeCrossEncoder"
    else:
        model_label = f"{settings.OLLAMA_MODEL} + {settings.RERANKER_MODEL_NAME}"

    before_metrics: list[dict[str, float]] = []
    after_metrics: list[dict[str, float]] = []
    latencies: list[float] = []
    kept_counts: list[int] = []
    removed_counts: list[int] = []

    try:
        for row in gold_rows:
            pid = row["paper_id"]
            paper = papers[pid]
            gold = row["gold_triples"]
            sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
            chunks = [
                {"text": ch["text"], "page": ch.get("page", 1), "chunk_id": ch.get("chunk_id", "")}
                for ch in paper["chunks"]
            ]
            entities = {
                "models": [paper["title"].split(":")[0]],
                "datasets": [],
                "metrics": [],
                "methods": [],
            }

            t0 = time.perf_counter()
            raw_triples = await stages.extract_triples(
                sections, entities, model=settings.OLLAMA_MODEL
            )
            all_triples = verifier.filter_triples(raw_triples, chunks)
            supported = [t for t in all_triples if t.get("is_supported")]
            latencies.append((time.perf_counter() - t0) * 1000.0)

            kept_counts.append(len(supported))
            removed_counts.append(len(all_triples) - len(supported))
            before_metrics.append(triple_precision_recall_f1(raw_triples, gold))
            after_metrics.append(triple_precision_recall_f1(supported, gold))
    finally:
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    agg = {
        "before_filter": {
            "precision": mean(m["precision"] for m in before_metrics),
            "recall": mean(m["recall"] for m in before_metrics),
            "f1": mean(m["f1"] for m in before_metrics),
        },
        "after_filter": {
            "precision": mean(m["precision"] for m in after_metrics),
            "recall": mean(m["recall"] for m in after_metrics),
            "f1": mean(m["f1"] for m in after_metrics),
            "avg_kept": mean(kept_counts),
            "avg_removed": mean(removed_counts),
        },
        "latency_ms": mean(latencies),
    }
    rows = [
        [
            "before_filter",
            f"{agg['before_filter']['precision']:.3f}",
            f"{agg['before_filter']['recall']:.3f}",
            f"{agg['before_filter']['f1']:.3f}",
            "-",
            f"{agg['latency_ms']:.1f}",
        ],
        [
            "after_filter",
            f"{agg['after_filter']['precision']:.3f}",
            f"{agg['after_filter']['recall']:.3f}",
            f"{agg['after_filter']['f1']:.3f}",
            f"{agg['after_filter']['avg_removed']:.2f}",
            f"{agg['latency_ms']:.1f}",
        ],
    ]
    return {
        "metadata": build_provenance_metadata(
            suite="triples",
            mode=mode,
            seed=seed,
            extra={"model": model_label, "paper_count": len(gold_rows)},
        ),
        "metrics": agg,
        "markdown": format_markdown_table(
            ["Stage", "Precision", "Recall", "F1", "Avg Removed", "Latency (ms)"],
            rows,
        ),
    }
