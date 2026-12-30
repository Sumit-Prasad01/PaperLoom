"""Triple extraction & entity canonicalization runner (Phase 18)."""

from __future__ import annotations

import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    _str_similarity,
    build_provenance_metadata,
    format_markdown_table,
    mean,
    triple_precision_recall_f1,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import (
    RELATION_ALIASES,
    VALID_RELATIONS,
    ExtractedEntities,
    KnowledgeTriple,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import ollama_client
from src.research_intelligence_system.knowledge_graph.canonicalize import (
    canonicalize_entities,
    canonicalize_triples,
    evaluate_alias_pairs,
)
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from tests.fakes import FakeCrossEncoder, _ScoreArray


def _per_relation_stats(
    runs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> tuple[dict[str, dict[str, float]], str]:
    counts: dict[str, dict[str, int]] = {}

    def _norm(rel: str) -> str:
        up = str(rel or "").strip().upper()
        return RELATION_ALIASES.get(up, up)

    for pred, gold in runs:
        matched_gold: set[int] = set()
        for p in pred:
            pr = _norm(p.get("relation", ""))
            ps = str(p.get("subject") or "").lower()
            po = str(p.get("object") or "").lower()
            bucket = counts.setdefault(pr, {"tp": 0, "fp": 0, "fn": 0})
            hit_idx = -1
            for gi, g in enumerate(gold):
                if gi in matched_gold or _norm(g.get("relation", "")) != pr:
                    continue
                if (
                    _str_similarity(ps, str(g.get("subject") or "").lower()) >= 0.72
                    and _str_similarity(po, str(g.get("object") or "").lower()) >= 0.60
                ):
                    hit_idx = gi
                    break
            if hit_idx >= 0:
                matched_gold.add(hit_idx)
                bucket["tp"] += 1
            else:
                bucket["fp"] += 1
        for gi, g in enumerate(gold):
            if gi not in matched_gold:
                gr = _norm(g.get("relation", ""))
                counts.setdefault(gr, {"tp": 0, "fp": 0, "fn": 0})["fn"] += 1

    out: dict[str, dict[str, float]] = {}
    rows: list[list[str]] = []
    for rel in sorted(counts):
        c = counts[rel]
        prec = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
        rec = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        out[rel] = {
            "tp": float(c["tp"]),
            "fp": float(c["fp"]),
            "fn": float(c["fn"]),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        rows.append(
            [
                rel,
                str(c["tp"]),
                str(c["fp"]),
                str(c["fn"]),
                f"{prec:.3f}",
                f"{rec:.3f}",
                f"{f1:.3f}",
            ]
        )
    md = format_markdown_table(["Relation", "TP", "FP", "FN", "Precision", "Recall", "F1"], rows)
    return out, md


async def run_triple_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    gold_rows = load_jsonl("triples_gold.jsonl", limit=limit)
    alias_pairs = load_jsonl("aliases_gold.jsonl")
    alias_metrics = evaluate_alias_pairs(alias_pairs)

    orig_struct = ollama_client.structured_chat
    orig_score_pairs = verifier.score_pairs

    if mode == "fake":

        async def _fake_structured(prompt: str, schema: Any, **_kw: Any):
            if schema is ExtractedEntities:
                return ExtractedEntities(
                    models=["Transformer"],
                    datasets=["WMT14"],
                    metrics=["BLEU"],
                    methods=["self-attention"],
                ), {"attempts": 1, "repaired": False}
            matched: list[KnowledgeTriple] = []
            for p in papers.values():
                if p["title"].split(":")[0].lower() in prompt.lower():
                    for tr in p.get("graph_triples", []):
                        raw_rel = str(tr["relation"]).upper()
                        rel = RELATION_ALIASES.get(raw_rel, raw_rel)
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
    after_runs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    latencies: list[float] = []
    kept_counts: list[int] = []
    removed_counts: list[int] = []

    try:
        for row in gold_rows:
            pid = row["paper_id"]
            paper = papers[pid]
            gold = [
                {
                    **g,
                    "relation": RELATION_ALIASES.get(
                        str(g.get("relation", "")).upper(), str(g.get("relation", "")).upper()
                    ),
                }
                for g in row["gold_triples"]
            ]
            sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
            chunks = [
                {"text": ch["text"], "page": ch.get("page", 1), "chunk_id": ch.get("chunk_id", "")}
                for ch in paper["chunks"]
            ]

            t0 = time.perf_counter()
            if mode == "live":
                raw_entities = await stages.extract_entities(sections, model=settings.OLLAMA_MODEL)
            else:
                raw_entities = await stages.extract_entities(sections, model=settings.OLLAMA_MODEL)
            entities, _, alias_lookup = canonicalize_entities(raw_entities)
            raw_triples = await stages.extract_triples(
                sections,
                entities,
                model=settings.OLLAMA_MODEL,
                alias_lookup=alias_lookup,
            )
            raw_triples = canonicalize_triples(raw_triples, alias_lookup)
            known = [
                str(e)
                for k in ("models", "datasets", "metrics", "methods", "tasks")
                for e in (entities.get(k) or [])
            ]
            all_triples = verifier.filter_triples(raw_triples, chunks, known_entities=known)
            supported = [t for t in all_triples if t.get("is_supported")]
            latencies.append((time.perf_counter() - t0) * 1000.0)

            kept_counts.append(len(supported))
            removed_counts.append(len(all_triples) - len(supported))
            before_metrics.append(triple_precision_recall_f1(raw_triples, gold))
            after_metrics.append(triple_precision_recall_f1(supported, gold))
            after_runs.append((supported, gold))
    finally:
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    per_rel, per_rel_md = _per_relation_stats(after_runs)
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
        "per_relation": per_rel,
        "alias_canonicalization": alias_metrics,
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
            extra={
                "model": model_label,
                "paper_count": len(gold_rows),
                "triple_threshold": settings.VERIFIER_TRIPLE_THRESHOLD,
            },
        ),
        "metrics": agg,
        "per_relation_markdown": per_rel_md,
        "alias_metrics": alias_metrics,
        "markdown": format_markdown_table(
            ["Stage", "Precision", "Recall", "F1", "Avg Removed", "Latency (ms)"],
            rows,
        ),
    }
