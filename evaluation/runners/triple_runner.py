"""Triple extraction, Neo4j-virtual EVALUATED_ON materialization & negative-label calibration."""

from __future__ import annotations

import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    format_markdown_table,
    fuzzy_triple_match,
    mean,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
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
    parse_achieves_object,
)
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from src.research_intelligence_system.utils.observability import begin_stage_usage, end_stage_usage
from tests.fakes import FakeCrossEncoder, _ScoreArray

_SWEEP_THRESHOLDS: tuple[float, ...] = (0.35, 0.45, 0.55, 0.65, 0.75, 0.85)


def _norm_rel(rel: str) -> str:
    up = str(rel or "").strip().upper().replace("-", "_").replace(" ", "_")
    return RELATION_ALIASES.get(up, up)


def _materialize_evaluated_on(triples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Mirror `Neo4jService.create_triples_batch` materialization of `ACHIEVES` -> `EVALUATED_ON`."""
    out = list(triples)
    seen = {
        (
            str(t.get("subject") or "").lower(),
            _norm_rel(str(t.get("relation") or "")),
            str(t.get("object") or "").lower(),
        )
        for t in out
    }
    for t in triples:
        if _norm_rel(str(t.get("relation") or "")) != "ACHIEVES":
            continue
        parsed = parse_achieves_object(str(t.get("object") or ""))
        if not parsed:
            continue
        key = (
            str(t.get("subject") or "").lower(),
            "EVALUATED_ON",
            parsed["dataset"].lower(),
        )
        if key not in seen:
            seen.add(key)
            out.append(
                {
                    **t,
                    "relation": "EVALUATED_ON",
                    "object": parsed["dataset"],
                    "metric": parsed["metric"],
                    "score": parsed["score"],
                    "materialized": True,
                }
            )
    return out


def _per_relation_stats(
    runs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]],
) -> tuple[dict[str, dict[str, float]], str]:
    """Compute per-relation TP/FP/FN using the SAME `fuzzy_triple_match` as headline metrics."""
    counts: dict[str, dict[str, int]] = {}
    for pred, gold in runs:
        matched_gold: set[int] = set()
        for p in pred:
            pr = _norm_rel(str(p.get("relation") or ""))
            bucket = counts.setdefault(pr, {"tp": 0, "fp": 0, "fn": 0})
            hit_idx = -1
            for gi, g in enumerate(gold):
                if gi in matched_gold:
                    continue
                if fuzzy_triple_match(p, g):
                    hit_idx = gi
                    break
            if hit_idx >= 0:
                matched_gold.add(hit_idx)
                bucket["tp"] += 1
            else:
                bucket["fp"] += 1
        for gi, g in enumerate(gold):
            if gi not in matched_gold:
                gr = _norm_rel(str(g.get("relation") or ""))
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


def _sweep_thresholds(
    labeled_scores: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    sweep: list[dict[str, Any]] = []
    rows: list[list[str]] = []
    pos_total = sum(1 for x in labeled_scores if x["is_gold_positive"])
    neg_total = sum(1 for x in labeled_scores if not x["is_gold_positive"])

    for thr in _SWEEP_THRESHOLDS:
        tp = fp = fn = tn = 0
        for item in labeled_scores:
            keep = (item["score"] >= thr) and (not item["checks_failed"])
            if item["is_gold_positive"]:
                if keep:
                    tp += 1
                else:
                    fn += 1
            else:
                if keep:
                    fp += 1
                else:
                    tn += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / pos_total if pos_total else 0.0
        spec = tn / neg_total if neg_total else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
        rec_row = {
            "threshold": thr,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(prec, 4),
            "pos_keep_rate": round(rec, 4),
            "neg_reject_rate": round(spec, 4),
            "f1": round(f1, 4),
        }
        sweep.append(rec_row)
        rows.append(
            [
                f"{thr:.2f}",
                f"{prec:.3f}",
                f"{rec:.3f}",
                f"{spec:.3f}",
                f"{f1:.3f}",
                f"{tp}/{fp}/{fn}/{tn}",
            ]
        )
    md = format_markdown_table(
        ["Threshold", "Precision", "Pos Keep (Recall)", "Neg Reject (Spec)", "F1", "TP/FP/FN/TN"],
        rows,
    )
    return sweep, md


async def run_triple_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
    split: str = "all",
    n_resamples: int = 1000,
) -> dict[str, Any]:
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    gold_rows = load_jsonl("triples_gold.jsonl", limit=limit, split=split)
    alias_pairs = load_jsonl("aliases_gold.jsonl", split=split)
    alias_metrics = evaluate_alias_pairs(alias_pairs)
    reset_pytorch_peak_vram()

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
                        rel = _norm_rel(str(tr["relation"]))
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
                        -4.0
                        if any(
                            tok in q.lower()
                            for tok in (
                                "xqzvphrm",
                                "imagenet-1k",
                                "jft-300m",
                                "gpt-4",
                                "lstm",
                                "pubmed abstracts",
                                "roberta-large rationale",
                                "bart-large generator",
                            )
                        )
                        else s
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
    mat_metrics: list[dict[str, float]] = []
    after_runs: list[tuple[list[dict[str, Any]], list[dict[str, Any]]]] = []
    groups: list[str] = []
    latencies: list[float] = []
    tokens_list: list[float] = []
    kept_counts: list[int] = []
    removed_counts: list[int] = []
    labeled_probe: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []

    try:
        for row in gold_rows:
            pid = str(row["paper_id"])
            paper = papers[pid]
            gold = [
                {**g, "relation": _norm_rel(str(g.get("relation", "")))}
                for g in row["gold_triples"]
            ]
            negatives = [
                {**n, "relation": _norm_rel(str(n.get("relation", "")))}
                for n in (row.get("negative_triples") or [])
            ]
            sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
            chunks = [
                {"text": ch["text"], "page": ch.get("page", 1), "chunk_id": ch.get("chunk_id", "")}
                for ch in paper["chunks"]
            ]

            tok_handle = begin_stage_usage()
            t0 = time.perf_counter()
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
            materialized = _materialize_evaluated_on(supported)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            usage = end_stage_usage(tok_handle)
            toks = float(usage.get("total_tokens") or 0.0)

            # Score labeled positive + negative triples for threshold calibration.
            probe_items = [(g, True) for g in gold] + [(n, False) for n in negatives]
            if probe_items:
                probe_claims = [
                    verifier.verbalize_triple(t["subject"], t["relation"], t["object"])
                    for t, _ in probe_items
                ]
                probe_rows, ok = verifier.verify_claims(
                    probe_claims,
                    chunks,
                    threshold=float(settings.VERIFIER_TRIPLE_THRESHOLD),
                    known_entities=known,
                )
                if ok:
                    for (t_obj, is_pos), vr in zip(probe_items, probe_rows, strict=True):
                        labeled_probe.append(
                            {
                                "paper_id": pid,
                                "subject": t_obj["subject"],
                                "relation": t_obj["relation"],
                                "object": t_obj["object"],
                                "is_gold_positive": is_pos,
                                "error_type": t_obj.get("error_type"),
                                "score": vr["score"],
                                "checks_failed": vr["checks_failed"],
                            }
                        )

            bm = triple_precision_recall_f1(raw_triples, gold)
            am = triple_precision_recall_f1(supported, gold)
            mm = triple_precision_recall_f1(materialized, gold)
            before_metrics.append(bm)
            after_metrics.append(am)
            mat_metrics.append(mm)
            after_runs.append((supported, gold))
            groups.append(pid)
            latencies.append(lat_ms)
            tokens_list.append(toks)
            kept_counts.append(len(supported))
            removed_counts.append(len(all_triples) - len(supported))
            per_item.append(
                {
                    "item_id": pid,
                    "paper_id": pid,
                    "config": "after_filter",
                    "kept_count": len(supported),
                    "removed_count": len(all_triples) - len(supported),
                    "rejected_triples": [
                        {
                            "subject": t.get("subject"),
                            "relation": t.get("relation"),
                            "object": t.get("object"),
                            "reason": t.get("rejected_reason"),
                        }
                        for t in all_triples
                        if not t.get("is_supported")
                    ],
                    "scores": {
                        "precision": am["precision"],
                        "recall": am["recall"],
                        "f1": am["f1"],
                        "materialized_f1": mm["f1"],
                        "latency_ms": round(lat_ms, 2),
                        "tokens": toks,
                    },
                }
            )
    finally:
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    per_rel, per_rel_md = _per_relation_stats(after_runs)
    sweep, sweep_md = _sweep_thresholds(labeled_probe)

    after_p_ci = cluster_bootstrap_ci(
        [m["precision"] for m in after_metrics], groups, n_resamples=n_resamples, seed=seed
    )
    after_r_ci = cluster_bootstrap_ci(
        [m["recall"] for m in after_metrics], groups, n_resamples=n_resamples, seed=seed
    )
    after_f1_ci = cluster_bootstrap_ci(
        [m["f1"] for m in after_metrics], groups, n_resamples=n_resamples, seed=seed
    )
    mat_f1_ci = cluster_bootstrap_ci(
        [m["f1"] for m in mat_metrics], groups, n_resamples=n_resamples, seed=seed
    )

    agg: dict[str, Any] = {
        "before_filter": {
            "precision": mean(m["precision"] for m in before_metrics),
            "recall": mean(m["recall"] for m in before_metrics),
            "f1": mean(m["f1"] for m in before_metrics),
        },
        "after_filter": {
            "precision": after_p_ci["mean"],
            "recall": after_r_ci["mean"],
            "f1": after_f1_ci["mean"],
            "avg_kept": mean(kept_counts),
            "avg_removed": mean(removed_counts),
        },
        "after_filter_materialized": {
            "precision": mean(m["precision"] for m in mat_metrics),
            "recall": mean(m["recall"] for m in mat_metrics),
            "f1": mat_f1_ci["mean"],
        },
        "per_relation": per_rel,
        "threshold_sweep": sweep,
        "alias_canonicalization": alias_metrics,
        "avg_tokens": mean(tokens_list),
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
            format_ci(after_p_ci["mean"], after_p_ci["ci_low"], after_p_ci["ci_high"]),
            format_ci(after_r_ci["mean"], after_r_ci["ci_low"], after_r_ci["ci_high"]),
            format_ci(after_f1_ci["mean"], after_f1_ci["ci_low"], after_f1_ci["ci_high"]),
            f"{agg['after_filter']['avg_removed']:.2f}",
            f"{agg['latency_ms']:.1f}",
        ],
        [
            "after_filter_materialized",
            f"{agg['after_filter_materialized']['precision']:.3f}",
            f"{agg['after_filter_materialized']['recall']:.3f}",
            format_ci(mat_f1_ci["mean"], mat_f1_ci["ci_low"], mat_f1_ci["ci_high"]),
            f"{agg['after_filter']['avg_removed']:.2f}",
            f"{agg['latency_ms']:.1f}",
        ],
    ]
    vram_mb = sample_gpu_vram_mb()
    return {
        "metadata": build_provenance_metadata(
            suite="triples",
            mode=mode,
            seed=seed,
            split=split,
            extra={
                "model": model_label,
                "paper_count": len(gold_rows),
                "positive_count": sum(1 for x in labeled_probe if x["is_gold_positive"]),
                "negative_count": sum(1 for x in labeled_probe if not x["is_gold_positive"]),
                "triple_threshold": settings.VERIFIER_TRIPLE_THRESHOLD,
                "bootstrap_resamples": n_resamples,
                "vram_mb": vram_mb,
            },
        ),
        "metrics": agg,
        "confidence_intervals": {
            "after_filter": {"precision": after_p_ci, "recall": after_r_ci, "f1": after_f1_ci},
            "after_filter_materialized": {"f1": mat_f1_ci},
        },
        "per_relation_markdown": per_rel_md,
        "threshold_sweep_markdown": sweep_md,
        "alias_metrics": alias_metrics,
        "labeled_probe": labeled_probe,
        "per_item": per_item,
        "markdown": format_markdown_table(
            ["Stage", "Precision", "Recall", "F1", "Avg Removed", "Latency (ms)"],
            rows,
        ),
    }
