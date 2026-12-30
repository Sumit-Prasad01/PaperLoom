"""Historical validation benchmark for Phase 19 research-gap link scoring.

Uses `artifacts/corpus/manifest.csv` (85 downloaded KG/GNN PDFs spanning 2018-2024):
- For each temporal split year T in {2019, 2020, 2021, 2022, 2023}:
  - Builds graph G_T strictly from papers with `year <= T`.
  - Candidate pool = missing (model/method, dataset/task) pairs with both endpoints in G_T
    and no edge in G_T.
  - Ground-truth future fills = pairs appearing in the same sentence (outside References)
    of papers published in `year == T + 1`.
- Compares `random`, `naive_missing`, `preferential_attachment`, `adamic_adar`,
  `hybrid_low_pa`, and `hybrid_plausibility` with fold-level bootstrap CIs.
- Fails fast in `--mode live` when `manifest.csv` is missing instead of substituting fake data.
"""

from __future__ import annotations

import asyncio
import csv
import random
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
)
from src.research_intelligence_system.knowledge_graph.gap_scoring import (
    build_adjacency,
    is_domain_compatible,
    score_plausibility,
)
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MANIFEST_PATH = Path("artifacts/corpus/manifest.csv")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_REF_HEADER_RE = re.compile(r"^\s*(?:\d+\.?\s+)?(?:references|bibliography)\s*$", re.I | re.M)

_MODELS: dict[str, str] = {
    "transe": "TransE",
    "transh": "TransH",
    "transr": "TransR",
    "transd": "TransD",
    "distmult": "DistMult",
    "complex": "ComplEx",
    "rotate": "RotatE",
    "conve": "ConvE",
    "convkb": "ConvKB",
    "tucker": "TuckER",
    "simple": "SimplE",
    "quate": "QuatE",
    "hake": "HAKE",
    "boxe": "BoxE",
    "boxte": "BoxTE",
    "lineare": "LineaRE",
    "r-gcn": "R-GCN",
    "rgcn": "R-GCN",
    "compgcn": "CompGCN",
    "gcn": "GCN",
    "gat": "GAT",
    "node2vec": "Node2Vec",
    "deepwalk": "DeepWalk",
    "mde": "MDE",
    "bert": "BERT",
    "gpt": "GPT",
    "t5": "T5",
    "llm": "LLM",
}

_TARGETS: dict[str, str] = {
    "fb15k-237": "FB15k-237",
    "fb15k": "FB15k",
    "wn18rr": "WN18RR",
    "wn18": "WN18",
    "yago3-10": "YAGO3-10",
    "yago": "YAGO",
    "nell-995": "NELL-995",
    "kinship": "Kinship",
    "umls": "UMLS",
    "dbpedia": "DBpedia",
    "wikidata": "Wikidata",
    "freebase": "Freebase",
    "wordnet": "WordNet",
    "icews14": "ICEWS14",
    "icews05-15": "ICEWS05-15",
    "gdelt": "GDELT",
    "dbp15k": "DBP15K",
    "dwy100k": "DWY100K",
    "link prediction": "Link Prediction",
    "entity alignment": "Entity Alignment",
    "knowledge graph completion": "Knowledge Graph Completion",
    "question answering": "Question Answering",
    "recommendation": "Recommendation",
    "node classification": "Node Classification",
}

_MODEL_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in _MODELS), key=len, reverse=True)) + r")\b",
    re.I,
)
_TARGET_RE = re.compile(
    r"\b(" + "|".join(sorted((re.escape(k) for k in _TARGETS), key=len, reverse=True)) + r")\b",
    re.I,
)


def _extract_pdf_pairs_and_snippets(
    pdf_path: Path, max_pages: int = 10
) -> list[tuple[str, str, str]]:
    """Extract sentence-level grounded `(model, target, snippet)` tuples excluding References."""
    import pymupdf

    parts: list[str] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for i in range(min(len(doc), max_pages)):
            txt = doc[i].get_text("text") or ""
            if txt.strip():
                parts.append(txt)
    full_text = "\n".join(parts)
    ref_match = _REF_HEADER_RE.search(full_text)
    if ref_match:
        full_text = full_text[: ref_match.start()]

    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str, str]] = []
    for sent in _SENT_SPLIT_RE.split(full_text):
        clean = " ".join(sent.split())
        if len(clean) < 25 or len(clean) > 600:
            continue
        ms = {_MODELS[m.lower()] for m in _MODEL_RE.findall(clean) if m.lower() in _MODELS}
        ts = {_TARGETS[t.lower()] for t in _TARGET_RE.findall(clean) if t.lower() in _TARGETS}
        if not ms or not ts:
            continue
        for m in ms:
            for t in ts:
                key = (m, t)
                if key not in seen:
                    seen.add(key)
                    out.append((m, t, clean[:240]))
    return out


def _load_temporal_corpus_graph(
    manifest_path: Path,
    *,
    limit: int | None = None,
) -> tuple[dict[int, set[tuple[str, str]]], dict[tuple[int, str, str], str], int]:
    """Build year-indexed `(model, target)` edge sets & evidence snippets from local PDFs."""
    edges_by_year: dict[int, set[tuple[str, str]]] = defaultdict(set)
    snippets: dict[tuple[int, str, str], str] = {}
    paper_count = 0

    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if limit is not None:
        rows = rows[: max(1, int(limit))]

    for row in rows:
        raw_yr = str(row.get("year") or "").strip()
        raw_pdf = (row.get("pdf_path") or "").replace("\\", "/").strip()
        if not raw_yr.isdigit() or not raw_pdf:
            continue
        pdf_path = Path(raw_pdf)
        if not pdf_path.exists():
            continue
        year = int(raw_yr)
        paper_count += 1
        try:
            for m, t, snip in _extract_pdf_pairs_and_snippets(pdf_path):
                edges_by_year[year].add((m, t))
                snippets.setdefault((year, m, t), snip)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[GAP_EVAL] skipped {pdf_path}: {exc}")
    return dict(edges_by_year), snippets, paper_count


def _build_fake_temporal_graph() -> tuple[
    dict[int, set[tuple[str, str]]], dict[tuple[int, str, str], str], int
]:
    """Deterministic multi-year KG benchmark for CI `--mode fake`."""
    edges = {
        2019: {
            ("TransE", "FB15k-237"),
            ("TransE", "WN18RR"),
            ("DistMult", "FB15k-237"),
            ("DistMult", "WN18RR"),
            ("ComplEx", "FB15k-237"),
            ("RotatE", "FB15k-237"),
            ("RotatE", "Link Prediction"),
            ("TuckER", "FB15k-237"),
        },
        2020: {
            ("ComplEx", "WN18RR"),
            ("RotatE", "WN18RR"),
            ("TuckER", "WN18RR"),
            ("CompGCN", "FB15k-237"),
            ("CompGCN", "WN18RR"),
            ("TransE", "Link Prediction"),
        },
        2021: {
            ("CompGCN", "Link Prediction"),
            ("HAKE", "FB15k-237"),
            ("HAKE", "WN18RR"),
            ("ComplEx", "Link Prediction"),
            ("DistMult", "Link Prediction"),
        },
    }
    snips = {
        (y, m, t): f"We evaluate {m} on {t} for link prediction benchmarks."
        for y, pair_set in edges.items()
        for m, t in pair_set
    }
    return edges, snips, 6


def _rank_metrics(
    ranked_pairs: list[tuple[str, str]], truth: set[tuple[str, str]]
) -> dict[str, float]:
    if not ranked_pairs or not truth:
        return {"p@5": 0.0, "p@10": 0.0, "hits@10": 0.0, "mrr": 0.0}
    top5 = ranked_pairs[:5]
    top10 = ranked_pairs[:10]
    p5 = sum(1 for p in top5 if p in truth) / float(min(5, len(top5)))
    p10 = sum(1 for p in top10 if p in truth) / float(min(10, len(top10)))
    hits10 = 1.0 if any(p in truth for p in top10) else 0.0
    mrr = 0.0
    for idx, p in enumerate(ranked_pairs, start=1):
        if p in truth:
            mrr = 1.0 / float(idx)
            break
    return {"p@5": p5, "p@10": p10, "hits@10": hits10, "mrr": mrr}


def _evaluate_folds(
    edges_by_year: dict[int, set[tuple[str, str]]],
    seed: int = 42,
    n_resamples: int = 1000,
) -> tuple[
    dict[str, dict[str, float]],
    dict[str, dict[str, dict[str, float]]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[int, str, str]],
]:
    years = sorted(edges_by_year.keys())
    methods = (
        "random",
        "naive_missing",
        "preferential_attachment",
        "adamic_adar",
        "hybrid_low_pa",
        "hybrid_plausibility",
    )
    accum: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    fold_groups: list[str] = []
    fold_rows: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    verified_hits_pool: list[tuple[int, str, str]] = []
    rng = random.Random(seed)

    for split_year in years[:-1]:
        next_year = split_year + 1
        if next_year not in edges_by_year:
            continue
        hist_edges: set[tuple[str, str]] = set()
        for y in years:
            if y <= split_year:
                hist_edges |= edges_by_year[y]
        models = sorted({m for m, _ in hist_edges})
        targets = sorted({t for _, t in hist_edges})
        future_new = {
            (m, t)
            for m, t in edges_by_year[next_year]
            if (m, t) not in hist_edges and m in models and t in targets
        }
        candidates = [
            (m, t)
            for m in models
            for t in targets
            if (m, t) not in hist_edges and is_domain_compatible(m, t)[0]
        ]
        if not candidates or not future_new:
            continue

        adj = build_adjacency([{"source": m, "target": t} for m, t in hist_edges])
        fold_groups.append(str(next_year))

        rand_runs = []
        for _ in range(50):
            perm = list(candidates)
            rng.shuffle(perm)
            rand_runs.append(_rank_metrics(perm, future_new))
        rand_avg = {k: sum(r[k] for r in rand_runs) / float(len(rand_runs)) for k in rand_runs[0]}
        accum["random"].append(rand_avg)
        per_item.append(
            {
                "item_id": f"fold-{next_year}",
                "paper_id": f"fold-{next_year}",
                "config": "random",
                "scores": {k: round(v, 4) for k, v in rand_avg.items()},
            }
        )

        naive = sorted(candidates)
        naive_res = _rank_metrics(naive, future_new)
        accum["naive_missing"].append(naive_res)
        per_item.append(
            {
                "item_id": f"fold-{next_year}",
                "paper_id": f"fold-{next_year}",
                "config": "naive_missing",
                "scores": {k: round(v, 4) for k, v in naive_res.items()},
            }
        )

        for method_key, scorer_name in (
            ("preferential_attachment", "preferential_attachment"),
            ("adamic_adar", "adamic_adar"),
            ("hybrid_low_pa", "hybrid_low_pa"),
            ("hybrid_plausibility", "hybrid"),
        ):
            scored = [
                (score_plausibility(m, t, adj, method=scorer_name)[0], m, t) for m, t in candidates
            ]
            scored.sort(key=lambda x: (-x[0], x[1].lower(), x[2].lower()))
            ranked_pairs = [(m, t) for _, m, t in scored]
            m_res = _rank_metrics(ranked_pairs, future_new)
            accum[method_key].append(m_res)
            per_item.append(
                {
                    "item_id": f"fold-{next_year}",
                    "paper_id": f"fold-{next_year}",
                    "config": method_key,
                    "scores": {k: round(v, 4) for k, v in m_res.items()},
                }
            )
            if method_key == "hybrid_plausibility":
                for m, t in ranked_pairs[:10]:
                    if (m, t) in future_new:
                        verified_hits_pool.append((next_year, m, t))

        fold_rows.append(
            {
                "train_through": split_year,
                "test_year": next_year,
                "train_edges": len(hist_edges),
                "candidates": len(candidates),
                "future_new_edges": len(future_new),
                "hybrid_p@10": round(accum["hybrid_plausibility"][-1]["p@10"], 4),
                "random_p@10": round(accum["random"][-1]["p@10"], 4),
            }
        )

    summary: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    for m in methods:
        rows = accum[m]
        if not rows:
            summary[m] = {"p@5": 0.0, "p@10": 0.0, "hits@10": 0.0, "mrr": 0.0}
            cis[m] = {}
        else:
            summary[m] = {}
            cis[m] = {}
            for k in ("p@5", "p@10", "hits@10", "mrr"):
                c = cluster_bootstrap_ci(
                    [r[k] for r in rows], fold_groups, n_resamples=n_resamples, seed=seed
                )
                summary[m][k] = c["mean"]
                cis[m][k] = c
    return summary, cis, fold_rows, per_item, verified_hits_pool


def _load_or_fake(
    mode: str, manifest_path: Path, limit: int | None
) -> tuple[dict[int, set[tuple[str, str]]], dict[tuple[int, str, str], str], int]:
    if mode == "live":
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"Live gap eval requires corpus manifest at {manifest_path}; refusing fake fallback."
            )
        return _load_temporal_corpus_graph(manifest_path, limit=limit)
    return _build_fake_temporal_graph()


async def run_gap_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    """Run chronological historical gap-validation across local corpus papers."""
    reset_pytorch_peak_vram()
    t0 = time.perf_counter()
    edges_by_year, snippets, paper_count = await asyncio.to_thread(
        _load_or_fake, mode, manifest_path, limit
    )

    summary, cis, folds, per_item, hits_pool = _evaluate_folds(
        edges_by_year, seed=seed, n_resamples=n_resamples
    )

    verifier_check: dict[str, Any] = {"checked": 0, "verified": 0, "rate": None}

    if mode == "live" and hits_pool:
        from src.research_intelligence_system.config.settings import settings
        from src.research_intelligence_system.rag.verifier import verify_claims

        sample_hits = hits_pool[:15]
        verified_count = 0
        for yr, m, t in sample_hits:
            snip = snippets.get((yr, m, t), "")
            if not snip:
                continue
            claim = f"{m} is evaluated on or applied to {t}."
            rows, ok = verify_claims(
                [claim],
                [{"text": snip, "page": 1, "chunk_id": f"{yr}_{m}_{t}"}],
                threshold=float(settings.VERIFIER_GAP_THRESHOLD),
            )
            if ok and rows:
                verifier_check["checked"] += 1
                if rows[0]["is_supported"]:
                    verified_count += 1
        if verifier_check["checked"] > 0:
            verifier_check["verified"] = verified_count
            verifier_check["rate"] = round(verified_count / float(verifier_check["checked"]), 4)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    vram_mb = sample_gpu_vram_mb()
    md_lines = [
        "| Method | Precision@5 (95% CI) | Precision@10 (95% CI) | Hits@10 | MRR (95% CI) |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for m_key, m_vals in summary.items():
        c = cis.get(m_key) or {}
        p5_s = (
            format_ci(c["p@5"]["mean"], c["p@5"]["ci_low"], c["p@5"]["ci_high"])
            if "p@5" in c
            else f"{m_vals['p@5']:.3f}"
        )
        p10_s = (
            format_ci(c["p@10"]["mean"], c["p@10"]["ci_low"], c["p@10"]["ci_high"])
            if "p@10" in c
            else f"{m_vals['p@10']:.3f}"
        )
        mrr_s = (
            format_ci(c["mrr"]["mean"], c["mrr"]["ci_low"], c["mrr"]["ci_high"])
            if "mrr" in c
            else f"{m_vals['mrr']:.3f}"
        )
        md_lines.append(f"| {m_key} | {p5_s} | {p10_s} | {m_vals['hits@10']:.3f} | {mrr_s} |")

    fold_md_lines = [
        "| Train ≤ | Test Year | Train Edges | Candidates | Future New Edges | Random P@10 | Hybrid P@10 |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for fr in folds:
        fold_md_lines.append(
            f"| {fr['train_through']} | {fr['test_year']} | {fr['train_edges']} | "
            f"{fr['candidates']} | {fr['future_new_edges']} | "
            f"{fr['random_p@10']:.3f} | {fr['hybrid_p@10']:.3f} |"
        )

    return {
        "metadata": build_provenance_metadata(
            suite="gaps",
            mode=mode,
            seed=seed,
            split="temporal",
            extra={
                "paper_count": paper_count,
                "fold_count": len(folds),
                "years": sorted(edges_by_year.keys()),
                "bootstrap_resamples": n_resamples,
                "vram_mb": vram_mb,
                "extractor_note": "sentence_cooccurrence_no_negation_guard",
            },
        ),
        "metrics": {
            "methods": summary,
            "folds": folds,
            "verifier_confirmation": verifier_check,
            "latency_ms": elapsed_ms,
        },
        "confidence_intervals": cis,
        "per_item": per_item,
        "folds_markdown": "\n".join(fold_md_lines),
        "markdown": "\n".join(md_lines),
    }
