"""Evaluation metrics, cluster-bootstrap CIs, agreement stats, VRAM sampling, and provenance."""

from __future__ import annotations

import contextlib
import json
import math
import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from difflib import SequenceMatcher
from typing import Any


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (text or "").lower())


# ── Retrieval Metrics ─────────────────────────────────────────────────────────
def recall_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str] | Sequence[str], k: int
) -> float:
    """Fraction of relevant items present in top-k retrieved items."""
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    hits = len(set(retrieved_ids[:k]) & rel)
    return hits / len(rel)


def mrr(retrieved_ids: Sequence[str], relevant_ids: set[str] | Sequence[str]) -> float:
    """Reciprocal rank of the first relevant item in retrieved_ids."""
    rel = set(relevant_ids)
    if not rel:
        return 0.0
    for idx, item in enumerate(retrieved_ids, start=1):
        if item in rel:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(
    retrieved_ids: Sequence[str], relevant_ids: set[str] | Sequence[str], k: int
) -> float:
    """Binary-relevance Normalized Discounted Cumulative Gain at rank k."""
    rel = set(relevant_ids)
    if not rel or k <= 0:
        return 0.0
    seen: set[str] = set()
    dcg = 0.0
    for idx, item in enumerate(retrieved_ids[:k], start=1):
        if item in rel and item not in seen:
            seen.add(item)
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(rel), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


# ── Token & Summary Metrics ───────────────────────────────────────────────────
def token_f1(prediction: str, reference: str) -> float:
    """Unigram token precision/recall harmonic mean."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    overlap = sum((Counter(pred_toks) & Counter(ref_toks)).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(ref_toks)
    return 2 * prec * rec / (prec + rec)


def rouge_n(prediction: str, reference: str, n: int = 1) -> float:
    """ROUGE-N F1 score (pure Python, deterministic)."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if len(pred_toks) < n or len(ref_toks) < n or n <= 0:
        return 0.0
    pred_ng = Counter(tuple(pred_toks[i : i + n]) for i in range(len(pred_toks) - n + 1))
    ref_ng = Counter(tuple(ref_toks[i : i + n]) for i in range(len(ref_toks) - n + 1))
    overlap = sum((pred_ng & ref_ng).values())
    if overlap == 0:
        return 0.0
    prec = overlap / sum(pred_ng.values())
    rec = overlap / sum(ref_ng.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1 via longest common subsequence (LCS) of tokens."""
    pred_toks = _tokenize(prediction)
    ref_toks = _tokenize(reference)
    if not pred_toks or not ref_toks:
        return 0.0
    m, n = len(pred_toks), len(ref_toks)
    dp = [0] * (n + 1)
    for i in range(1, m + 1):
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            if pred_toks[i - 1] == ref_toks[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    prec = lcs / m
    rec = lcs / n
    return 2 * prec * rec / (prec + rec)


def semantic_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity clamped to [0, 1] as an embedding-based similarity metric."""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    na = math.sqrt(sum(a * a for a in vec_a))
    nb = math.sqrt(sum(b * b for b in vec_b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


# ── Triple Metrics (Fuzzy Entity Matching) ────────────────────────────────────
def _norm_triple_part(val: Any) -> str:
    return re.sub(r"\s+", " ", str(val or "").strip().lower())


def _str_similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(_tokenize(a)), set(_tokenize(b))
    jacc = len(ta & tb) / len(ta | tb) if (ta and tb) else 0.0
    return max(seq, jacc)


def fuzzy_triple_match(pred: dict[str, Any], gold: dict[str, Any], threshold: float = 0.72) -> bool:
    """True when subject, relation, and object match within fuzzy similarity threshold."""
    ps, pr, po = (
        _norm_triple_part(pred.get("subject")),
        _norm_triple_part(pred.get("relation")).replace("-", "_").replace(" ", "_"),
        _norm_triple_part(pred.get("object")),
    )
    gs, gr, go = (
        _norm_triple_part(gold.get("subject")),
        _norm_triple_part(gold.get("relation")).replace("-", "_").replace(" ", "_"),
        _norm_triple_part(gold.get("object")),
    )
    if _str_similarity(ps, gs) < threshold:
        return False
    if _str_similarity(pr, gr) < 0.8:
        return False
    return _str_similarity(po, go) >= threshold


def triple_precision_recall_f1(
    predicted: Sequence[dict[str, Any]],
    gold: Sequence[dict[str, Any]],
    threshold: float = 0.72,
) -> dict[str, float]:
    """Greedy bipartite fuzzy matching returning precision, recall, f1, and counts."""
    if not predicted and not gold:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if not predicted:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": 0,
            "fn": len(gold),
        }
    if not gold:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "f1": 0.0,
            "tp": 0,
            "fp": len(predicted),
            "fn": 0,
        }

    matched_gold: set[int] = set()
    tp = 0
    for pred in predicted:
        for idx, g in enumerate(gold):
            if idx not in matched_gold and fuzzy_triple_match(pred, g, threshold=threshold):
                matched_gold.add(idx)
                tp += 1
                break
    prec = tp / len(predicted)
    rec = tp / len(gold)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": len(predicted) - tp,
        "fn": len(gold) - tp,
    }


def mean(values: Iterable[float]) -> float:
    vals = list(values)
    return round(sum(vals) / len(vals), 4) if vals else 0.0


# ── Uncertainty, Paired Significance & Agreement (Phase 22) ───────────────────
def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] + frac * (sorted_vals[hi] - sorted_vals[lo])


def cluster_bootstrap_ci(
    values: Sequence[float],
    groups: Sequence[str] | None = None,
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, float]:
    """Seeded cluster bootstrap CI (resampling unique groups such as `paper_id`)."""
    vals = [float(v) for v in values]
    n = len(vals)
    if n == 0:
        return {
            "mean": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "n_items": 0.0,
            "n_clusters": 0.0,
            "n_resamples": float(n_resamples),
        }
    obs = sum(vals) / n
    if groups is not None and len(groups) != n:
        raise ValueError("groups length must match values length")

    buckets: dict[str, list[float]] = {}
    if groups is None:
        for i, v in enumerate(vals):
            buckets[str(i)] = [v]
    else:
        for g, v in zip(groups, vals, strict=True):
            buckets.setdefault(str(g), []).append(v)

    cluster_keys = list(buckets.keys())
    k = len(cluster_keys)
    if k <= 1 or n_resamples <= 0:
        r = round(obs, 4)
        return {
            "mean": r,
            "ci_low": r,
            "ci_high": r,
            "n_items": float(n),
            "n_clusters": float(k),
            "n_resamples": float(max(0, n_resamples)),
        }

    rng = random.Random(seed)
    cluster_sums = [sum(buckets[ck]) for ck in cluster_keys]
    cluster_cnts = [len(buckets[ck]) for ck in cluster_keys]
    samples: list[float] = []
    for _ in range(n_resamples):
        tot = 0.0
        cnt = 0
        for _j in range(k):
            idx = rng.randrange(k)
            tot += cluster_sums[idx]
            cnt += cluster_cnts[idx]
        samples.append(tot / cnt if cnt else 0.0)
    samples.sort()
    alpha = (1.0 - ci) / 2.0
    return {
        "mean": round(obs, 4),
        "ci_low": round(_percentile(samples, alpha), 4),
        "ci_high": round(_percentile(samples, 1.0 - alpha), 4),
        "n_items": float(n),
        "n_clusters": float(k),
        "n_resamples": float(n_resamples),
    }


def paired_bootstrap_delta(
    values_a: Sequence[float],
    values_b: Sequence[float],
    groups: Sequence[str] | None = None,
    *,
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired cluster bootstrap for `mean(b) - mean(a)`; flags differences within noise."""
    if len(values_a) != len(values_b):
        raise ValueError("values_a and values_b must have equal length for paired bootstrap")
    diffs = [float(b) - float(a) for a, b in zip(values_a, values_b, strict=True)]
    stats = cluster_bootstrap_ci(diffs, groups=groups, n_resamples=n_resamples, ci=ci, seed=seed)
    within_noise = bool(stats["ci_low"] <= 0.0 <= stats["ci_high"])
    return {
        "delta": stats["mean"],
        "ci_low": stats["ci_low"],
        "ci_high": stats["ci_high"],
        "n_items": int(stats["n_items"]),
        "n_clusters": int(stats["n_clusters"]),
        "n_resamples": int(stats["n_resamples"]),
        "within_noise": within_noise,
        "significant": not within_noise,
    }


def format_ci(mean_val: float, ci_low: float, ci_high: float, digits: int = 3) -> str:
    return f"{mean_val:.{digits}f} [{ci_low:.{digits}f}, {ci_high:.{digits}f}]"


def cohen_kappa(labels_a: Sequence[Any], labels_b: Sequence[Any]) -> dict[str, Any]:
    """Compute accuracy, confusion matrix, and Cohen's kappa between two label lists."""
    if len(labels_a) != len(labels_b):
        raise ValueError("labels_a and labels_b must have equal length")
    n = len(labels_a)
    if n == 0:
        return {"kappa": 0.0, "accuracy": 0.0, "n": 0, "labels": [], "confusion_matrix": {}}
    str_a = [str(x) for x in labels_a]
    str_b = [str(x) for x in labels_b]
    classes = sorted(set(str_a) | set(str_b))
    matrix: dict[str, dict[str, int]] = {c: {c2: 0 for c2 in classes} for c in classes}
    agree = 0
    cnt_a = Counter(str_a)
    cnt_b = Counter(str_b)
    for a, b in zip(str_a, str_b, strict=True):
        matrix[a][b] += 1
        if a == b:
            agree += 1
    po = agree / n
    pe = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in classes)
    kappa = (1.0 if po >= 1.0 - 1e-12 else 0.0) if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return {
        "kappa": round(kappa, 4),
        "accuracy": round(po, 4),
        "n": n,
        "labels": classes,
        "confusion_matrix": matrix,
    }


# ── GPU VRAM Sampling (PyTorch + total device incl. Ollama) ──────────────────
def reset_pytorch_peak_vram() -> None:
    """Reset CUDA peak allocation counter (best-effort, no-op on CPU)."""
    try:
        import torch

        from src.research_intelligence_system.config.settings import settings

        if torch.cuda.is_available() and not settings.FORCE_CPU:
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        return


def sample_gpu_vram_mb() -> dict[str, float]:
    """Return both PyTorch peak allocated VRAM and total device used VRAM (`mem_get_info`)."""
    try:
        import torch

        from src.research_intelligence_system.config.settings import settings

        if not torch.cuda.is_available() or settings.FORCE_CPU:
            return {"pytorch_peak_mb": 0.0, "gpu_used_mb": 0.0, "gpu_total_mb": 0.0}
        pt_peak = torch.cuda.max_memory_allocated() / (1024 * 1024)
        free_b, total_b = torch.cuda.mem_get_info()
        used_mb = (total_b - free_b) / (1024 * 1024)
        return {
            "pytorch_peak_mb": round(pt_peak, 1),
            "gpu_used_mb": round(used_mb, 1),
            "gpu_total_mb": round(total_b / (1024 * 1024), 1),
        }
    except (ImportError, RuntimeError):
        return {"pytorch_peak_mb": 0.0, "gpu_used_mb": 0.0, "gpu_total_mb": 0.0}


def build_provenance_metadata(
    suite: str,
    mode: str,
    seed: int = 42,
    split: str = "all",
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Capture git commit/dirty flag, prompt versions, dataset hashes, config, and library versions."""
    import datetime as dt
    import importlib.metadata
    import platform
    import subprocess
    from pathlib import Path

    commit = "unknown"
    git_dirty = False
    with contextlib.suppress(Exception):
        commit = (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or "unknown"
        )
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        git_dirty = bool(status_out.strip())

    libs: dict[str, str] = {}
    for pkg in (
        "torch",
        "transformers",
        "sentence-transformers",
        "pymupdf",
        "pydantic",
        "qdrant-client",
        "neo4j",
        "docling",
        "networkx",
        "httpx",
    ):
        try:
            libs[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            libs[pkg] = "not-installed"

    prompt_versions: dict[str, str] = {}
    config_snapshot: dict[str, Any] = {}
    with contextlib.suppress(ImportError):
        from src.research_intelligence_system.config.settings import settings
        from src.research_intelligence_system.domain.prompts import PROMPT_VERSIONS

        prompt_versions = dict(PROMPT_VERSIONS)
        config_snapshot = {
            "OLLAMA_MODEL": settings.OLLAMA_MODEL,
            "OLLAMA_EMBEDDING_MODEL": settings.OLLAMA_EMBEDDING_MODEL,
            "OLLAMA_NUM_CTX": settings.OLLAMA_NUM_CTX,
            "RERANKER_MODEL_NAME": settings.RERANKER_MODEL_NAME,
            "CRITIC_MAX_ATTEMPTS": settings.CRITIC_MAX_ATTEMPTS,
            "VERIFIER_SUMMARY_THRESHOLD": settings.VERIFIER_SUMMARY_THRESHOLD,
            "VERIFIER_TRIPLE_THRESHOLD": settings.VERIFIER_TRIPLE_THRESHOLD,
            "VERIFIER_GAP_THRESHOLD": settings.VERIFIER_GAP_THRESHOLD,
            "GRAPHRAG_MAX_COMMUNITIES": settings.GRAPHRAG_MAX_COMMUNITIES,
            "GRAPHRAG_PPR_TOP_K": settings.GRAPHRAG_PPR_TOP_K,
            "QA_CONFIDENCE_ABSTAIN_ENABLED": settings.QA_CONFIDENCE_ABSTAIN_ENABLED,
            "QA_ABSTENTION_THRESHOLD": settings.QA_ABSTENTION_THRESHOLD,
            "FORCE_CPU": settings.FORCE_CPU,
        }

    ds_version = "unknown"
    ds_hashes: dict[str, str] = {}
    manifest_path = Path("evaluation/datasets/manifest.json")
    if manifest_path.exists():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            ds_version = str(manifest.get("schema_version") or "unknown")
            ds_hashes = {
                k: str(v.get("sha256", ""))[:12] for k, v in (manifest.get("files") or {}).items()
            }

    meta: dict[str, Any] = {
        "suite": suite,
        "mode": mode,
        "split": split,
        "seed": seed,
        "git_commit": commit,
        "git_dirty": git_dirty,
        "python": platform.python_version(),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset_schema_version": ds_version,
        "dataset_sha256": ds_hashes,
        "prompt_versions": prompt_versions,
        "config_snapshot": config_snapshot,
        "libraries": libs,
    }
    if extra:
        meta.update(extra)
    return meta


def format_markdown_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Format a clean GFM Markdown table from headers and rows."""
    lines = [
        "| " + " | ".join(str(h) for h in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def fmt_pct(val: float) -> str:
    return f"{val:.3f}"


def fmt_ms(val: float) -> str:
    return f"{val:.1f}"
