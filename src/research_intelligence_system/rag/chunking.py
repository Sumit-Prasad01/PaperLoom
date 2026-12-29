"""Retrieval-quality helpers: contextual chunk headers, MMR deduplication, multi-query variants."""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.research_intelligence_system.utils.text_utils import clean_paper_title

_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "are",
        "was",
        "were",
        "what",
        "how",
        "why",
        "which",
        "who",
        "when",
        "where",
        "does",
        "did",
        "can",
        "could",
        "should",
        "would",
        "about",
        "into",
        "paper",
        "papers",
        "describe",
        "explain",
    }
)


def format_contextual_header(
    source_filename: str = "",
    section: str = "",
    page_number: Optional[int] = None,
) -> str:
    """Format a compact contextual header prepended to embedded text."""
    parts: List[str] = []
    if source_filename:
        parts.append(clean_paper_title(source_filename, default="Paper")[:60])
    if section:
        parts.append(str(section).strip().title())
    if page_number is not None:
        try:
            pnum = int(page_number)
            if pnum >= 1:
                parts.append(f"p. {pnum}")
        except (TypeError, ValueError):
            pass
    return " | ".join(parts)


def prepend_contextual_header(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Prepend `Paper | Section | p. N` header to `text` for higher-signal embeddings."""
    meta = metadata or {}
    header = format_contextual_header(
        source_filename=str(meta.get("source_filename") or meta.get("filename") or ""),
        section=str(meta.get("section") or ""),
        page_number=meta.get("page_number"),
    )
    if not header:
        return text
    return f"[{header}]\n{text}"


def dedupe_and_mmr_diversify(
    ranked_items: Sequence[Tuple[int, str, float]],
    top_k: int = 5,
    lambda_mult: float = 0.75,
    dup_threshold: float = 0.85,
) -> List[Tuple[int, str, float]]:
    """Fast local MMR diversification with precomputed token sets (fixes L-02)."""
    if not ranked_items or top_k <= 0:
        return []
    candidates = list(ranked_items)
    if len(candidates) <= 1:
        return candidates[:top_k]

    scores = [float(x[2]) for x in candidates]
    lo, hi = min(scores), max(scores)
    span = (hi - lo) if hi > lo else 1.0
    norm_rel = [(s - lo) / span for s in scores]
    token_sets = [frozenset(_TOKEN_RE.findall((c[1] or "").lower())) for c in candidates]

    selected_idx: List[int] = []
    remaining = list(range(len(candidates)))

    while remaining and len(selected_idx) < top_k:
        best_pos = -1
        best_mmr = -1e9
        for pos in remaining:
            ta = token_sets[pos]
            max_sim = 0.0
            if ta:
                for s_pos in selected_idx:
                    tb = token_sets[s_pos]
                    if tb:
                        sim = len(ta & tb) / len(ta | tb)
                        if sim > max_sim:
                            max_sim = sim
            if selected_idx and max_sim >= dup_threshold:
                continue
            mmr = lambda_mult * norm_rel[pos] - (1.0 - lambda_mult) * max_sim
            if mmr > best_mmr:
                best_mmr = mmr
                best_pos = pos
        if best_pos == -1:
            break
        selected_idx.append(best_pos)
        remaining.remove(best_pos)

    return [candidates[i] for i in selected_idx]


def multi_query_variants(query: str, max_variants: int = 3) -> List[str]:
    """Deterministic zero-API-call query paraphrases for RRF multi-query fusion."""
    q = (query or "").strip()
    if not q:
        return []
    variants = [q]
    stripped = re.sub(
        r"^(?:what|how|why|which|describe|explain)\s+(?:is|are|does|do|did)?\s*",
        "",
        q,
        flags=re.IGNORECASE,
    ).strip(" ?.")
    if stripped and stripped.lower() != q.lower() and len(stripped) >= 6:
        variants.append(stripped)
    kw_only = " ".join(
        w for w in _TOKEN_RE.findall(q.lower()) if len(w) >= 3 and w not in _STOPWORDS
    )[:120]
    if kw_only and kw_only.lower() not in {v.lower() for v in variants}:
        variants.append(kw_only)
    return variants[:max_variants]
