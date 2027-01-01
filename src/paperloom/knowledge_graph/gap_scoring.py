"""Zero-training link plausibility, 2-tier domain compatibility, and chat-scoped novelty.

Phase 19 (chat-scoped, zero eval-corpus coupling):
- Never reads the evaluation corpus folder (strictly reserved for `evaluation/`).
- Zero-training graph heuristics over exported Neo4j edges (re-exported from `gap_heuristics`).
- Workspace novelty via local Ollama `embeddinggemma-2:740m` cosine distance strictly against
  the current chat's parsed `paper_references` and sibling uploaded paper summaries.
"""

from __future__ import annotations

import math
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.knowledge_graph.gap_heuristics import (
    _DOMAIN_PATTERNS as _DOMAIN_PATTERNS,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    _HARD_INCOMPATIBLE_PAIRS as _HARD_INCOMPATIBLE_PAIRS,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    _NATURAL_OVERLAPS as _NATURAL_OVERLAPS,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    _has_graph_bridge as _has_graph_bridge,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    _saturate as _saturate,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    _shortest_path_proximity as _shortest_path_proximity,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    assess_domain_compatibility as assess_domain_compatibility,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    build_adjacency as build_adjacency,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    compute_heuristic_scores as compute_heuristic_scores,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    infer_domain as infer_domain,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    is_domain_compatible as is_domain_compatible,
)
from src.paperloom.knowledge_graph.gap_heuristics import (
    score_plausibility as score_plausibility,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]

__all__ = [
    "EmbedFn",
    "assess_domain_compatibility",
    "build_adjacency",
    "compute_gap_composite_score",
    "compute_heuristic_scores",
    "infer_domain",
    "is_domain_compatible",
    "rank_candidate_edges",
    "score_plausibility",
    "score_workspace_novelty",
]


def rank_candidate_edges(
    candidates: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    *,
    context_by_entity: dict[str, str] | None = None,
    limit: int = 15,
    drop_incompatible: bool = True,
    method: str = "hybrid",
) -> tuple[list[dict[str, Any]], int]:
    """Apply 2-tier domain compatibility and rank missing-edge candidates by plausibility."""
    adj = build_adjacency(edges)
    ctx_map = {k.strip().lower(): v for k, v in (context_by_entity or {}).items()}
    ranked: list[dict[str, Any]] = []
    filtered_incompatible = 0

    for cand in candidates:
        src = str(cand.get("source") or cand.get("subject") or "").strip()
        dst = str(cand.get("target") or cand.get("object") or "").strip()
        if not src or not dst or src.lower() == dst.lower():
            continue
        ok, compat_score, dom_reason = assess_domain_compatibility(
            src,
            dst,
            adj=adj,
            source_context=ctx_map.get(src.lower(), ""),
            target_context=ctx_map.get(dst.lower(), ""),
        )
        if not ok and drop_incompatible:
            filtered_incompatible += 1
            continue
        plaus_score, breakdown = score_plausibility(src, dst, adj, method=method)
        warning = (
            f"Weak cross-domain pairing ({dom_reason.split(':', 1)[-1]})"
            if dom_reason.startswith("weak_cross_domain:")
            else ""
        )
        ranked.append(
            {
                **cand,
                "source": src,
                "target": dst,
                "plausibility_score": plaus_score,
                "compatibility_score": compat_score,
                "domain_compatible": ok,
                "domain_reason": dom_reason,
                "domain_warning": warning,
                "score_breakdown": breakdown,
            }
        )

    def _rank_key(c: dict[str, Any]) -> tuple[float, float, str, str]:
        plaus = float(c.get("plausibility_score") or 0.0)
        raw_compat = c.get("compatibility_score")
        compat = float(raw_compat) if isinstance(raw_compat, (int, float)) else 1.0
        cn = float((c.get("score_breakdown") or {}).get("common_neighbors") or 0.0)
        return (
            -(plaus * compat),
            -cn,
            str(c.get("source") or "").lower(),
            str(c.get("target") or "").lower(),
        )

    ranked.sort(key=_rank_key)
    return ranked[: max(1, int(limit))], filtered_incompatible


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _normalize_workspace_entries(
    references: Sequence[dict[str, Any]] | None,
    sibling_summaries: Sequence[dict[str, Any]] | None,
) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for ref in references or []:
        title = str(ref.get("title") or "").strip()
        raw = str(ref.get("raw_text") or "").strip()
        label = title or raw[:120]
        if not label:
            continue
        entries.append(
            {
                "title": label[:180],
                "text": (f"{title}. {raw}" if raw and raw != title else label)[:600],
                "source": "reference",
            }
        )
    for sib in sibling_summaries or []:
        title = str(sib.get("title") or sib.get("filename") or "").strip()
        summary = str(sib.get("summary") or "").strip()
        if not title and not summary:
            continue
        entries.append(
            {
                "title": (title or summary[:80])[:180],
                "text": f"{title}. {summary}".strip()[:900],
                "source": "sibling_paper",
            }
        )
    return entries[:120]


async def score_workspace_novelty(
    gap_texts: Sequence[str],
    *,
    references: Sequence[dict[str, Any]] | None = None,
    sibling_summaries: Sequence[dict[str, Any]] | None = None,
    embed_fn: EmbedFn | None = None,
    client: OllamaClient | None = None,
) -> list[dict[str, Any]]:
    """Score novelty in `[0, 10]` strictly against this chat's references and sibling papers.

    Never reads the evaluation corpus folder. Gracefully returns `None` when the chat has no
    references/sibling papers or when local Ollama embeddings are unavailable.
    """
    texts = [str(t or "").strip() for t in gap_texts]
    empty = [
        {
            "workspace_novelty_score": None,
            "max_workspace_similarity": None,
            "nearest_workspace_ref": "",
            "nearest_workspace_source": "",
        }
        for _ in texts
    ]
    if not texts:
        return []

    entries = _normalize_workspace_entries(references, sibling_summaries)
    if not entries:
        return empty

    model_name = settings.OLLAMA_EMBEDDING_MODEL
    embedder = embed_fn
    if embedder is None:
        llm = client or ollama_client

        async def _default_embed(batch: list[str]) -> list[list[float]]:
            return await llm.embed_batch(batch, model=model_name, priority=Priority.ANALYSIS)

        embedder = _default_embed

    try:
        ref_vecs = await embedder([e["text"] for e in entries])
        if len(ref_vecs) != len(entries):
            return empty
        gap_vecs = await embedder(texts)
        if len(gap_vecs) != len(texts):
            return empty
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GAPS] workspace novelty scoring unavailable: {exc}")
        return empty

    results: list[dict[str, Any]] = []
    for gvec in gap_vecs:
        best_sim = -1.0
        best_meta: dict[str, Any] | None = None
        for rvec, meta in zip(ref_vecs, entries, strict=True):
            sim = _cosine_similarity(gvec, rvec)
            if sim > best_sim:
                best_sim = sim
                best_meta = meta
        clamped_sim = max(0.0, min(1.0, best_sim))
        novelty = round((1.0 - clamped_sim) * 10.0, 2)
        results.append(
            {
                "workspace_novelty_score": novelty,
                "max_workspace_similarity": round(clamped_sim, 4),
                "nearest_workspace_ref": str((best_meta or {}).get("title") or "")[:180],
                "nearest_workspace_source": str((best_meta or {}).get("source") or ""),
            }
        )
    return results


def compute_gap_composite_score(
    *,
    plausibility_score: float | None = None,
    workspace_novelty_score: float | None = None,
    evidence_score: float | None = None,
    compatibility_score: float | None = None,
    llm_novelty_score: float | None = None,
    gap_source: str = "missing_edge",
) -> float:
    """Combine chat-scoped gap signals into a `[0, 10]` ranking score.

    For `author_stated` gaps (explicitly raised by authors in Limitations/Future Work),
    existing paper evidence *supports* the gap rather than invalidating it, while for
    `missing_edge` / `cross_paper` gaps, *low* existing evidence indicates an unexplored gap.
    """
    weighted: list[tuple[float, float]] = []
    if gap_source == "author_stated":
        if evidence_score is not None:
            weighted.append((0.40, max(0.0, min(1.0, float(evidence_score)))))
        if workspace_novelty_score is not None:
            weighted.append((0.35, max(0.0, min(1.0, float(workspace_novelty_score) / 10.0))))
        if llm_novelty_score is not None:
            weighted.append((0.25, max(0.0, min(1.0, float(llm_novelty_score) / 10.0))))
    else:
        if plausibility_score is not None:
            weighted.append((0.40, max(0.0, min(1.0, float(plausibility_score)))))
        if workspace_novelty_score is not None:
            weighted.append((0.35, max(0.0, min(1.0, float(workspace_novelty_score) / 10.0))))
        if evidence_score is not None:
            weighted.append((0.25, max(0.0, min(1.0, 1.0 - float(evidence_score)))))

    if not weighted:
        if llm_novelty_score is not None:
            return round(max(0.0, min(10.0, float(llm_novelty_score))), 2)
        return 0.0

    total_w = sum(w for w, _ in weighted)
    norm_score = sum(w * v for w, v in weighted) / total_w
    if compatibility_score is not None and gap_source != "author_stated":
        norm_score *= max(0.0, min(1.0, float(compatibility_score)))
    return round(norm_score * 10.0, 2)
