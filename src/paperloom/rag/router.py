"""Deterministic query router for Phase 20 GraphRAG (also completes Phase 13.2).

Routes queries into:
- `comparative`: graph-first PPR + per-paper chunk retrieval
- `thematic`: community summaries + dense/hybrid chunks
- `summary_or_gap`: stored paper analyses (summaries + gaps) + targeted chunks
- `factual`: hybrid chunk retrieval + light PPR graph context
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

_COMPARATIVE_RE = re.compile(
    r"\b(compare|comparison|comparative|versus|vs\.?|better\s+than|worse\s+than|"
    r"outperforms?|difference(?:s)?\s+between|contrast|ranking|rank\s+the|"
    r"trade-?offs?\s+between|which\s+(?:model|method|paper|approach)\s+is\s+(?:better|faster|stronger))\b",
    re.I,
)
_THEMATIC_RE = re.compile(
    r"\b(themes?|main\s+topics?|broad(?:ly)?|overview\s+of\s+the|landscape|"
    r"across\s+(?:all|the)\s+papers?|common\s+trends?|big\s+picture|"
    r"high[-\s]?level|global|key\s+ideas?\s+across|how\s+does\s+the\s+field|"
    r"research\s+evolution|synthesize|sensemaking|patterns?\s+across)\b",
    re.I,
)
_SUMMARY_OR_GAP_RE = re.compile(
    r"\b(summari[sz]e|summary|research\s+gaps?|limitations?|future\s+work|"
    r"open\s+questions?|unexplored|missing\s+(?:evaluations?|experiments?|benchmarks?)|"
    r"what\s+(?:did|do)\s+the\s+authors?\s+leave|main\s+contributions?|takeaways?)\b",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    query_type: str  # factual | comparative | thematic | summary_or_gap
    reason: str
    matched_signals: tuple[str, ...] = ()


def route_query(
    query: str,
    known_entities: Sequence[str] | None = None,
) -> RouteDecision:
    """Classify a user question deterministically with zero LLM latency."""
    q = (query or "").strip()
    if not q:
        return RouteDecision("factual", "empty_query")

    comp_hits = [m.group(0).lower() for m in _COMPARATIVE_RE.finditer(q)]
    them_hits = [m.group(0).lower() for m in _THEMATIC_RE.finditer(q)]
    gap_hits = [m.group(0).lower() for m in _SUMMARY_OR_GAP_RE.finditer(q)]

    ent_matches = 0
    if known_entities:
        ql = q.lower()
        ent_matches = sum(
            1 for e in known_entities if len(str(e).strip()) >= 2 and str(e).lower() in ql
        )

    if comp_hits:
        return RouteDecision("comparative", "comparison_cue", tuple(dict.fromkeys(comp_hits)))
    if them_hits:
        return RouteDecision("thematic", "thematic_cue", tuple(dict.fromkeys(them_hits)))
    if gap_hits:
        return RouteDecision("summary_or_gap", "summary_or_gap_cue", tuple(dict.fromkeys(gap_hits)))
    if ent_matches >= 2 and re.search(r"\b(and|or|with)\b", q, re.I):
        return RouteDecision("comparative", "multi_entity_pair", (f"entities={ent_matches}",))
    return RouteDecision("factual", "default_hybrid")
