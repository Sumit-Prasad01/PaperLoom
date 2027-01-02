"""GraphRAG entity extraction, Neo4j PPR lookup, comparative balancing, and communities."""

from __future__ import annotations

import math
from collections.abc import Callable

from src.paperloom.config.settings import settings
from src.paperloom.domain.text_chunks import Document
from src.paperloom.rag.vector_store import async_search_with_score
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_LEADING_STOPWORDS = frozenset(
    {
        "What",
        "How",
        "Why",
        "Which",
        "Who",
        "When",
        "Where",
        "Does",
        "Did",
        "Do",
        "Is",
        "Are",
        "Was",
        "Were",
        "Can",
        "Could",
        "Should",
        "Would",
        "The",
        "This",
        "That",
        "These",
        "Those",
        "Compare",
        "Explain",
        "Describe",
        "Summarize",
        "List",
        "Tell",
    }
)


def _extract_query_entities(query: str) -> list[str]:
    """Extract likely entity names from query while excluding leading sentence stopwords."""
    raw_words = query.split()
    cleaned_words = [w.strip("?.,!:;\"'()") for w in raw_words]
    entities: list[str] = []
    for i, w in enumerate(cleaned_words):
        if not w or w in _LEADING_STOPWORDS:
            continue
        if w[0].isupper() or any(ch.isdigit() for ch in w) or "-" in w:
            entities.append(w)
            if i + 1 < len(cleaned_words) and cleaned_words[i + 1]:
                nxt = cleaned_words[i + 1]
                if nxt[0].isupper() and nxt not in _LEADING_STOPWORDS:
                    entities.append(f"{w} {nxt}")
    return list(dict.fromkeys(entities))[:10]


def get_graph_context_and_boosts_impl(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
    extract_entities_fn: Callable[[str], list[str]] = _extract_query_entities,
) -> tuple[str, dict[str, float]]:
    """Fetch GraphRAG PPR context and per-paper boosts `[0, 0.25]` in one Neo4j pass."""
    try:
        from src.paperloom.knowledge_graph.graphrag import (
            export_chat_triples_for_graphrag,
            format_triples_context,
            personalized_pagerank_triples,
        )
        from src.paperloom.knowledge_graph.store import Neo4jService

        entities = extract_entities_fn(query)
        if not entities:
            return "", {}
        neo = Neo4jService()
        try:
            triples = export_chat_triples_for_graphrag(chat_id, neo4j=neo)
        except Exception as exc:  # noqa: BLE001
            logger.debug(f"[GRAPHRAG] PPR export skipped (falling back to subgraph): {exc}")
            triples = []
        if triples:
            ranked = personalized_pagerank_triples(
                triples,
                entities,
                alias_map=alias_map,
                top_k=int(settings.GRAPHRAG_PPR_TOP_K),
            )
            if ranked:
                context = format_triples_context(ranked)
                boosts: dict[str, float] = {}
                for tr in ranked:
                    pid = str(tr.get("paper_id") or "").strip()
                    if pid:
                        boosts[pid] = max(
                            boosts.get(pid, 0.0),
                            min(0.25, float(tr.get("ppr_score") or 0.0) * 0.20),
                        )
                logger.info(f"[GRAPHRAG] got {len(ranked)} PPR triples from Neo4j")
                return context, boosts
        context = neo.get_subgraph_text(chat_id, entities)
        if context:
            logger.info(f"[GRAPHRAG] got {len(context.splitlines())} fallback triples from Neo4j")
        return context, {}
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GRAPHRAG] Neo4j context unavailable (degrading to chunks): {exc}")
        return "", {}


def get_graph_context_impl(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
    extract_entities_fn: Callable[[str], list[str]] = _extract_query_entities,
) -> str:
    context, _boosts = get_graph_context_and_boosts_impl(
        chat_id,
        query,
        alias_map=alias_map,
        extract_entities_fn=extract_entities_fn,
    )
    return context


def get_ppr_paper_boosts_impl(
    chat_id: str,
    query: str,
    *,
    alias_map: dict[str, str] | None = None,
    extract_entities_fn: Callable[[str], list[str]] = _extract_query_entities,
) -> dict[str, float]:
    """Compute per-paper PPR boost scores `[0, 0.25]` aligning live retrieval with eval."""
    _context, boosts = get_graph_context_and_boosts_impl(
        chat_id,
        query,
        alias_map=alias_map,
        extract_entities_fn=extract_entities_fn,
    )
    return boosts


def apply_ppr_boosts(
    ranked_items: list[tuple[int, str, float]],
    fused: list[Document],
    ppr_boosts: dict[str, float],
) -> list[tuple[int, str, float]]:
    """Fuse per-paper PPR boosts with sigmoid-normalized reranker logits."""
    if not ranked_items or not ppr_boosts:
        return ranked_items
    scored: list[tuple[float, tuple[int, str, float]]] = []
    for item in ranked_items:
        doc_idx, _text, logit = item
        pid = (
            str((fused[doc_idx].metadata or {}).get("paper_id") or "")
            if 0 <= doc_idx < len(fused)
            else ""
        )
        prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, float(logit)))))
        scored.append((prob + ppr_boosts.get(pid, 0.0), item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _score, item in scored]


def balance_comparative_chunks(
    ranked_items: list[tuple[int, str, float]],
    fused: list[Document],
    top_k: int,
    per_paper_min: int = 2,
) -> list[tuple[int, str, float]]:
    """Ensure comparative queries represent multiple papers instead of one dominant PDF."""
    if len(ranked_items) <= top_k or top_k < 2:
        return ranked_items[:top_k]
    by_paper: dict[str, list[tuple[int, str, float]]] = {}
    for item in ranked_items:
        doc_idx = item[0]
        pid = (
            str((fused[doc_idx].metadata or {}).get("paper_id") or "")
            if 0 <= doc_idx < len(fused)
            else ""
        )
        by_paper.setdefault(pid or "__unknown__", []).append(item)
    if len(by_paper) < 2:
        return ranked_items[:top_k]

    picked: list[tuple[int, str, float]] = []
    picked_ids: set[int] = set()
    for round_idx in range(per_paper_min):
        for items in by_paper.values():
            if round_idx < len(items) and len(picked) < top_k:
                cand = items[round_idx]
                if cand[0] not in picked_ids:
                    picked.append(cand)
                    picked_ids.add(cand[0])
    for item in ranked_items:
        if len(picked) >= top_k:
            break
        if item[0] not in picked_ids:
            picked.append(item)
            picked_ids.add(item[0])
    return picked


async def retrieve_community_summaries(
    query: str,
    chat_id: str,
    top_k: int = 4,
    *,
    fetch_all: bool = False,
) -> str:
    """Retrieve cached Louvain community summaries from Qdrant (all for global thematic QA)."""
    if not getattr(settings, "ENABLE_GRAPHRAG_COMMUNITIES", True):
        return ""
    try:
        from src.paperloom.knowledge_graph.graphrag import (
            format_communities_context,
        )
        from src.paperloom.rag.vector_store import async_scroll_communities

        if fetch_all:
            scrolled = await async_scroll_communities(
                chat_id, limit=max(1, int(settings.GRAPHRAG_MAX_COMMUNITIES))
            )
            if scrolled:
                comms = [
                    {
                        "community_id": str((d.metadata or {}).get("community_id") or f"comm_{i}"),
                        "summary": d.page_content,
                    }
                    for i, d in enumerate(scrolled)
                ]
                return format_communities_context(comms)

        rows = await async_search_with_score(
            query, k=max(1, int(top_k)), chat_id=chat_id, doc_type="community"
        )
        if not rows:
            return ""
        comms = [
            {
                "community_id": str((d.metadata or {}).get("community_id") or f"comm_{i}"),
                "summary": d.page_content,
            }
            for i, (d, _score) in enumerate(rows)
        ]
        return format_communities_context(comms)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GRAPHRAG] community retrieval unavailable: {exc}")
        return ""
