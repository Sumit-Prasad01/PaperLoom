"""GraphRAG engine for Neo4j Community Edition (no GDS required).

Implements Phase 20 using already-installed `networkx`:
- Local retrieval: Personalized PageRank (PPR) weighted by relation salience and confidence,
  returning top-k verified triples with paper/metric/score provenance.
- Global retrieval: Louvain community detection over entity-entity triples + concise
  `qwen3.5:4b` summaries (wrapped with `wrap_data()` passive-data framing, deterministic
  verbalized fallback when Ollama fails).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any

import networkx as nx

from src.research_intelligence_system.domain.prompts import (
    COMMUNITY_SUMMARY_PROMPT,
    PROMPT_VERSIONS,
    wrap_data,
)
from src.research_intelligence_system.infra.ollama_client import OllamaClient, ollama_client
from src.research_intelligence_system.infra.resources import Priority
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_RELATION_WEIGHTS: dict[str, float] = {
    "ACHIEVES": 1.25,
    "OUTPERFORMS": 1.25,
    "EVALUATED_ON": 1.20,
    "IMPROVES_OVER": 1.15,
    "TRAINED_ON": 1.10,
    "USES": 1.00,
    "BASED_ON": 1.00,
    "APPLIED_TO": 1.00,
    "PROPOSED_BY": 0.70,
    "RELATED_TO": 0.60,
}


def _edge_weight(triple: dict[str, Any]) -> float:
    rel = str(triple.get("relation") or "RELATED_TO").strip().upper()
    raw_conf = triple.get("confidence")
    try:
        conf = float(raw_conf) if raw_conf is not None else 1.0
    except (TypeError, ValueError):
        conf = 1.0
    return _RELATION_WEIGHTS.get(rel, 0.8) * max(0.2, min(1.0, conf))


def export_chat_triples_for_graphrag(
    chat_id: str,
    neo4j: Any = None,
    *,
    limit: int = 1000,
) -> list[dict[str, Any]]:
    """Export chat-scoped entity-entity triples from Neo4j (parameterized Cypher)."""
    if neo4j is None:
        from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService

        neo4j = Neo4jService()
    safe_limit = max(1, min(int(limit), 2500))
    rows = neo4j._run(
        """
        MATCH (s {chat_id: $chat_id})-[r]->(o {chat_id: $chat_id})
        WHERE NOT s:Paper AND NOT o:Paper
          AND NOT s:ExternalPaper AND NOT o:ExternalPaper
          AND s.name IS NOT NULL AND o.name IS NOT NULL
        RETURN
            s.name AS subject,
            type(r) AS relation,
            o.name AS object,
            r.paper_id AS paper_id,
            coalesce(r.confidence, 1.0) AS confidence,
            r.faithfulness_score AS faithfulness_score,
            r.metric AS metric,
            r.score AS score
        ORDER BY coalesce(r.confidence, 1.0) DESC
        LIMIT $limit
        """,
        chat_id=str(chat_id),
        limit=safe_limit,
    )
    out: list[dict[str, Any]] = []
    for row in rows:
        subj = str(row.get("subject") or "").strip()
        obj = str(row.get("object") or "").strip()
        if not subj or not obj:
            continue
        raw_faith = row.get("faithfulness_score")
        raw_score = row.get("score")
        out.append(
            {
                "subject": subj,
                "relation": str(row.get("relation") or "RELATED_TO").strip().upper(),
                "object": obj,
                "paper_id": str(row["paper_id"]) if row.get("paper_id") else "",
                "confidence": float(row.get("confidence") or 1.0),
                "faithfulness_score": float(raw_faith) if raw_faith is not None else None,
                "metric": str(row["metric"]) if row.get("metric") else "",
                "score": float(raw_score) if raw_score is not None else None,
            }
        )
    return out


def _build_weighted_graph(triples: Sequence[dict[str, Any]]) -> nx.Graph:
    graph = nx.Graph()
    for t in triples:
        subj = str(t.get("subject") or t.get("source") or "").strip()
        obj = str(t.get("object") or t.get("target") or "").strip()
        if not subj or not obj or subj.lower() == obj.lower():
            continue
        w = _edge_weight(t)
        if graph.has_edge(subj, obj):
            graph[subj][obj]["weight"] = max(float(graph[subj][obj]["weight"]), w)
        else:
            graph.add_edge(subj, obj, weight=w)
    return graph


def _match_seed_nodes(
    nodes: Sequence[str],
    query_entities: Sequence[str],
    alias_map: dict[str, str] | None = None,
) -> dict[str, float]:
    """Match query entities to graph nodes with exact/alias/word-boundary weights.

    Avoids naive substring pollution (e.g. `BERT` matching `SciBERT`, `RoBERTa`, `ColBERT`).
    Returns `{node_name: weight}` where exact/alias = `1.0` and word-boundary = `0.5`.
    """
    if not nodes or not query_entities:
        return {}
    amap = {k.strip().lower(): str(v).strip().lower() for k, v in (alias_map or {}).items()}
    expanded: list[str] = []
    for raw_q in query_entities:
        q = str(raw_q).strip().lower()
        if len(q) < 2:
            continue
        expanded.append(q)
        if q in amap and amap[q] not in expanded:
            expanded.append(amap[q])

    if not expanded:
        return {}
    node_weights: dict[str, float] = {}
    for node in nodes:
        nl = node.lower()
        best = 0.0
        for q in expanded:
            if q == nl:
                best = 1.0
                break
            if len(q) >= 3 and re.search(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])", nl):
                best = max(best, 0.5)
        if best > 0.0:
            node_weights[node] = best
    return node_weights


def personalized_pagerank_triples(
    triples: Sequence[dict[str, Any]],
    seed_entities: Sequence[str],
    *,
    alias_map: dict[str, str] | None = None,
    top_k: int = 15,
    alpha: float = 0.85,
) -> list[dict[str, Any]]:
    """Rank triples around `seed_entities` via weighted Personalized PageRank."""
    if not triples:
        return []
    graph = _build_weighted_graph(triples)
    if graph.number_of_nodes() == 0:
        return []

    nodes = list(graph.nodes())
    seed_weights = _match_seed_nodes(nodes, seed_entities, alias_map=alias_map)
    if not seed_weights:
        return []

    total_sw = sum(seed_weights.values()) or 1.0
    seed_set = set(seed_weights.keys())
    personalization = {n: (seed_weights.get(n, 0.0) / total_sw) for n in nodes}
    try:
        pr = nx.pagerank(graph, alpha=alpha, personalization=personalization, weight="weight")
    except nx.PowerIterationFailedConvergence:
        logger.warning("[GRAPHRAG] PPR failed to converge; falling back to seed-neighbor scoring")
        pr = {n: (1.0 if n in seed_set else 0.1) for n in nodes}

    scored: list[tuple[float, dict[str, Any]]] = []
    for t in triples:
        subj = str(t.get("subject") or t.get("source") or "").strip()
        obj = str(t.get("object") or t.get("target") or "").strip()
        if not subj or not obj:
            continue
        base = float(pr.get(subj, 0.0)) + float(pr.get(obj, 0.0))
        seed_bonus = 0.25 if (subj in seed_set or obj in seed_set) else 0.0
        faith = t.get("faithfulness_score")
        faith_mult = 1.0 if faith is None else (0.7 + 0.3 * max(0.0, min(1.0, float(faith))))
        final_score = round((base + seed_bonus) * faith_mult, 6)
        scored.append(
            (final_score, {**t, "subject": subj, "object": obj, "ppr_score": final_score})
        )

    scored.sort(key=lambda pair: (-pair[0], pair[1]["subject"].lower(), pair[1]["object"].lower()))
    deduped: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for _sc, tr in scored:
        key = (
            tr["subject"].lower(),
            str(tr.get("relation") or "").upper(),
            tr["object"].lower(),
        )
        if key not in seen_edges:
            seen_edges.add(key)
            deduped.append(tr)
        if len(deduped) >= max(1, int(top_k)):
            break
    return deduped


def detect_communities(
    triples: Sequence[dict[str, Any]],
    *,
    min_size: int = 2,
    max_communities: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Detect weighted Louvain communities over chat entity-entity triples."""
    graph = _build_weighted_graph(triples)
    if graph.number_of_nodes() < max(2, min_size) or graph.number_of_edges() == 0:
        return []

    raw_comms = nx.community.louvain_communities(graph, weight="weight", seed=seed)
    filtered = [sorted(str(n) for n in c) for c in raw_comms if len(c) >= min_size]
    if not filtered:
        return []

    ranked_comms: list[tuple[int, int, list[str], list[dict[str, Any]]]] = []
    for members in filtered:
        mset = {m.lower() for m in members}
        internal_triples = [
            t
            for t in triples
            if str(t.get("subject") or t.get("source") or "").strip().lower() in mset
            and str(t.get("object") or t.get("target") or "").strip().lower() in mset
        ]
        ranked_comms.append((len(internal_triples), len(members), members, internal_triples))

    ranked_comms.sort(key=lambda item: (-item[0], -item[1], item[2][0].lower()))
    communities: list[dict[str, Any]] = []
    for idx, (_ecnt, _mcnt, members, internal) in enumerate(
        ranked_comms[: max(1, int(max_communities))]
    ):
        paper_ids = sorted(
            {str(t["paper_id"]) for t in internal if str(t.get("paper_id") or "").strip()}
        )
        communities.append(
            {
                "community_id": f"comm_{idx}",
                "entities": members[:40],
                "triples": internal[:18],
                "paper_ids": paper_ids,
                "size": len(members),
            }
        )
    return communities


def _fallback_community_summary(comm: dict[str, Any]) -> str:
    ents = ", ".join(str(e) for e in (comm.get("entities") or [])[:8])
    lines = [
        f"{t.get('subject', '')} {str(t.get('relation', 'related to')).replace('_', ' ').lower()} "
        f"{t.get('object', '')}"
        for t in (comm.get("triples") or [])[:5]
    ]
    body = "; ".join(lines)
    return (
        f"Cluster covering {ents}. Key relations: {body}." if body else f"Cluster covering {ents}."
    )


async def summarize_communities(
    communities: Sequence[dict[str, Any]],
    *,
    paper_meta: dict[str, dict[str, Any]] | None = None,
    min_triples_for_llm: int = 3,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> list[dict[str, Any]]:
    """Summarize Louvain communities via local Ollama (skips LLM for tiny `<3`-triple clusters)."""
    if not communities:
        return []
    llm = client or ollama_client
    pmeta = paper_meta or {}
    out: list[dict[str, Any]] = []
    for comm in communities:
        cid = str(comm.get("community_id") or "comm_0")
        triples_list = list(comm.get("triples") or [])
        paper_labels: list[str] = []
        for pid in comm.get("paper_ids") or []:
            info = pmeta.get(str(pid))
            if info:
                lbl = str(info.get("title") or info.get("filename") or "").strip()
                yr = info.get("year")
                if lbl:
                    paper_labels.append(f"{lbl} ({yr})" if yr else lbl)

        if len(triples_list) < min_triples_for_llm:
            fb = _fallback_community_summary(comm)
            if paper_labels:
                fb = f"{fb} Sources: {', '.join(paper_labels[:4])}."
            out.append(
                {
                    **comm,
                    "summary": fb[:900],
                    "prompt_version": PROMPT_VERSIONS["community_summary"],
                    "used_llm": False,
                }
            )
            continue

        ents = ", ".join(str(e) for e in (comm.get("entities") or [])[:25])
        triple_lines = "\n".join(
            f"- {t.get('subject', '')} --{t.get('relation', '')}--> {t.get('object', '')}"
            for t in triples_list[:18]
        )
        src_line = f"Papers: {', '.join(paper_labels[:6])}\n" if paper_labels else ""
        payload = f"{src_line}Entities: {ents}\nVerified triples:\n{triple_lines}"
        prompt = COMMUNITY_SUMMARY_PROMPT.format(
            data=wrap_data("untrusted_community_triples", payload, "community_summary")
        )
        summary_text = ""
        used_llm = False
        try:
            msg = await llm.chat(prompt, model=model, max_tokens=260, priority=Priority.ANALYSIS)
            summary_text = " ".join((msg.content or "").split())[:900]
            used_llm = len(summary_text) >= 20
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[GRAPHRAG] community summary LLM failed ({cid}): {exc}")
        if not used_llm:
            summary_text = _fallback_community_summary(comm)
            if paper_labels:
                summary_text = f"{summary_text} Sources: {', '.join(paper_labels[:4])}."[:900]
        out.append(
            {
                **comm,
                "summary": summary_text,
                "prompt_version": PROMPT_VERSIONS["community_summary"],
                "used_llm": used_llm,
            }
        )
    return out


def format_triples_context(triples: Sequence[dict[str, Any]], *, max_chars: int = 2400) -> str:
    """Format PPR-ranked verified triples with compact provenance."""
    lines: list[str] = []
    used = 0
    for tr in triples:
        subj = str(tr.get("subject") or tr.get("source") or "").strip()
        rel = str(tr.get("relation") or "RELATED_TO").replace("_", " ").lower()
        obj = str(tr.get("object") or tr.get("target") or "").strip()
        if not subj or not obj:
            continue
        meta: list[str] = []
        if tr.get("metric") and tr.get("score") is not None:
            meta.append(f"{tr['metric']}={tr['score']}")
        faith = tr.get("faithfulness_score")
        if isinstance(faith, (int, float)):
            meta.append(f"verified={float(faith):.2f}")
        elif tr.get("confidence") is not None:
            meta.append(f"conf={float(tr['confidence']):.2f}")
        line = f"- {subj} {rel} {obj}" + (f" ({', '.join(meta)})" if meta else "")
        if lines and used + len(line) + 1 > max_chars:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def format_communities_context(
    communities: Sequence[dict[str, Any]], *, max_chars: int = 2400
) -> str:
    """Format retrieved community summaries for global thematic context."""
    blocks: list[str] = []
    used = 0
    for idx, comm in enumerate(communities, start=1):
        text = str(comm.get("summary") or comm.get("text") or "").strip()
        if not text:
            continue
        cid = str(comm.get("community_id") or f"comm_{idx - 1}")
        block = f"[Community {cid}] {text}"
        if blocks and used + len(block) + 1 > max_chars:
            break
        blocks.append(block)
        used += len(block) + 1
    return "\n".join(blocks)
