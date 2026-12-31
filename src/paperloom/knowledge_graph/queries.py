"""Read-only parameterized Neo4j Cypher queries (subgraph, graph view, evolution counts, GraphRAG)."""

from __future__ import annotations

from typing import Any

from src.paperloom.knowledge_graph.store import (
    ALLOWED_NODE_LABELS,
    sanitize_cypher_relation,
    validate_node_label,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


def get_subgraph(
    store: Any,
    chat_id: str,
    entities: list[str],
    depth: int = 2,
) -> list[dict[str, Any]]:
    if not entities:
        return []
    safe_depth = max(1, min(int(depth), 3))
    return store._run(
        f"""
        MATCH (n {{chat_id: $chat_id}})
        WHERE n.name IN $entities
        MATCH path = (n)-[r*1..{safe_depth}]-(m {{chat_id: $chat_id}})
        WHERE ALL(x IN nodes(path) WHERE x.chat_id = $chat_id)
        RETURN
            n.name           AS source,
            type(r[-1])      AS relation,
            m.name           AS target,
            r[-1].confidence AS confidence
        LIMIT 50
        """,
        chat_id=str(chat_id),
        entities=entities,
    )


def get_subgraph_text(store: Any, chat_id: str, entities: list[str], depth: int = 2) -> str:
    triples = get_subgraph(store, chat_id, entities, depth=depth)
    if not triples:
        return ""
    lines = [
        f"{t['source']} {str(t['relation']).replace('_', ' ').lower()} {t['target']}"
        for t in triples
        if t.get("source") and t.get("target")
    ]
    return "\n".join(lines[:30])


def count_entity_graph(
    store: Any,
    chat_id: str,
    prefix_paper_ids: list[str] | None = None,
) -> tuple[int, int]:
    """Count entity nodes & edges, optionally scoped to a cumulative paper prefix (F-01)."""
    if prefix_paper_ids is not None:
        pids = [str(p) for p in prefix_paper_ids if p]
        if not pids:
            return 0, 0
        node_result = store._run(
            """
            MATCH (n {chat_id: $chat_id})
            WHERE NOT n:Paper AND NOT n:ExternalPaper
              AND (n.paper_id IN $prefix_ids OR any(pid IN coalesce(n.paper_ids, []) WHERE pid IN $prefix_ids))
            RETURN count(n) AS node_count
            """,
            chat_id=str(chat_id),
            prefix_ids=pids,
        )
        edge_result = store._run(
            """
            MATCH (s {chat_id: $chat_id})-[r]->(o {chat_id: $chat_id})
            WHERE NOT s:Paper AND NOT o:Paper
              AND NOT s:ExternalPaper AND NOT o:ExternalPaper
              AND r.paper_id IN $prefix_ids
            RETURN count(r) AS edge_count
            """,
            chat_id=str(chat_id),
            prefix_ids=pids,
        )
    else:
        node_result = store._run(
            """
            MATCH (n {chat_id: $chat_id})
            WHERE NOT n:Paper AND NOT n:ExternalPaper
            RETURN count(n) AS node_count
            """,
            chat_id=str(chat_id),
        )
        edge_result = store._run(
            """
            MATCH (s {chat_id: $chat_id})-[r]->(o {chat_id: $chat_id})
            WHERE NOT s:Paper AND NOT o:Paper
              AND NOT s:ExternalPaper AND NOT o:ExternalPaper
            RETURN count(r) AS edge_count
            """,
            chat_id=str(chat_id),
        )
    node_count = int(node_result[0]["node_count"]) if node_result else 0
    edge_count = int(edge_result[0]["edge_count"]) if edge_result else 0
    return node_count, edge_count


def export_entity_triples(store: Any, chat_id: str, limit: int = 1000) -> list[dict[str, Any]]:
    safe_limit = max(1, min(int(limit), 2500))
    return store._run(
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


def get_chat_graph(
    store: Any,
    chat_id: str,
    paper_id: str | None = None,
    min_confidence: float | None = None,
    limit: int = 300,
    include_citations: bool = True,
) -> dict[str, Any]:
    safe_limit = max(1, min(int(limit), 1000))
    node_where = ["n.chat_id = $chat_id"]
    edge_where = ["s.chat_id = $chat_id", "o.chat_id = $chat_id"]
    params: dict[str, Any] = {"chat_id": str(chat_id), "limit": safe_limit}

    if not include_citations:
        node_where.append("NOT 'ExternalPaper' IN labels(n)")
        edge_where.append("type(r) <> 'CITES'")
    if paper_id:
        params["paper_id"] = str(paper_id)
        node_where.append("(n.paper_id = $paper_id OR $paper_id IN coalesce(n.paper_ids, []))")
        edge_where.append("(r.paper_id = $paper_id OR s.paper_id = $paper_id)")
    if min_confidence is not None:
        params["min_confidence"] = float(min_confidence)
        edge_where.append("coalesce(r.confidence, 1.0) >= $min_confidence")

    node_filter_sql = " AND ".join(node_where)
    edge_filter_sql = " AND ".join(edge_where)

    count_rows = store._run(f"MATCH (n) WHERE {node_filter_sql} RETURN count(n) AS total", **params)
    total_nodes = int(count_rows[0]["total"]) if count_rows else 0
    if total_nodes == 0:
        return {
            "nodes": [],
            "edges": [],
            "total_nodes": 0,
            "total_edges": 0,
            "truncated": False,
            "limit": safe_limit,
        }

    node_rows = store._run(
        f"""
        MATCH (n)
        WHERE {node_filter_sql}
        RETURN
            elementId(n) AS id,
            coalesce(n.name, n.filename, n.paper_id, 'Unknown') AS name,
            labels(n) AS labels,
            n.paper_id AS paper_id,
            n.filename AS filename,
            coalesce(n.aliases, []) AS aliases
        ORDER BY CASE WHEN 'Paper' IN labels(n) THEN 0 ELSE 1 END, name ASC
        LIMIT $limit
        """,
        **params,
    )

    nodes: list[dict[str, Any]] = []
    allowed_ids: list[str] = []
    for row in node_rows:
        labels = row.get("labels") or []
        node_type = next((lbl for lbl in labels if lbl in ALLOWED_NODE_LABELS), "Entity")
        nid = str(row["id"])
        allowed_ids.append(nid)
        nodes.append(
            {
                "id": nid,
                "name": str(row.get("name") or "Unknown"),
                "type": node_type,
                "paper_id": str(row["paper_id"]) if row.get("paper_id") else None,
                "filename": str(row["filename"]) if row.get("filename") else None,
                "aliases": list(row.get("aliases") or []),
            }
        )

    edge_cap = min(safe_limit * 4, 2500)
    edge_params = {**params, "node_ids": allowed_ids, "edge_limit": edge_cap}
    edge_count_rows = store._run(
        f"""
        MATCH (s)-[r]->(o)
        WHERE {edge_filter_sql}
          AND elementId(s) IN $node_ids
          AND elementId(o) IN $node_ids
        RETURN count(r) AS total
        """,
        **edge_params,
    )
    total_edges = int(edge_count_rows[0]["total"]) if edge_count_rows else 0

    edge_rows = store._run(
        f"""
        MATCH (s)-[r]->(o)
        WHERE {edge_filter_sql}
          AND elementId(s) IN $node_ids
          AND elementId(o) IN $node_ids
        RETURN
            elementId(s) AS source,
            elementId(o) AS target,
            type(r) AS relation,
            r.paper_id AS paper_id,
            coalesce(r.confidence, 1.0) AS confidence,
            r.faithfulness_score AS faithfulness_score,
            r.metric AS metric,
            r.score AS score
        ORDER BY confidence DESC
        LIMIT $edge_limit
        """,
        **edge_params,
    )

    edges: list[dict[str, Any]] = []
    for row in edge_rows:
        raw_conf = row.get("confidence")
        raw_faith = row.get("faithfulness_score")
        edges.append(
            {
                "source": str(row["source"]),
                "target": str(row["target"]),
                "relation": str(row.get("relation") or "RELATED_TO"),
                "paper_id": str(row["paper_id"]) if row.get("paper_id") else None,
                "confidence": float(raw_conf) if raw_conf is not None else 1.0,
                "faithfulness_score": float(raw_faith) if raw_faith is not None else None,
                "metric": str(row["metric"]) if row.get("metric") else None,
                "score": float(row["score"]) if row.get("score") is not None else None,
            }
        )

    return {
        "nodes": nodes,
        "edges": edges,
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "truncated": total_nodes > len(nodes) or total_edges > len(edges),
        "limit": safe_limit,
    }


def get_nodes_by_type(store: Any, chat_id: str, label: str) -> list[str]:
    try:
        safe_label = validate_node_label(label)
        results = store._run(
            f"MATCH (n:{safe_label} {{chat_id: $chat_id}}) RETURN n.name AS name",
            chat_id=str(chat_id),
        )
        return [str(r["name"]) for r in results if r.get("name")]
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[NEO4J] get_nodes_by_type failed ({label}): {exc}")
        return []


def get_edges_by_type(
    store: Any, chat_id: str, relation: str, strict: bool = False
) -> list[dict[str, Any]]:
    try:
        safe_rel = sanitize_cypher_relation(relation)
        return store._run(
            f"""
            MATCH (s {{chat_id: $chat_id}})-[r:{safe_rel}]->(o {{chat_id: $chat_id}})
            RETURN
                s.name AS subject,
                o.name AS object,
                s.name AS model,
                o.name AS dataset,
                o.name AS task,
                type(r) AS relation,
                coalesce(r.confidence, 1.0) AS confidence
            """,
            chat_id=str(chat_id),
        )
    except Exception as exc:
        logger.warning(f"[NEO4J] get_edges_by_type failed ({relation}): {exc}")
        if strict:
            raise
        return []


def list_chat_ids(store: Any) -> list[str]:
    results = store._run(
        "MATCH (n) WHERE n.chat_id IS NOT NULL RETURN DISTINCT n.chat_id AS chat_id"
    )
    return [str(r["chat_id"]) for r in results if r.get("chat_id")]
