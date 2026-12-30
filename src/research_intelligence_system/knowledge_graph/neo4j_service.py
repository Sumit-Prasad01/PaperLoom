"""Neo4j driver wrapper with chat-scoped namespaces, `paper_ids` tracking, and safe Cypher.

Fixes:
- `paper_ids` list property on shared entities and `ExternalPaper` nodes (H-21).
- `MATCH` (not `MERGE ... SET chat_id`) on local citation target `:Paper` nodes.
- Explicit `validate_node_label` + `VALID_RELATIONS` allowlisting.
- Proper cleanup of unlabeled zero-degree orphans in `delete_paper_graph`.
- Honors `depth` (clamped 1..3) in `get_subgraph`.
- Clean `subject`/`object` dict keys + `strict=` flag on `get_edges_by_type`.
- Hosts `link_paper_entities` (`CONTAINS_MODEL` / `USES_DATASET`) moved out of `GraphBuilder`.
- Delete methods return bool indicating success/failure instead of swallowing errors silently.
- Provides `close_neo4j_driver()` for graceful shutdown.
"""

from __future__ import annotations

import asyncio
import re
import threading
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import VALID_RELATIONS
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_ALLOWED_NODE_LABELS = frozenset(
    {"Model", "Dataset", "Task", "Metric", "Method", "Paper", "ExternalPaper"}
)
_ALLOWED_RELATIONS = frozenset(VALID_RELATIONS) | {
    "RELATED_TO",
    "CONTAINS_MODEL",
    "USES_DATASET",
    "CITES",
}
_CYPHER_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def sanitize_cypher_relation(relation: str) -> str:
    """Validate a relationship type against the allowlist of uppercase Cypher identifiers."""
    cleaned = (relation or "").strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = "".join(c for c in cleaned if c.isalnum() or c == "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not _CYPHER_IDENT_RE.match(cleaned) or cleaned not in _ALLOWED_RELATIONS:
        return "RELATED_TO"
    return cleaned


def validate_node_label(label: str) -> str:
    """Ensure node label belongs to the fixed graph schema allowlist."""
    if label not in _ALLOWED_NODE_LABELS:
        raise ValueError(f"Unsupported graph node label: {label!r}")
    return label


class _Neo4jDriver:
    _instance: Driver | None = None
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> Driver:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    logger.info("Connecting to Neo4j …")
                    cls._instance = GraphDatabase.driver(
                        settings.NEO4J_URI,
                        auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                        max_connection_pool_size=10,
                    )
                    cls._instance.verify_connectivity()
                    logger.info("Neo4j connected.")
        return cls._instance

    @classmethod
    def close(cls) -> None:
        with cls._lock:
            if cls._instance is not None:
                try:
                    cls._instance.close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[NEO4J] close error: {exc}")
                cls._instance = None


def close_neo4j_driver() -> None:
    """Gracefully close the singleton Neo4j driver on shutdown."""
    _Neo4jDriver.close()


class Neo4jService:
    """All Neo4j graph operations scoped per `chat_id`."""

    def __init__(self, driver: Driver | None = None) -> None:
        self.driver = driver if driver is not None else _Neo4jDriver.get()

    def close(self) -> None:
        # Singleton driver is closed via close_neo4j_driver() on app/worker shutdown.
        return None

    def _run(self, query: str, **params: Any) -> list[dict[str, Any]]:
        try:
            with self.driver.session() as session:
                result = session.run(query, **params)
                return [dict(record) for record in result]
        except ServiceUnavailable as exc:
            logger.error(f"[NEO4J] service unavailable: {exc}")
            raise
        except Exception as exc:
            logger.error(f"[NEO4J] query failed: {exc}")
            raise

    def create_paper_node(self, chat_id: str, paper_id: str, filename: str) -> None:
        self._run(
            """
            MERGE (p:Paper {paper_id: $paper_id})
            SET p.chat_id  = $chat_id,
                p.filename = $filename
            """,
            paper_id=str(paper_id),
            chat_id=str(chat_id),
            filename=filename,
        )

    def create_entity_nodes(
        self,
        chat_id: str,
        paper_id: str,
        entities: dict[str, Any],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Create/update typed entity nodes tracking owning `paper_ids` and `aliases`."""
        type_map = {
            "models": "Model",
            "datasets": "Dataset",
            "tasks": "Task",
            "metrics": "Metric",
            "methods": "Method",
        }
        pid = str(paper_id)
        cid = str(chat_id)
        lmap = alias_lookup or {}
        with self.driver.session() as session, session.begin_transaction() as tx:
            for entity_type, raw_label in type_map.items():
                label = validate_node_label(raw_label)
                for name in entities.get(entity_type, [])[:25]:
                    clean_name = str(name or "").strip()
                    if len(clean_name) < 2:
                        continue
                    aliases = list((lmap.get(clean_name.lower()) or {}).get("aliases") or [])
                    tx.run(
                        f"""
                            MERGE (n:{label} {{name: $name, chat_id: $chat_id}})
                            SET n.paper_id = $paper_id,
                                n.paper_ids = CASE
                                    WHEN n.paper_ids IS NULL THEN [$paper_id]
                                    WHEN $paper_id IN n.paper_ids THEN n.paper_ids
                                    ELSE n.paper_ids + $paper_id
                                END,
                                n.aliases = CASE
                                    WHEN size($aliases) = 0 THEN coalesce(n.aliases, [])
                                    ELSE reduce(acc = coalesce(n.aliases, []), a IN $aliases |
                                        CASE WHEN a IN acc THEN acc ELSE acc + a END)
                                END
                            """,
                        name=clean_name,
                        chat_id=cid,
                        paper_id=pid,
                        aliases=aliases,
                    )
            tx.commit()
        logger.debug(f"[NEO4J] entity nodes created for paper_id={pid}")

    def link_paper_entities(self, chat_id: str, paper_id: str, entities: dict[str, Any]) -> None:
        """Create `CONTAINS_MODEL` and `USES_DATASET` edges from `:Paper` to entities."""
        pid = str(paper_id)
        cid = str(chat_id)
        with self.driver.session() as session, session.begin_transaction() as tx:
            for model in entities.get("models", [])[:25]:
                m_name = str(model or "").strip()
                if not m_name:
                    continue
                tx.run(
                    """
                        MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                        MATCH (m:Model {name: $name, chat_id: $chat_id})
                        MERGE (p)-[r:CONTAINS_MODEL]->(m)
                        SET r.paper_id = $paper_id
                        """,
                    paper_id=pid,
                    name=m_name,
                    chat_id=cid,
                )
            for dataset in entities.get("datasets", [])[:25]:
                d_name = str(dataset or "").strip()
                if not d_name:
                    continue
                tx.run(
                    """
                        MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                        MATCH (d:Dataset {name: $name, chat_id: $chat_id})
                        MERGE (p)-[r:USES_DATASET]->(d)
                        SET r.paper_id = $paper_id
                        """,
                    paper_id=pid,
                    name=d_name,
                    chat_id=cid,
                )
            tx.commit()

    def create_triples_batch(
        self,
        chat_id: str,
        paper_id: str,
        triples: list[dict[str, Any]],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Batch create allowlisted triples with typed node labels & structured ACHIEVES edges."""
        from src.research_intelligence_system.knowledge_graph.canonicalize import (
            parse_achieves_object,
        )

        pid = str(paper_id)
        cid = str(chat_id)
        lmap = alias_lookup or {}

        def _label_clause(name: str) -> str:
            info = lmap.get(name.lower())
            if info and info.get("entity_type") in _ALLOWED_NODE_LABELS:
                return f":{validate_node_label(str(info['entity_type']))}"
            return ""

        with self.driver.session() as session, session.begin_transaction() as tx:
            for t in triples:
                subject = str(t.get("subject") or "").strip()
                relation = sanitize_cypher_relation(str(t.get("relation") or "RELATED_TO"))
                obj = str(t.get("object") or "").strip()
                confidence = float(t.get("confidence", 1.0))
                raw_faith = t.get("faithfulness_score")
                faithfulness_score = float(raw_faith) if raw_faith is not None else None
                if not subject or not obj:
                    continue
                s_lbl = _label_clause(subject)
                o_lbl = _label_clause(obj)
                s_aliases = list((lmap.get(subject.lower()) or {}).get("aliases") or [])
                o_aliases = list((lmap.get(obj.lower()) or {}).get("aliases") or [])
                try:
                    tx.run(
                        f"""
                            MERGE (s{s_lbl} {{name: $subject, chat_id: $chat_id}})
                            SET s.paper_ids = CASE
                                WHEN s.paper_ids IS NULL THEN [$paper_id]
                                WHEN $paper_id IN s.paper_ids THEN s.paper_ids
                                ELSE s.paper_ids + $paper_id
                            END,
                                s.aliases = CASE
                                WHEN size($s_aliases) = 0 THEN coalesce(s.aliases, [])
                                ELSE reduce(acc = coalesce(s.aliases, []), a IN $s_aliases |
                                    CASE WHEN a IN acc THEN acc ELSE acc + a END)
                            END
                            MERGE (o{o_lbl} {{name: $obj, chat_id: $chat_id}})
                            SET o.paper_ids = CASE
                                WHEN o.paper_ids IS NULL THEN [$paper_id]
                                WHEN $paper_id IN o.paper_ids THEN o.paper_ids
                                ELSE o.paper_ids + $paper_id
                            END,
                                o.aliases = CASE
                                WHEN size($o_aliases) = 0 THEN coalesce(o.aliases, [])
                                ELSE reduce(acc = coalesce(o.aliases, []), a IN $o_aliases |
                                    CASE WHEN a IN acc THEN acc ELSE acc + a END)
                            END
                            MERGE (s)-[r:{relation} {{paper_id: $paper_id}}]->(o)
                            SET r.confidence = $confidence,
                                r.faithfulness_score = $faithfulness_score
                            """,
                        subject=subject,
                        obj=obj,
                        chat_id=cid,
                        confidence=confidence,
                        paper_id=pid,
                        faithfulness_score=faithfulness_score,
                        s_aliases=s_aliases,
                        o_aliases=o_aliases,
                    )
                    # Also materialize structured (Model)-[:EVALUATED_ON {metric, score}]->(Dataset)
                    if relation == "ACHIEVES":
                        parsed_ach = parse_achieves_object(obj)
                        if parsed_ach is not None:
                            ds_name = str(parsed_ach["dataset"])
                            tx.run(
                                f"""
                                    MERGE (s{s_lbl} {{name: $subject, chat_id: $chat_id}})
                                    MERGE (d:Dataset {{name: $dataset, chat_id: $chat_id}})
                                    SET d.paper_ids = CASE
                                        WHEN d.paper_ids IS NULL THEN [$paper_id]
                                        WHEN $paper_id IN d.paper_ids THEN d.paper_ids
                                        ELSE d.paper_ids + $paper_id
                                    END
                                    MERGE (s)-[ev:EVALUATED_ON {{paper_id: $paper_id}}]->(d)
                                    SET ev.metric = $metric,
                                        ev.score = $score,
                                        ev.confidence = $confidence,
                                        ev.faithfulness_score = $faithfulness_score
                                    """,
                                subject=subject,
                                dataset=ds_name,
                                metric=str(parsed_ach["metric"]),
                                score=float(parsed_ach["score"]),
                                chat_id=cid,
                                paper_id=pid,
                                confidence=confidence,
                                faithfulness_score=faithfulness_score,
                            )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[NEO4J] batch triple failed ({relation}): {exc}")
            tx.commit()
        logger.info(f"[NEO4J] {len(triples)} triples stored paper_id={pid}")

    def create_citation_edges(
        self,
        chat_id: str,
        paper_id: str,
        references: list[dict[str, Any]],
    ) -> int:
        """Idempotently store `(:Paper)-[:CITES]->(:Paper|:ExternalPaper)` edges."""
        if not references:
            return 0
        pid = str(paper_id)
        cid = str(chat_id)
        created = 0
        with self.driver.session() as session, session.begin_transaction() as tx:
            tx.run(
                "MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})-[r:CITES]->() DELETE r",
                paper_id=pid,
                chat_id=cid,
            )
            for ref in references:
                linked_pid = str(ref.get("linked_paper_id") or "").strip()
                doi = str(ref.get("doi") or "").strip()
                arxiv_id = str(ref.get("arxiv_id") or "").strip()
                title = str(ref.get("title") or "").strip()[:300]
                if not linked_pid and not title and not doi and not arxiv_id:
                    continue
                resolved = bool(ref.get("resolved", False))
                if linked_pid and linked_pid != pid:
                    # MATCH existing same-chat Paper only (never overwrite another chat's node)
                    res = tx.run(
                        """
                            MATCH (src:Paper {paper_id: $paper_id, chat_id: $chat_id})
                            MATCH (dst:Paper {paper_id: $linked_pid, chat_id: $chat_id})
                            MERGE (src)-[r:CITES]->(dst)
                            SET r.paper_id = $paper_id,
                                r.confidence = 1.0,
                                r.doi = $doi,
                                r.arxiv_id = $arxiv_id,
                                r.resolved = $resolved
                            RETURN count(r) AS cnt
                            """,
                        paper_id=pid,
                        linked_pid=linked_pid,
                        chat_id=cid,
                        doi=doi,
                        arxiv_id=arxiv_id,
                        resolved=resolved,
                    )
                    rec = res.single()
                    if rec and int(rec["cnt"] or 0) > 0:
                        created += 1
                else:
                    ext_id = (
                        str(ref.get("external_id") or "").strip()
                        or doi
                        or arxiv_id
                        or title.lower()[:80]
                    )
                    year_val = ref.get("year")
                    try:
                        year_int = int(year_val) if year_val not in (None, "") else None
                    except (TypeError, ValueError):
                        year_int = None
                    tx.run(
                        """
                            MATCH (src:Paper {paper_id: $paper_id, chat_id: $chat_id})
                            MERGE (ext:ExternalPaper {external_id: $ext_id, chat_id: $chat_id})
                            SET ext.name = $title,
                                ext.title = $title,
                                ext.year = $year,
                                ext.doi = $doi,
                                ext.arxiv_id = $arxiv_id,
                                ext.url = $url,
                                ext.resolved = $resolved,
                                ext.resolved_source = $resolved_source,
                                ext.paper_id = $paper_id,
                                ext.paper_ids = CASE
                                    WHEN ext.paper_ids IS NULL THEN [$paper_id]
                                    WHEN $paper_id IN ext.paper_ids THEN ext.paper_ids
                                    ELSE ext.paper_ids + $paper_id
                                END
                            MERGE (src)-[r:CITES]->(ext)
                            SET r.paper_id = $paper_id,
                                r.confidence = $confidence,
                                r.resolved = $resolved
                            """,
                        paper_id=pid,
                        chat_id=cid,
                        ext_id=ext_id,
                        title=title or ext_id,
                        year=year_int,
                        doi=doi,
                        arxiv_id=arxiv_id,
                        url=str(ref.get("url") or "")[:500],
                        resolved=resolved,
                        resolved_source=str(ref.get("resolved_source") or ""),
                        confidence=1.0 if resolved else 0.6,
                    )
                    created += 1
            tx.commit()
        logger.info(f"[NEO4J] {created} citation edges stored paper_id={pid}")
        return created

    def get_subgraph(
        self,
        chat_id: str,
        entities: list[str],
        depth: int = 2,
    ) -> list[dict[str, Any]]:
        if not entities:
            return []
        safe_depth = max(1, min(int(depth), 3))
        return self._run(
            f"""
            MATCH (n {{chat_id: $chat_id}})
            WHERE n.name IN $entities
            MATCH path = (n)-[r*1..{safe_depth}]-(m {{chat_id: $chat_id}})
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

    def get_subgraph_text(self, chat_id: str, entities: list[str], depth: int = 2) -> str:
        triples = self.get_subgraph(chat_id, entities, depth=depth)
        if not triples:
            return ""
        lines = [
            f"{t['source']} {str(t['relation']).replace('_', ' ').lower()} {t['target']}"
            for t in triples
            if t.get("source") and t.get("target")
        ]
        return "\n".join(lines[:30])

    def get_chat_graph(
        self,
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

        count_rows = self._run(
            f"MATCH (n) WHERE {node_filter_sql} RETURN count(n) AS total",
            **params,
        )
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

        node_rows = self._run(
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
            node_type = next((lbl for lbl in labels if lbl in _ALLOWED_NODE_LABELS), "Entity")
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
        edge_count_rows = self._run(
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

        edge_rows = self._run(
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

    def get_nodes_by_type(self, chat_id: str, label: str) -> list[str]:
        try:
            safe_label = validate_node_label(label)
            results = self._run(
                f"MATCH (n:{safe_label} {{chat_id: $chat_id}}) RETURN n.name AS name",
                chat_id=str(chat_id),
            )
            return [str(r["name"]) for r in results if r.get("name")]
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] get_nodes_by_type failed ({label}): {exc}")
            return []

    def get_edges_by_type(
        self,
        chat_id: str,
        relation: str,
        strict: bool = False,
    ) -> list[dict[str, Any]]:
        try:
            safe_rel = sanitize_cypher_relation(relation)
            results = self._run(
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
            return results
        except Exception as exc:
            logger.warning(f"[NEO4J] get_edges_by_type failed ({relation}): {exc}")
            if strict:
                raise
            return []

    def delete_chat_graph(self, chat_id: str) -> bool:
        try:
            self._run("MATCH (n {chat_id: $chat_id}) DETACH DELETE n", chat_id=str(chat_id))
            logger.info(f"[NEO4J] deleted graph for chat_id={chat_id}")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] delete failed for chat_id={chat_id}: {exc}")
            return False

    def delete_paper_graph(self, paper_id: str, chat_id: str | None = None) -> bool:
        """Delete a paper's node/edges, prune `paper_ids` on shared nodes, and delete orphans."""
        pid = str(paper_id)
        try:
            with self.driver.session() as session, session.begin_transaction() as tx:
                if chat_id:
                    cid = str(chat_id)
                    tx.run(
                        "MATCH (s {chat_id: $chat_id})-[r {paper_id: $paper_id}]->() DELETE r",
                        chat_id=cid,
                        paper_id=pid,
                    )
                    tx.run(
                        "MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id}) DETACH DELETE p",
                        chat_id=cid,
                        paper_id=pid,
                    )
                    tx.run(
                        """
                        MATCH (n {chat_id: $chat_id})
                        WHERE $paper_id IN coalesce(n.paper_ids, [])
                        SET n.paper_ids = [x IN n.paper_ids WHERE x <> $paper_id],
                            n.paper_id = CASE WHEN n.paper_id = $paper_id THEN NULL ELSE n.paper_id END
                        """,
                        chat_id=cid,
                        paper_id=pid,
                    )
                    tx.run(
                        """
                        MATCH (n {chat_id: $chat_id})
                        WHERE NOT n:Paper
                          AND NOT (n)--()
                          AND (n.paper_id IS NULL OR n.paper_id = $paper_id OR size(coalesce(n.paper_ids, [])) = 0)
                        DELETE n
                        """,
                        chat_id=cid,
                        paper_id=pid,
                    )
                else:
                    tx.run("MATCH ()-[r {paper_id: $paper_id}]->() DELETE r", paper_id=pid)
                    tx.run("MATCH (p:Paper {paper_id: $paper_id}) DETACH DELETE p", paper_id=pid)
                    tx.run(
                        """
                        MATCH (n)
                        WHERE $paper_id IN coalesce(n.paper_ids, [])
                        SET n.paper_ids = [x IN n.paper_ids WHERE x <> $paper_id],
                            n.paper_id = CASE WHEN n.paper_id = $paper_id THEN NULL ELSE n.paper_id END
                        """,
                        paper_id=pid,
                    )
                    tx.run(
                        """
                        MATCH (n)
                        WHERE NOT n:Paper
                          AND NOT (n)--()
                          AND (n.paper_id IS NULL OR n.paper_id = $paper_id OR size(coalesce(n.paper_ids, [])) = 0)
                        DELETE n
                        """,
                        paper_id=pid,
                    )
                tx.commit()
            logger.info(f"[NEO4J] deleted graph for paper_id={pid}")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] delete paper failed for paper_id={pid}: {exc}")
            return False

    def list_chat_ids(self) -> list[str]:
        results = self._run(
            "MATCH (n) WHERE n.chat_id IS NOT NULL RETURN DISTINCT n.chat_id AS chat_id"
        )
        return [str(r["chat_id"]) for r in results if r.get("chat_id")]

    def health_check(self) -> bool:
        try:
            self._run("RETURN 1")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Neo4j health check failed: {exc}")
            return False


async def check_neo4j_health(timeout_s: float = 2.0) -> bool:
    try:
        loop = asyncio.get_running_loop()
        return await asyncio.wait_for(
            loop.run_in_executor(None, lambda: Neo4jService().health_check()),
            timeout=timeout_s,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Neo4j health check failed: {exc}")
        return False
