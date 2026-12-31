"""Neo4j graph store: schema indexes, UNWIND batching, keyed EVALUATED_ON, safe writes (F-08)."""

from __future__ import annotations

import asyncio
import re
import threading
from typing import Any

from neo4j import Driver, GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from src.paperloom.config.settings import settings
from src.paperloom.domain.schemas import VALID_RELATIONS
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_NODE_LABELS = frozenset(
    {"Model", "Dataset", "Task", "Metric", "Method", "Paper", "ExternalPaper", "Entity"}
)
ALLOWED_RELATIONS = frozenset(VALID_RELATIONS) | {
    "RELATED_TO",
    "CONTAINS_MODEL",
    "USES_DATASET",
    "CITES",
}
_CYPHER_IDENT_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")

_SCHEMA_STATEMENTS: tuple[str, ...] = (
    "CREATE CONSTRAINT paper_id_unique IF NOT EXISTS FOR (p:Paper) REQUIRE p.paper_id IS UNIQUE",
    "CREATE INDEX model_chat_name IF NOT EXISTS FOR (n:Model) ON (n.chat_id, n.name)",
    "CREATE INDEX dataset_chat_name IF NOT EXISTS FOR (n:Dataset) ON (n.chat_id, n.name)",
    "CREATE INDEX task_chat_name IF NOT EXISTS FOR (n:Task) ON (n.chat_id, n.name)",
    "CREATE INDEX metric_chat_name IF NOT EXISTS FOR (n:Metric) ON (n.chat_id, n.name)",
    "CREATE INDEX method_chat_name IF NOT EXISTS FOR (n:Method) ON (n.chat_id, n.name)",
    "CREATE INDEX entity_chat_name IF NOT EXISTS FOR (n:Entity) ON (n.chat_id, n.name)",
    "CREATE INDEX ext_paper_chat_id IF NOT EXISTS FOR (n:ExternalPaper) ON (n.chat_id, n.external_id)",
)


def sanitize_cypher_relation(relation: str) -> str:
    cleaned = (relation or "").strip().upper().replace(" ", "_").replace("-", "_")
    cleaned = "".join(c for c in cleaned if c.isalnum() or c == "_")
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    if not cleaned or not _CYPHER_IDENT_RE.match(cleaned) or cleaned not in ALLOWED_RELATIONS:
        return "RELATED_TO"
    return cleaned


def validate_node_label(label: str) -> str:
    if label not in ALLOWED_NODE_LABELS:
        raise ValueError(f"Unsupported graph node label: {label!r}")
    return label


class _Neo4jDriver:
    _instance: Driver | None = None
    _schema_ready: bool = False
    _lock = threading.Lock()

    @classmethod
    def get(cls) -> Driver:
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    logger.info("Connecting to Neo4j …")
                    driver = GraphDatabase.driver(
                        settings.NEO4J_URI,
                        auth=(settings.NEO4J_USER, settings.NEO4J_PASSWORD),
                        max_connection_pool_size=10,
                    )
                    driver.verify_connectivity()
                    cls._instance = driver
                    cls._schema_ready = False
                    logger.info("Neo4j connected.")
        return cls._instance

    @classmethod
    def ensure_schema(cls, driver: Driver) -> None:
        if cls._schema_ready:
            return
        with cls._lock:
            if cls._schema_ready:
                return
            with driver.session() as session:
                for stmt in _SCHEMA_STATEMENTS:
                    try:
                        session.run(stmt)
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(f"[NEO4J] schema statement skipped ({stmt[:48]}): {exc}")
            cls._schema_ready = True

    @classmethod
    def close(cls) -> None:
        with cls._lock:
            if cls._instance is not None:
                try:
                    cls._instance.close()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[NEO4J] close error: {exc}")
                cls._instance = None
                cls._schema_ready = False


def close_neo4j_driver() -> None:
    _Neo4jDriver.close()


def ensure_neo4j_schema() -> None:
    """Idempotently create Neo4j constraints and composite indexes (called on startup)."""
    _Neo4jDriver.ensure_schema(_Neo4jDriver.get())


class Neo4jService:
    """Primary Neo4j graph store scoped per `chat_id`."""

    def __init__(self, driver: Driver | None = None) -> None:
        self.driver = driver if driver is not None else _Neo4jDriver.get()

    def close(self) -> None:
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

    def ensure_schema(self) -> None:
        _Neo4jDriver.ensure_schema(self.driver)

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
        type_map = {
            "models": "Model",
            "datasets": "Dataset",
            "tasks": "Task",
            "metrics": "Metric",
            "methods": "Method",
        }
        pid, cid = str(paper_id), str(chat_id)
        lmap = alias_lookup or {}
        with self.driver.session() as session, session.begin_transaction() as tx:
            for entity_type, raw_label in type_map.items():
                label = validate_node_label(raw_label)
                rows = [
                    {
                        "name": str(name).strip(),
                        "aliases": list(
                            (lmap.get(str(name).strip().lower()) or {}).get("aliases") or []
                        ),
                    }
                    for name in entities.get(entity_type, [])[:25]
                    if len(str(name or "").strip()) >= 2
                ]
                if not rows:
                    continue
                tx.run(
                    f"""
                    UNWIND $rows AS row
                    MERGE (n:{label} {{name: row.name, chat_id: $chat_id}})
                    SET n.paper_id = $paper_id,
                        n.paper_ids = CASE
                            WHEN n.paper_ids IS NULL THEN [$paper_id]
                            WHEN $paper_id IN n.paper_ids THEN n.paper_ids
                            ELSE n.paper_ids + $paper_id
                        END,
                        n.aliases = CASE
                            WHEN size(row.aliases) = 0 THEN coalesce(n.aliases, [])
                            ELSE reduce(acc = coalesce(n.aliases, []), a IN row.aliases |
                                CASE WHEN a IN acc THEN acc ELSE acc + a END)
                        END
                    """,
                    rows=rows,
                    chat_id=cid,
                    paper_id=pid,
                )
            tx.commit()

    def link_paper_entities(self, chat_id: str, paper_id: str, entities: dict[str, Any]) -> None:
        pid, cid = str(paper_id), str(chat_id)
        with self.driver.session() as session, session.begin_transaction() as tx:
            models = [
                str(m).strip() for m in entities.get("models", [])[:25] if str(m or "").strip()
            ]
            if models:
                tx.run(
                    """
                    UNWIND $names AS name
                    MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                    MATCH (m:Model {name: name, chat_id: $chat_id})
                    MERGE (p)-[r:CONTAINS_MODEL]->(m)
                    SET r.paper_id = $paper_id
                    """,
                    names=models,
                    paper_id=pid,
                    chat_id=cid,
                )
            datasets = [
                str(d).strip() for d in entities.get("datasets", [])[:25] if str(d or "").strip()
            ]
            if datasets:
                tx.run(
                    """
                    UNWIND $names AS name
                    MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id})
                    MATCH (d:Dataset {name: name, chat_id: $chat_id})
                    MERGE (p)-[r:USES_DATASET]->(d)
                    SET r.paper_id = $paper_id
                    """,
                    names=datasets,
                    paper_id=pid,
                    chat_id=cid,
                )
            tx.commit()

    def _write_single_triple(
        self,
        tx: Any,
        cid: str,
        pid: str,
        s_lbl: str,
        o_lbl: str,
        relation: str,
        row: dict[str, Any],
    ) -> None:
        tx.run(
            f"""
            MERGE (s:{s_lbl} {{name: $subject, chat_id: $chat_id}})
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
            MERGE (o:{o_lbl} {{name: $obj, chat_id: $chat_id}})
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
            subject=row["subject"],
            obj=row["obj"],
            chat_id=cid,
            paper_id=pid,
            confidence=row["confidence"],
            faithfulness_score=row["faithfulness_score"],
            s_aliases=row["s_aliases"],
            o_aliases=row["o_aliases"],
        )
        ach = row.get("achieves")
        if ach is not None:
            tx.run(
                f"""
                MERGE (s:{s_lbl} {{name: $subject, chat_id: $chat_id}})
                MERGE (d:Dataset {{name: $dataset, chat_id: $chat_id}})
                SET d.paper_ids = CASE
                    WHEN d.paper_ids IS NULL THEN [$paper_id]
                    WHEN $paper_id IN d.paper_ids THEN d.paper_ids
                    ELSE d.paper_ids + $paper_id
                END
                MERGE (s)-[ev:EVALUATED_ON {{paper_id: $paper_id, metric: $metric}}]->(d)
                SET ev.score = $score,
                    ev.confidence = $confidence,
                    ev.faithfulness_score = $faithfulness_score
                """,
                subject=row["subject"],
                dataset=ach["dataset"],
                metric=ach["metric"],
                score=ach["score"],
                chat_id=cid,
                paper_id=pid,
                confidence=row["confidence"],
                faithfulness_score=row["faithfulness_score"],
            )

    def create_triples_batch(
        self,
        chat_id: str,
        paper_id: str,
        triples: list[dict[str, Any]],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """UNWIND batching grouped by schema tuple; isolated per-triple retry on failure (F-08)."""
        from src.paperloom.knowledge_graph.canonicalize import parse_achieves_object

        pid, cid = str(paper_id), str(chat_id)
        lmap = alias_lookup or {}

        def _label_name(name: str) -> str:
            info = lmap.get(name.lower())
            if info and info.get("entity_type") in ALLOWED_NODE_LABELS:
                return validate_node_label(str(info["entity_type"]))
            return "Entity"

        grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
        for t in triples:
            subject = str(t.get("subject") or "").strip()
            relation = sanitize_cypher_relation(str(t.get("relation") or "RELATED_TO"))
            obj = str(t.get("object") or "").strip()
            if not subject or not obj:
                continue
            raw_faith = t.get("faithfulness_score")
            parsed_ach = parse_achieves_object(obj) if relation == "ACHIEVES" else None
            row = {
                "subject": subject,
                "obj": obj,
                "confidence": float(t.get("confidence", 1.0)),
                "faithfulness_score": float(raw_faith) if raw_faith is not None else None,
                "s_aliases": list((lmap.get(subject.lower()) or {}).get("aliases") or []),
                "o_aliases": list((lmap.get(obj.lower()) or {}).get("aliases") or []),
                "achieves": (
                    {
                        "dataset": str(parsed_ach["dataset"]),
                        "metric": str(parsed_ach["metric"]),
                        "score": float(parsed_ach["score"]),
                    }
                    if parsed_ach is not None
                    else None
                ),
            }
            grouped.setdefault((_label_name(subject), _label_name(obj), relation), []).append(row)

        for (s_lbl, o_lbl, relation), rows in grouped.items():
            try:
                with self.driver.session() as session, session.begin_transaction() as tx:
                    tx.run(
                        f"""
                        UNWIND $rows AS row
                        MERGE (s:{s_lbl} {{name: row.subject, chat_id: $chat_id}})
                        SET s.paper_ids = CASE
                            WHEN s.paper_ids IS NULL THEN [$paper_id]
                            WHEN $paper_id IN s.paper_ids THEN s.paper_ids
                            ELSE s.paper_ids + $paper_id
                        END,
                            s.aliases = CASE
                            WHEN size(row.s_aliases) = 0 THEN coalesce(s.aliases, [])
                            ELSE reduce(acc = coalesce(s.aliases, []), a IN row.s_aliases |
                                CASE WHEN a IN acc THEN acc ELSE acc + a END)
                        END
                        MERGE (o:{o_lbl} {{name: row.obj, chat_id: $chat_id}})
                        SET o.paper_ids = CASE
                            WHEN o.paper_ids IS NULL THEN [$paper_id]
                            WHEN $paper_id IN o.paper_ids THEN o.paper_ids
                            ELSE o.paper_ids + $paper_id
                        END,
                            o.aliases = CASE
                            WHEN size(row.o_aliases) = 0 THEN coalesce(o.aliases, [])
                            ELSE reduce(acc = coalesce(o.aliases, []), a IN row.o_aliases |
                                CASE WHEN a IN acc THEN acc ELSE acc + a END)
                        END
                        MERGE (s)-[r:{relation} {{paper_id: $paper_id}}]->(o)
                        SET r.confidence = row.confidence,
                            r.faithfulness_score = row.faithfulness_score
                        """,
                        rows=rows,
                        chat_id=cid,
                        paper_id=pid,
                    )
                    ach_rows = [r for r in rows if r["achieves"] is not None]
                    if ach_rows:
                        tx.run(
                            f"""
                            UNWIND $rows AS row
                            MERGE (s:{s_lbl} {{name: row.subject, chat_id: $chat_id}})
                            MERGE (d:Dataset {{name: row.achieves.dataset, chat_id: $chat_id}})
                            SET d.paper_ids = CASE
                                WHEN d.paper_ids IS NULL THEN [$paper_id]
                                WHEN $paper_id IN d.paper_ids THEN d.paper_ids
                                ELSE d.paper_ids + $paper_id
                            END
                            MERGE (s)-[ev:EVALUATED_ON {{paper_id: $paper_id, metric: row.achieves.metric}}]->(d)
                            SET ev.score = row.achieves.score,
                                ev.confidence = row.confidence,
                                ev.faithfulness_score = row.faithfulness_score
                            """,
                            rows=ach_rows,
                            chat_id=cid,
                            paper_id=pid,
                        )
                    tx.commit()
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    f"[NEO4J] UNWIND batch failed ({relation}); retrying per triple: {exc}"
                )
                for row in rows:
                    try:
                        with self.driver.session() as session, session.begin_transaction() as tx:
                            self._write_single_triple(tx, cid, pid, s_lbl, o_lbl, relation, row)
                            tx.commit()
                    except Exception as inner_exc:  # noqa: BLE001
                        logger.warning(f"[NEO4J] isolated triple failed ({relation}): {inner_exc}")

    def create_citation_edges(
        self, chat_id: str, paper_id: str, references: list[dict[str, Any]]
    ) -> int:
        if not references:
            return 0
        pid, cid = str(paper_id), str(chat_id)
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
                    res = tx.run(
                        """
                        MATCH (src:Paper {paper_id: $paper_id, chat_id: $chat_id})
                        MATCH (dst:Paper {paper_id: $linked_pid, chat_id: $chat_id})
                        MERGE (src)-[r:CITES]->(dst)
                        SET r.paper_id = $paper_id, r.confidence = 1.0,
                            r.doi = $doi, r.arxiv_id = $arxiv_id, r.resolved = $resolved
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
                        SET ext.name = $title, ext.title = $title, ext.year = $year,
                            ext.doi = $doi, ext.arxiv_id = $arxiv_id,
                            ext.url = $url, ext.resolved = $resolved,
                            ext.resolved_source = $resolved_source,
                            ext.paper_id = $paper_id,
                            ext.paper_ids = CASE
                                WHEN ext.paper_ids IS NULL THEN [$paper_id]
                                WHEN $paper_id IN ext.paper_ids THEN ext.paper_ids
                                ELSE ext.paper_ids + $paper_id
                            END
                        MERGE (src)-[r:CITES]->(ext)
                        SET r.paper_id = $paper_id,
                            r.confidence = $confidence, r.resolved = $resolved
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
        return created

    def delete_chat_graph(self, chat_id: str) -> bool:
        try:
            self._run("MATCH (n {chat_id: $chat_id}) DETACH DELETE n", chat_id=str(chat_id))
            logger.info(f"[NEO4J] deleted graph for chat_id={chat_id}")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] delete failed for chat_id={chat_id}: {exc}")
            return False

    def delete_paper_graph(self, paper_id: str, chat_id: str | None = None) -> bool:
        pid = str(paper_id)
        scope = "{chat_id: $chat_id}" if chat_id else ""
        params: dict[str, Any] = {"paper_id": pid}
        if chat_id:
            params["chat_id"] = str(chat_id)
        try:
            with self.driver.session() as session, session.begin_transaction() as tx:
                if chat_id:
                    tx.run(
                        "MATCH (s {chat_id: $chat_id})-[r {paper_id: $paper_id}]->() DELETE r",
                        **params,
                    )
                    tx.run(
                        "MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id}) DETACH DELETE p",
                        **params,
                    )
                else:
                    tx.run("MATCH ()-[r {paper_id: $paper_id}]->() DELETE r", **params)
                    tx.run("MATCH (p:Paper {paper_id: $paper_id}) DETACH DELETE p", **params)
                tx.run(
                    f"""
                    MATCH (n {scope})
                    WHERE $paper_id IN coalesce(n.paper_ids, [])
                    SET n.paper_ids = [x IN n.paper_ids WHERE x <> $paper_id],
                        n.paper_id = CASE WHEN n.paper_id = $paper_id THEN NULL ELSE n.paper_id END
                    """,
                    **params,
                )
                tx.run(
                    f"""
                    MATCH (n {scope})
                    WHERE NOT n:Paper AND NOT (n)--()
                      AND (n.paper_id IS NULL OR n.paper_id = $paper_id OR size(coalesce(n.paper_ids, [])) = 0)
                    DELETE n
                    """,
                    **params,
                )
                tx.commit()
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] delete paper failed for paper_id={pid}: {exc}")
            return False

    async def build_paper_graph(
        self,
        chat_id: str,
        paper_id: str,
        filename: str,
        entities: dict[str, Any],
        triples: list[dict[str, Any]],
        references: list[dict[str, Any]] | None = None,
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Build paper node, entity nodes, paper-entity links, triples, and citations."""
        await run_in_executor(self.create_paper_node, chat_id, paper_id, filename)
        await run_in_executor(self.create_entity_nodes, chat_id, paper_id, entities, alias_lookup)
        await run_in_executor(self.link_paper_entities, chat_id, paper_id, entities)
        if triples:
            await run_in_executor(
                self.create_triples_batch, chat_id, paper_id, triples, alias_lookup
            )
        if references:
            await run_in_executor(self.create_citation_edges, chat_id, paper_id, references)

    def health_check(self) -> bool:
        try:
            self._run("RETURN 1")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Neo4j health check failed: {exc}")
            return False

    # Read methods delegate cleanly to knowledge_graph.queries so callers never touch ._run
    def get_subgraph(
        self, chat_id: str, entities: list[str], depth: int = 2
    ) -> list[dict[str, Any]]:
        from src.paperloom.knowledge_graph.queries import get_subgraph

        return get_subgraph(self, chat_id, entities, depth=depth)

    def get_subgraph_text(self, chat_id: str, entities: list[str], depth: int = 2) -> str:
        from src.paperloom.knowledge_graph.queries import get_subgraph_text

        return get_subgraph_text(self, chat_id, entities, depth=depth)

    def get_chat_graph(
        self,
        chat_id: str,
        paper_id: str | None = None,
        min_confidence: float | None = None,
        limit: int = 300,
        include_citations: bool = True,
    ) -> dict[str, Any]:
        from src.paperloom.knowledge_graph.queries import get_chat_graph

        return get_chat_graph(
            self,
            chat_id,
            paper_id=paper_id,
            min_confidence=min_confidence,
            limit=limit,
            include_citations=include_citations,
        )

    def get_nodes_by_type(self, chat_id: str, label: str) -> list[str]:
        from src.paperloom.knowledge_graph.queries import get_nodes_by_type

        return get_nodes_by_type(self, chat_id, label)

    def get_edges_by_type(
        self, chat_id: str, relation: str, strict: bool = False
    ) -> list[dict[str, Any]]:
        from src.paperloom.knowledge_graph.queries import get_edges_by_type

        return get_edges_by_type(self, chat_id, relation, strict=strict)

    def count_entity_graph(
        self, chat_id: str, prefix_paper_ids: list[str] | None = None
    ) -> tuple[int, int]:
        from src.paperloom.knowledge_graph.queries import count_entity_graph

        return count_entity_graph(self, chat_id, prefix_paper_ids=prefix_paper_ids)

    def export_entity_triples(self, chat_id: str, limit: int = 1000) -> list[dict[str, Any]]:
        from src.paperloom.knowledge_graph.queries import export_entity_triples

        return export_entity_triples(self, chat_id, limit=limit)

    def list_chat_ids(self) -> list[str]:
        from src.paperloom.knowledge_graph.queries import list_chat_ids

        return list_chat_ids(self)


async def check_neo4j_health(timeout_s: float = 2.0) -> bool:
    try:
        return await asyncio.wait_for(
            run_in_executor(lambda: Neo4jService().health_check()),
            timeout=timeout_s,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Neo4j health check failed: {exc}")
        return False
