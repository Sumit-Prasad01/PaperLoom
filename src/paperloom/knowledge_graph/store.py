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
            ON CREATE SET p.chat_id = $chat_id,
                          p.filename = $filename
            ON MATCH SET p.filename = CASE
                WHEN p.chat_id = $chat_id THEN $filename
                ELSE p.filename
            END
            """,
            paper_id=str(paper_id),
            chat_id=str(chat_id),
            filename=filename,
        )

    # Write methods delegate cleanly to knowledge_graph.writes (mirroring queries.py)
    def create_entity_nodes(
        self,
        chat_id: str,
        paper_id: str,
        entities: dict[str, Any],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        from src.paperloom.knowledge_graph.writes import create_entity_nodes

        create_entity_nodes(self, chat_id, paper_id, entities, alias_lookup=alias_lookup)

    def link_paper_entities(self, chat_id: str, paper_id: str, entities: dict[str, Any]) -> None:
        from src.paperloom.knowledge_graph.writes import link_paper_entities

        link_paper_entities(self, chat_id, paper_id, entities)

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
        from src.paperloom.knowledge_graph.writes import write_single_triple

        write_single_triple(tx, cid, pid, s_lbl, o_lbl, relation, row)

    def create_triples_batch(
        self,
        chat_id: str,
        paper_id: str,
        triples: list[dict[str, Any]],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """UNWIND batching grouped by schema tuple; isolated per-triple retry on failure (F-08)."""
        from src.paperloom.knowledge_graph.writes import create_triples_batch

        create_triples_batch(self, chat_id, paper_id, triples, alias_lookup=alias_lookup)

    def create_citation_edges(
        self, chat_id: str, paper_id: str, references: list[dict[str, Any]]
    ) -> int:
        from src.paperloom.knowledge_graph.writes import create_citation_edges

        return create_citation_edges(self, chat_id, paper_id, references)

    def delete_chat_graph(self, chat_id: str) -> bool:
        try:
            self._run("MATCH (n {chat_id: $chat_id}) DETACH DELETE n", chat_id=str(chat_id))
            logger.info(f"[NEO4J] deleted graph for chat_id={chat_id}")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[NEO4J] delete failed for chat_id={chat_id}: {exc}")
            return False

    def delete_paper_graph(self, paper_id: str, chat_id: str) -> bool:
        if not chat_id or not str(chat_id).strip():
            raise ValueError("chat_id is required and must be non-empty for delete_paper_graph")
        pid = str(paper_id)
        cid = str(chat_id).strip()
        params: dict[str, Any] = {"paper_id": pid, "chat_id": cid}
        try:
            with self.driver.session() as session, session.begin_transaction() as tx:
                tx.run(
                    "MATCH (s {chat_id: $chat_id})-[r {paper_id: $paper_id}]->() DELETE r",
                    **params,
                )
                tx.run(
                    "MATCH (p:Paper {paper_id: $paper_id, chat_id: $chat_id}) DETACH DELETE p",
                    **params,
                )
                tx.run(
                    """
                    MATCH (n {chat_id: $chat_id})
                    WHERE $paper_id IN coalesce(n.paper_ids, [])
                    SET n.paper_ids = [x IN n.paper_ids WHERE x <> $paper_id],
                        n.paper_id = CASE WHEN n.paper_id = $paper_id THEN NULL ELSE n.paper_id END
                    """,
                    **params,
                )
                tx.run(
                    """
                    MATCH (n {chat_id: $chat_id})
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
