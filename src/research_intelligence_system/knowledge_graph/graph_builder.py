"""Thin graph builder delegating all Cypher queries to `Neo4jService`."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="graph_builder")


class GraphBuilder:
    def __init__(self, neo4j: Neo4jService | None = None) -> None:
        self.neo4j = neo4j if neo4j is not None else Neo4jService()

    def build_sync(
        self,
        chat_id: str,
        paper_id: str,
        filename: str,
        entities: dict[str, Any],
        triples: list[dict[str, Any]],
        alias_lookup: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        """Build paper node, canonical typed entity nodes, links, and typed triples."""
        self.neo4j.create_paper_node(chat_id, paper_id, filename)
        self.neo4j.create_entity_nodes(chat_id, paper_id, entities, alias_lookup=alias_lookup)
        self.neo4j.link_paper_entities(chat_id, paper_id, entities)
        if triples:
            self.neo4j.create_triples_batch(chat_id, paper_id, triples, alias_lookup=alias_lookup)
        logger.info(
            f"[GRAPH] built: paper_id={paper_id} "
            f"entities={sum(len(v) for v in entities.values() if isinstance(v, list))} "
            f"triples={len(triples)}"
        )

    async def build(
        self,
        chat_id: str,
        paper_id: str,
        entities: dict[str, Any],
        triples: list[dict[str, Any]],
        filename: str = "",
    ) -> None:
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            _POOL,
            self.build_sync,
            chat_id,
            paper_id,
            filename,
            entities,
            triples,
        )

    async def delete_chat_graph(self, chat_id: str) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_POOL, self.neo4j.delete_chat_graph, chat_id)

    async def delete_paper_graph(self, paper_id: str, chat_id: str | None = None) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(_POOL, self.neo4j.delete_paper_graph, paper_id, chat_id)

    async def build_citations(
        self,
        chat_id: str,
        paper_id: str,
        references: list[dict[str, Any]],
    ) -> int:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            _POOL, self.neo4j.create_citation_edges, chat_id, paper_id, references
        )
