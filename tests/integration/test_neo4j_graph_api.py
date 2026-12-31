"""Integration test verifying Neo4j indexes, multi-metric EVALUATED_ON (F-08), and graph filters."""

from __future__ import annotations

import uuid

import pytest

from api.schemas import GraphResponse
from src.paperloom.knowledge_graph.store import Neo4jService, ensure_neo4j_schema


@pytest.mark.integration
@pytest.mark.asyncio
async def test_neo4j_seeded_graph_filters_indexes_and_multimetric_edges() -> None:
    chat_id = f"it-p2-{uuid.uuid4()}"
    empty_chat_id = f"it-p2-empty-{uuid.uuid4()}"
    paper_1 = str(uuid.uuid4())
    paper_2 = str(uuid.uuid4())
    ensure_neo4j_schema()
    neo4j = Neo4jService()

    try:
        idx_rows = neo4j._run("SHOW INDEXES YIELD name RETURN name")
        idx_names = {str(r["name"]) for r in idx_rows}
        assert "model_chat_name" in idx_names
        assert "entity_chat_name" in idx_names

        empty_res = GraphResponse(**neo4j.get_chat_graph(empty_chat_id))
        assert empty_res.nodes == []
        assert empty_res.edges == []
        assert empty_res.total_nodes == 0
        assert empty_res.truncated is False

        await neo4j.build_paper_graph(
            chat_id=chat_id,
            paper_id=paper_1,
            filename="paper_one.pdf",
            entities={
                "models": ["SparseSciBERT"],
                "datasets": ["SciFact"],
                "metrics": ["F1"],
                "methods": [],
                "tasks": [],
            },
            triples=[
                {
                    "subject": "SparseSciBERT",
                    "relation": "ACHIEVES",
                    "object": "74.2 F1 on SciFact",
                    "confidence": 0.95,
                    "faithfulness_score": 0.9,
                },
                {
                    "subject": "SparseSciBERT",
                    "relation": "ACHIEVES",
                    "object": "81.5 Precision on SciFact",
                    "confidence": 0.92,
                    "faithfulness_score": 0.88,
                },
            ],
            alias_lookup={
                "sparsescibert": {"entity_type": "Model", "aliases": []},
                "scifact": {"entity_type": "Dataset", "aliases": []},
            },
        )
        await neo4j.build_paper_graph(
            chat_id=chat_id,
            paper_id=paper_2,
            filename="paper_two.pdf",
            entities={
                "models": ["GraphFormer"],
                "datasets": ["OGBN-Arxiv"],
                "metrics": ["Accuracy"],
                "methods": [],
                "tasks": [],
            },
            triples=[
                {
                    "subject": "GraphFormer",
                    "relation": "EVALUATED_ON",
                    "object": "OGBN-Arxiv",
                    "confidence": 0.45,
                    "faithfulness_score": 0.6,
                }
            ],
            alias_lookup={
                "graphformer": {"entity_type": "Model", "aliases": []},
                "ogbn-arxiv": {"entity_type": "Dataset", "aliases": []},
            },
        )

        full = GraphResponse(**neo4j.get_chat_graph(chat_id, limit=50))
        eval_p1 = [e for e in full.edges if e.relation == "EVALUATED_ON" and e.paper_id == paper_1]
        assert {e.metric for e in eval_p1} == {"F1", "Precision"}

        unlabeled = neo4j._run(
            "MATCH (n {chat_id: $chat_id}) WHERE size(labels(n)) = 0 RETURN count(n) AS cnt",
            chat_id=chat_id,
        )
        assert int(unlabeled[0]["cnt"]) == 0

        high_conf = GraphResponse(**neo4j.get_chat_graph(chat_id, min_confidence=0.8, limit=50))
        assert all((e.confidence or 0.0) >= 0.8 for e in high_conf.edges)

        p1_only = GraphResponse(**neo4j.get_chat_graph(chat_id, paper_id=paper_1, limit=50))
        p1_names = {n.name for n in p1_only.nodes}
        assert {"SparseSciBERT", "SciFact"} <= p1_names
        assert {"GraphFormer", "OGBN-Arxiv", "paper_two.pdf"}.isdisjoint(p1_names)
        assert all(n.paper_id in (paper_1, None) for n in p1_only.nodes)
    finally:
        neo4j.delete_chat_graph(chat_id)
        neo4j.delete_chat_graph(empty_chat_id)
