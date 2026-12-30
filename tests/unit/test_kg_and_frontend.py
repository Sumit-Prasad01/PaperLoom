"""Unit tests for Neo4jService, GraphBuilder, GraphEvolutionTracker, and Streamlit helpers."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from frontend import analysis_ui, export_ui, graph_ui, state
from frontend import app as fe_app
from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import (
    Neo4jService,
    sanitize_cypher_relation,
    validate_node_label,
)


class _FakeNeo4jResult:
    def __init__(self, rows):
        self._rows = rows

    def __iter__(self):
        return iter(self._rows)

    def single(self):
        return self._rows[0] if self._rows else None


class _FakeNeo4jTx:
    def __init__(self, log):
        self.log = log

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return None

    def run(self, query, **params):
        self.log.append((query, params))
        return _FakeNeo4jResult([{"cnt": 1}])

    def commit(self):
        return None


class _FakeNeo4jSession:
    def __init__(self, log, rows=None):
        self.log = log
        self.rows = rows or []

    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return None

    def begin_transaction(self):
        return _FakeNeo4jTx(self.log)

    def run(self, query, **params):
        self.log.append((query, params))
        return _FakeNeo4jResult(self.rows)


class _FakeNeo4jDriver:
    def __init__(self, rows=None):
        self.log = []
        self.rows = rows or []

    def session(self):
        return _FakeNeo4jSession(self.log, self.rows)


def test_neo4j_allowlists_and_paper_ids_tracking():
    assert sanitize_cypher_relation("achieves") == "ACHIEVES"
    assert sanitize_cypher_relation("DROP; MATCH (n)") == "RELATED_TO"
    assert sanitize_cypher_relation("UNKNOWN_REL") == "RELATED_TO"
    assert validate_node_label("Model") == "Model"
    with pytest.raises(ValueError):
        validate_node_label("ArbitraryLabel")

    drv = _FakeNeo4jDriver()
    neo = Neo4jService(driver=drv)
    neo.create_entity_nodes("c1", "p1", {"models": ["BERT"], "datasets": ["GLUE"]})
    assert any("n.paper_ids" in q for q, _ in drv.log)

    drv.log.clear()
    created = neo.create_citation_edges(
        "c1", "p1", [{"title": "Attention", "linked_paper_id": "p2"}]
    )
    assert created == 1
    assert any("MATCH (dst:Paper" in q and "MERGE (dst:Paper" not in q for q, _ in drv.log)

    drv.log.clear()
    assert neo.delete_paper_graph("p1", chat_id="c1") is True
    assert any("paper_ids" in q for q, _ in drv.log)

    builder = GraphBuilder(neo4j=neo)
    drv.log.clear()
    builder.build_sync(
        "c1",
        "p1",
        "a.pdf",
        {"models": ["BERT"], "datasets": ["GLUE"]},
        [{"subject": "BERT", "relation": "EVALUATED_ON", "object": "GLUE"}],
    )
    assert any("CONTAINS_MODEL" in q for q, _ in drv.log)


def test_neo4j_get_edges_strict_and_depth_clamping():
    drv = _FakeNeo4jDriver(
        rows=[
            {
                "subject": "BERT",
                "object": "GLUE",
                "model": "BERT",
                "dataset": "GLUE",
                "task": "GLUE",
                "relation": "EVALUATED_ON",
                "confidence": 0.9,
            }
        ]
    )
    neo = Neo4jService(driver=drv)
    edges = neo.get_edges_by_type("c1", "EVALUATED_ON")
    assert edges[0]["subject"] == "BERT"
    assert edges[0]["object"] == "GLUE"

    drv.log.clear()
    neo.get_subgraph("c1", ["BERT"], depth=99)
    assert any("*1..3" in q for q, _ in drv.log)


def test_evolution_tracker_curve_velocity_and_persistent_gaps():
    snaps = [
        SimpleNamespace(
            snapshot_order=1,
            paper_id="p1",
            paper_year=2020,
            paper_label="Paper A",
            node_count=5,
            edge_count=4,
            gap_count=2,
            node_delta=5,
            edge_delta=4,
            gaps_closed=0,
            gaps_opened=2,
            closure_rate=0.0,
            velocity=0.0,
            gaps_detail=[
                {
                    "key": "gap one",
                    "text": "Gap One",
                    "novelty": 8.0,
                    "evidence_score": 0.7,
                    "paper_id": "p1",
                },
                {
                    "key": "gap two",
                    "text": "Gap Two",
                    "novelty": 6.0,
                    "evidence_score": 0.5,
                    "paper_id": "p1",
                },
            ],
        ),
        SimpleNamespace(
            snapshot_order=2,
            paper_id="p2",
            paper_year=2022,
            paper_label="Paper B",
            node_count=8,
            edge_count=7,
            gap_count=1,
            node_delta=3,
            edge_delta=3,
            gaps_closed=1,
            gaps_opened=0,
            closure_rate=0.5,
            velocity=0.5,
            gaps_detail=[
                {
                    "key": "gap one",
                    "text": "Gap One",
                    "novelty": 8.5,
                    "evidence_score": 0.8,
                    "paper_id": "p2",
                },
            ],
        ),
    ]
    curve = GraphEvolutionTracker.get_evolution_curve(snaps, paper_names={"p1": "Alpha"})
    assert curve[0]["paper_label"] == "Alpha"
    assert curve[1]["velocity"] == 0.5

    pg = GraphEvolutionTracker.get_persistent_gaps(snaps, min_appearances=2)
    assert len(pg) == 1 and pg[0]["gap"] == "Gap One"

    stats = GraphEvolutionTracker.get_velocity_stats(snaps)
    assert stats["peak_velocity"] == 0.5
    assert stats["total_closed"] == 1
    assert stats["net_gap_change"] == 1


def test_frontend_sse_xss_safety_and_helpers():
    # C-02: native SSE parser replaces broken sseclient
    events = list(
        fe_app.parse_sse_lines(
            [
                'data: {"delta": "Hello "}',
                "",
                "event: sources",
                'data: {"sources": [{"index": 1}], "answer": "Hello"}',
                "",
                "data: [DONE]",
                "",
            ]
        )
    )
    assert events[0] == ("message", '{"delta": "Hello "}')
    assert events[1][0] == "sources"
    assert events[2] == ("message", "[DONE]")

    # H-20: no sseclient & no unsafe_allow_html on chat/stream messages
    app_src = Path("frontend/app.py").read_text(encoding="utf-8")
    assert "import sseclient" not in app_src
    assert "placeholder.markdown(full, unsafe_allow_html=True)" not in app_src
    assert 'st.markdown(msg["content"], unsafe_allow_html=True)' not in app_src

    # M-19: export ZIP cache key hashes content, not id(analysis)
    h1 = export_ui._content_hash({"papers": [{"title": "A"}]}, [])
    h2 = export_ui._content_hash({"papers": [{"title": "B"}]}, [])
    assert h1 != h2

    # M-19: _safe_dataframe pads short rows & trims extra cells
    df = analysis_ui._safe_dataframe(["A", "B", "C"], [["1"], ["1", "2", "3", "4"]])
    assert list(df.columns) == ["A", "B", "C"]
    assert df.iloc[0].tolist() == ["1", "", ""]
    assert df.iloc[1].tolist() == ["1", "2", "3"]

    # Graph helpers & HTML escaping
    nodes = [
        {"id": "1", "name": "<script>alert(1)</script>", "type": "Model", "paper_id": "p1"},
        {"id": "2", "name": "SciFact", "type": "Dataset", "paper_id": "p1"},
    ]
    edges = [{"source": "1", "target": "2", "relation": "EVALUATED_ON", "confidence": 0.9}]
    kn, ke = graph_ui.filter_graph_elements(nodes, edges, min_confidence=0.5)
    assert len(kn) == 2 and len(ke) == 1
    assert graph_ui.compute_highlight_set(nodes, edges, "scifact") == {"1", "2"}

    # state.clear_auth clears dynamic per-chat keys
    state.st.session_state["zotero_seeded_c1"] = [{"title": "x"}]
    state.clear_auth(expired=True)
    assert "zotero_seeded_c1" not in state.st.session_state
    assert state.is_session_expired() is True
