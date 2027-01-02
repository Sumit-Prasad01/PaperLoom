"""Unit tests for Phase 18 entity canonicalization, chunked triples, and typed Neo4j edges."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from typing import Any

import pytest

from evaluation.datasets import load_jsonl
from src.paperloom.database.repos import triples as triple_repo
from src.paperloom.domain.schemas import (
    RELATION_ALIASES,
    VALID_RELATIONS,
    KnowledgeTriple,
)
from src.paperloom.knowledge_graph.canonicalize import (
    canonicalize_entities,
    canonicalize_triples,
    evaluate_alias_pairs,
    normalize_entity_key,
    parse_achieves_object,
)
from src.paperloom.knowledge_graph.store import Neo4jService
from src.paperloom.pipeline import stages


def test_aliases_gold_meets_precision_target() -> None:
    pairs = load_jsonl("aliases_gold.jsonl")
    metrics = evaluate_alias_pairs(pairs)
    assert metrics["precision"] >= 0.90
    assert metrics["recall"] >= 0.90
    assert metrics["fp"] == 0.0
    assert normalize_entity_key("BERT (Devlin et al., 2019)") == "bert"


def test_canonicalize_entities_and_triples() -> None:
    entities = {
        "models": [
            "BERT (Devlin et al., 2019)",
            "bert",
            "BERT-base",
            "BERT-large",
            "GPT-2",
            "GPT-3",
        ],
        "datasets": ["WMT-14", "WMT14"],
        "metrics": ["Cross-Entropy Loss", "Cross Entropy Loss"],
        "year": "2019",
    }
    canon, alias_rows, lookup = canonicalize_entities(entities)
    assert "BERT" in canon["models"]
    assert "BERT-base" in canon["models"]
    assert "BERT-large" in canon["models"]
    assert "GPT-2" in canon["models"] and "GPT-3" in canon["models"]
    assert len(canon["datasets"]) == 1
    assert len(canon["metrics"]) == 1
    assert canon["year"] == "2019"
    assert any(r["alias_name"] == "BERT (Devlin et al., 2019)" for r in alias_rows)

    raw_triples = [
        {"subject": "bert", "relation": "EVALUATED_ON", "object": "WMT-14", "confidence": 0.9},
        {
            "subject": "BERT (Devlin et al., 2019)",
            "relation": "EVALUATED_ON",
            "object": "WMT14",
            "confidence": 0.8,
        },
        {"subject": "bert", "relation": "USES", "object": "BERT", "confidence": 0.7},
    ]
    cleaned = canonicalize_triples(raw_triples, lookup)
    assert len(cleaned) == 1
    assert cleaned[0]["subject"] == "BERT"
    assert cleaned[0]["object"] == "WMT-14" or cleaned[0]["object"] == "WMT14"


def test_parse_achieves_object_and_relation_aliases() -> None:
    p1 = parse_achieves_object("28.4 BLEU on WMT 2014 EN-DE")
    assert p1 == {
        "score": 28.4,
        "metric": "BLEU",
        "dataset": "WMT 2014 EN-DE",
        "raw": "28.4 BLEU on WMT 2014 EN-DE",
    }
    p2 = parse_achieves_object("93.2% F1 on SQuAD v1.1")
    assert (
        p2 is not None
        and p2["score"] == 93.2
        and p2["metric"] == "F1"
        and p2["dataset"] == "SQuAD v1.1"
    )
    assert parse_achieves_object("strong performance") is None

    assert RELATION_ALIASES["COMBINES"] == "USES"
    assert "COMPARED_WITH" not in RELATION_ALIASES
    assert "BOUNDED_BY" not in RELATION_ALIASES
    assert len(VALID_RELATIONS) == 9
    tr = KnowledgeTriple(subject="RAG", relation="COMBINES", object="DPR")
    assert tr.relation == "USES"


def test_canonicalize_transitive_guard_and_seed_canonicals() -> None:
    # Numeric conflict prevents merging GPT-2-x with GPT-3 even via lenient threshold
    canon_num, _, _ = canonicalize_entities(
        {"models": ["GPT-2", "GPT-3", "GPT-2-x"]},
        threshold=0.70,
    )
    assert len(canon_num["models"]) == 2 and "GPT-3" in canon_num["models"]

    # Mean cross-component sim (0.7738) < cutoff (0.78) rejects transitive chain
    canon_chain, _, _ = canonicalize_entities(
        {"models": ["Alpha", "Alpha B", "Alpha B C"]},
        threshold=0.78,
    )
    assert len(canon_chain["models"]) == 2

    canon_seed, alias_rows, lookup = canonicalize_entities(
        {"models": ["bert"]},
        seed_canonicals={"bert": "BERT"},
    )
    assert canon_seed["models"] == ["BERT"]
    assert lookup["bert"]["canonical"] == "BERT"
    assert any(r["alias_name"] == "bert" and r["canonical_name"] == "BERT" for r in alias_rows)


def test_local_references_hardening() -> None:
    from src.paperloom.tools.local_references import link_local_papers, parse_references_raw

    refs = parse_references_raw(
        '[1] Vaswani, A., Shazeer, N., and Parmar, N. "Attention Is All You Need." '
        "Dataset 1984 mentioned. (2017).\n"
        "[2] J. A. Smith. Long Title With Initials. Conf. 2099 2021."
    )
    assert len(refs) == 2
    assert refs[0]["year"] == 2017
    assert refs[0]["authors"] == ["Vaswani, A.", "Shazeer, N.", "Parmar, N."]
    assert refs[1]["year"] == 2021
    assert refs[1]["authors"] == ["J. A. Smith"]
    assert refs[1]["title"] == "Long Title With Initials"

    # Bare substring must NOT falsely link; high ratio + Jaccard >= 0.65 links
    chat_papers = [
        {"id": "p2", "title": "Graph Neural Networks for Molecular Property Prediction"},
        {"id": "p3", "title": "Attention Is All You Need"},
    ]
    probe = [
        {"title": "Attention", "linked_paper_id": None},
        {"title": "Graph Neural Network", "linked_paper_id": None},
        {"title": "Attention Is All You Needed", "linked_paper_id": None},
    ]
    linked = link_local_papers(probe, chat_papers, current_paper_id="p1", threshold=0.80)
    assert linked[0]["linked_paper_id"] is None
    assert linked[1]["linked_paper_id"] is None
    assert linked[2]["linked_paper_id"] == "p3"


def test_chunked_triple_windows_preserves_late_sections() -> None:
    sections = {
        "results": "Results paragraph " * 350,
        "tables": "Table 1 scores " * 200,
        "methodology": "Method details " * 350,
        "abstract": "Abstract summary " * 120,
    }
    windows = stages._build_triple_windows(sections)
    assert len(windows) == 3
    assert "Results paragraph" in windows[0]
    assert "Method details" in windows[1]
    assert "Abstract summary" in windows[2]


def test_neo4j_typed_triple_merge_and_structured_achieves() -> None:
    queries: list[tuple[str, dict[str, Any]]] = []

    class _FakeTx:
        def __enter__(self) -> _FakeTx:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def run(self, cypher: str, **params: Any) -> None:
            queries.append((cypher, params))

        def commit(self) -> None:
            return None

    class _FakeSession:
        def __enter__(self) -> _FakeSession:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def begin_transaction(self) -> _FakeTx:
            return _FakeTx()

    class _FakeDriver:
        def session(self) -> _FakeSession:
            return _FakeSession()

    neo = Neo4jService.__new__(Neo4jService)
    neo.driver = _FakeDriver()  # type: ignore[assignment]
    lookup = {
        "transformer": {"canonical": "Transformer", "entity_type": "Model", "aliases": ["TF"]},
        "wmt14": {"canonical": "WMT14", "entity_type": "Dataset", "aliases": ["WMT-14"]},
    }
    neo.create_triples_batch(
        "c1",
        "p1",
        [
            {
                "subject": "Transformer",
                "relation": "ACHIEVES",
                "object": "28.4 BLEU on WMT14",
                "confidence": 0.9,
            }
        ],
        alias_lookup=lookup,
    )
    assert len(queries) == 2
    assert "UNWIND" in queries[0][0] and ":Model" in queries[0][0]
    assert "EVALUATED_ON" in queries[1][0]
    ach = queries[1][1]["rows"][0]["achieves"]
    assert ach["metric"] == "BLEU"
    assert ach["score"] == 28.4
    assert ach["dataset"] == "WMT14"


@pytest.mark.asyncio
async def test_save_and_get_entity_aliases_repository() -> None:
    class _FakeResult:
        def __init__(self, row: Any = None, rows: list[Any] | None = None) -> None:
            self._row = row
            self._rows = rows or []

        def scalar_one_or_none(self) -> Any:
            return self._row

        def scalars(self) -> _FakeResult:
            return self

        def all(self) -> list[Any]:
            return self._rows

    executed: list[Any] = []
    committed = False

    class _FakeDB:
        async def execute(self, stmt: Any) -> _FakeResult:
            executed.append(stmt)
            return _FakeResult(row=None, rows=[SimpleNamespace(alias_name="bert")])

        async def commit(self) -> None:
            nonlocal committed
            committed = True

    db = _FakeDB()
    cid = str(uuid.uuid4())
    n = await triple_repo.save_entity_aliases(
        db,  # type: ignore[arg-type]
        cid,
        [
            {
                "entity_type": "Model",
                "alias_name": "bert",
                "canonical_name": "BERT",
                "confidence": 1.0,
                "method": "exact_norm",
            },
            {
                "entity_type": "Model",
                "alias_name": "BERT",
                "canonical_name": "BERT",
                "confidence": 1.0,
                "method": "canonical",
            },
        ],
    )
    assert n == 1 and committed is True and len(executed) == 1
    assert "ON CONFLICT" in str(
        executed[0].compile(
            dialect=__import__("sqlalchemy.dialects.postgresql", fromlist=["dialect"]).dialect()
        )
    )
    rows = await triple_repo.get_chat_entity_aliases(db, cid)  # type: ignore[arg-type]
    assert len(rows) == 1 and rows[0].alias_name == "bert"
