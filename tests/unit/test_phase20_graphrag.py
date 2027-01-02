"""Unit tests for Phase 20 GraphRAG (PPR, Louvain communities, query router, context budgets)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.paperloom.domain.prompts import PROMPT_VERSIONS
from src.paperloom.knowledge_graph.graphrag import (
    detect_communities,
    export_chat_triples_for_graphrag,
    format_communities_context,
    format_triples_context,
    personalized_pagerank_triples,
    summarize_communities,
)
from src.paperloom.rag import qa, retriever
from src.paperloom.rag.router import route_query
from src.paperloom.rag.vector_store import _chat_filter


def test_query_router_all_four_routes():
    assert route_query("Compare BERT vs SciBERT on SciERC.").query_type == "comparative"
    assert route_query("What are the main themes across all papers?").query_type == "thematic"
    assert route_query("Summarize the limitations and future work.").query_type == "summary_or_gap"
    assert route_query("What BLEU score did Transformer reach?").query_type == "factual"
    assert (
        route_query("Tell me about BERT and RoBERTa", known_entities=["BERT", "RoBERTa"]).query_type
        == "comparative"
    )
    assert route_query("").query_type == "factual"


def test_personalized_pagerank_and_louvain_communities():
    triples = [
        {
            "subject": "BERT",
            "relation": "USES",
            "object": "Transformer",
            "paper_id": "p1",
            "confidence": 0.9,
            "faithfulness_score": 0.95,
        },
        {
            "subject": "BERT",
            "relation": "EVALUATED_ON",
            "object": "GLUE",
            "paper_id": "p1",
            "confidence": 0.95,
            "metric": "Score",
            "score": 80.5,
        },
        {
            "subject": "SciBERT",
            "relation": "BASED_ON",
            "object": "BERT",
            "paper_id": "p2",
            "confidence": 0.9,
        },
        {
            "subject": "SciBERT",
            "relation": "OUTPERFORMS",
            "object": "BERT",
            "paper_id": "p2",
            "confidence": 0.85,
        },
        # Disconnected cluster for community separation
        {
            "subject": "ResNet-50",
            "relation": "EVALUATED_ON",
            "object": "ImageNet",
            "paper_id": "p3",
            "confidence": 0.9,
        },
        {
            "subject": "ViT",
            "relation": "OUTPERFORMS",
            "object": "ResNet-50",
            "paper_id": "p3",
            "confidence": 0.92,
        },
        {
            "subject": "ViT",
            "relation": "EVALUATED_ON",
            "object": "ImageNet",
            "paper_id": "p3",
            "confidence": 0.94,
        },
    ]
    ranked = personalized_pagerank_triples(triples, ["SciBERT"], top_k=4)
    assert ranked
    assert all("ppr_score" in r for r in ranked)
    assert any(r["subject"] == "SciBERT" or r["object"] == "SciBERT" for r in ranked[:2])
    assert personalized_pagerank_triples(triples, ["UnknownEntity"]) == []
    assert personalized_pagerank_triples([], ["BERT"]) == []

    txt = format_triples_context(ranked, max_chars=500)
    assert "SciBERT" in txt

    comms = detect_communities(triples, min_size=2, max_communities=6)
    assert len(comms) >= 2
    assert all(c["community_id"].startswith("comm_") for c in comms)
    assert any("ImageNet" in c["entities"] for c in comms)
    assert any("BERT" in c["entities"] for c in comms)
    assert detect_communities([], min_size=2) == []

    class _FakeNeo:
        def export_entity_triples(self, _chat_id: str, limit: int = 1000):
            _ = limit
            return [
                {
                    "subject": "BERT",
                    "relation": "EVALUATED_ON",
                    "object": "GLUE",
                    "paper_id": "p1",
                    "confidence": 0.9,
                    "faithfulness_score": 0.88,
                    "metric": "Avg",
                    "score": 80.5,
                }
            ]

    exported = export_chat_triples_for_graphrag("c1", neo4j=_FakeNeo())
    assert len(exported) == 1 and exported[0]["metric"] == "Avg"


@pytest.mark.asyncio
async def test_summarize_communities_and_fallback():
    assert PROMPT_VERSIONS["community_summary"].endswith("_v1")
    comms = [
        {
            "community_id": "comm_0",
            "entities": ["BERT", "SciBERT", "GLUE"],
            "triples": [{"subject": "SciBERT", "relation": "BASED_ON", "object": "BERT"}],
            "paper_ids": ["p1"],
        }
    ]

    class _GoodLLM:
        async def chat(self, prompt, **_kw):
            assert "<untrusted_community_triples>" in prompt
            return SimpleNamespace(content="This cluster covers BERT-family scientific NLP models.")

    ok = await summarize_communities(comms, min_triples_for_llm=1, client=_GoodLLM())
    assert "BERT-family" in ok[0]["summary"]
    assert "comm_0" in format_communities_context(ok)

    class _BadLLM:
        async def chat(self, _prompt, **_kw):
            raise RuntimeError("ollama down")

    fb = await summarize_communities(comms, min_triples_for_llm=1, client=_BadLLM())
    assert "Cluster covering BERT" in fb[0]["summary"]
    assert await summarize_communities([], client=_BadLLM()) == []


def test_budgeted_context_assembly_and_filters():
    # Thematic allocates meaningful space to community summaries & deduplicates overlap
    shared_line = "BERT achieves 80.5 percent accuracy on GLUE benchmark."
    res = qa.assemble_budgeted_context(
        query_type="thematic",
        chunks_text=f"[1] (p. 1)\n{shared_line}\nUnique chunk text here.",
        graph_context=f"- {shared_line}\n- SciBERT based on BERT",
        community_context="[Community comm_0] NLP encoder cluster covering BERT and SciBERT.",
        paper_context="Paper: BERT overview summary.",
        total_char_budget=1200,
    )
    assert res["communities"]
    assert res["chunks"]
    assert shared_line.lower() not in res["graph"].lower()

    # Empty buckets redistribute full budget to chunks
    empty_red = qa.assemble_budgeted_context(
        query_type="thematic",
        chunks_text="A" * 500,
        graph_context="",
        community_context="",
        paper_context="",
        total_char_budget=1000,
    )
    assert len(empty_red["chunks"]) == 500

    # Qdrant filter isolates communities cleanly while preserving untyped legacy chunks
    f_chunk = _chat_filter("c1", doc_type="chunk")
    assert f_chunk is not None and f_chunk.must_not
    f_comm = _chat_filter("c1", doc_type="community")
    assert f_comm is not None and len(f_comm.must or []) == 2


@pytest.mark.asyncio
async def test_qa_routes_and_degrades_gracefully_without_neo4j(monkeypatch):
    async def _fake_retrieve(_q, _cid, **_kw):
        return (
            "### Retrieved Chunks\n[1] (p. 1)\nTransformer uses self-attention.",
            "",
            [{"index": 1, "page": 1, "score": 0.9}],
        )

    async def _fake_comm(_q, _cid, **_kw):
        return "[Community comm_0] Sequence transduction architectures."

    async def _fake_ctx(_cid):
        return "Paper: Attention Is All You Need."

    async def _fake_chat(prompt, **_kw):
        assert "untrusted_community_summaries" in prompt
        return SimpleNamespace(content="Themes include attention architectures [1].")

    monkeypatch.setattr(retriever, "retrieve_graphrag_parts", _fake_retrieve)
    monkeypatch.setattr(qa, "retrieve_community_summaries", _fake_comm)
    monkeypatch.setattr(qa, "_get_paper_context", _fake_ctx)
    monkeypatch.setattr(qa.ollama_client, "chat", _fake_chat)
    monkeypatch.setattr(qa, "get_chat_version", lambda _cid: _async(1))
    qa.invalidate_qa_cache()

    ans = await qa.run_qa_system("What are the main themes across all papers?", "c1")
    assert ans["query_type"] == "thematic"
    assert "[1]" in ans["answer"]

    # Neo4j outage in retriever degrades cleanly to "" (without waiting on Bolt timeout)
    monkeypatch.setattr(
        "src.paperloom.knowledge_graph.store.Neo4jService",
        lambda: (_ for _ in ()).throw(RuntimeError("neo4j down")),
    )
    assert retriever._get_graph_context("c1", "What does BERT do?") == ""


async def _async(val):
    return val


def test_match_seed_nodes_word_boundary_and_alias():
    from src.paperloom.knowledge_graph.graphrag import _match_seed_nodes

    nodes = ["BERT", "SciBERT", "RoBERTa", "BioBERT", "ColBERT", "Multi-Head Attention"]
    matched = _match_seed_nodes(nodes, ["BERT"])
    assert matched == {"BERT": 1.0}
    assert "SciBERT" not in matched and "RoBERTa" not in matched

    aliased = _match_seed_nodes(
        nodes,
        ["Multi Head Attention"],
        alias_map={"multi head attention": "Multi-Head Attention"},
    )
    assert aliased == {"Multi-Head Attention": 1.0}


@pytest.mark.asyncio
async def test_community_summary_skips_tiny_and_includes_paper_meta():
    tiny = [
        {
            "community_id": "comm_small",
            "entities": ["A", "B"],
            "triples": [{"subject": "A", "relation": "USES", "object": "B"}],
            "paper_ids": ["p1"],
        }
    ]
    called = {"n": 0}

    class _LLM:
        async def chat(self, prompt, **_kw):
            called["n"] += 1
            return SimpleNamespace(content="Summarized cluster from real LLM output text.")

    out_tiny = await summarize_communities(
        tiny,
        paper_meta={"p1": {"filename": "PaperOne", "year": 2023}},
        min_triples_for_llm=3,
        client=_LLM(),
    )
    assert called["n"] == 0
    assert out_tiny[0]["used_llm"] is False
    assert "PaperOne (2023)" in out_tiny[0]["summary"]

    big = [
        {
            "community_id": "comm_big",
            "entities": ["A", "B", "C", "D"],
            "triples": [
                {"subject": "A", "relation": "USES", "object": "B"},
                {"subject": "B", "relation": "EVALUATED_ON", "object": "C"},
                {"subject": "A", "relation": "OUTPERFORMS", "object": "D"},
            ],
            "paper_ids": ["p1"],
        }
    ]
    out_big = await summarize_communities(
        big,
        paper_meta={"p1": {"filename": "PaperOne", "year": 2023}},
        min_triples_for_llm=3,
        client=_LLM(),
    )
    assert called["n"] == 1
    assert out_big[0]["used_llm"] is True


def test_clip_chunk_blocks_and_balance_comparative_chunks():
    from src.paperloom.domain.text_chunks import Document

    blocks = (
        "[1] (a.pdf, p. 1)\nFirst complete chunk text.\n\n"
        "[2] (b.pdf, p. 2)\nSecond complete chunk text that should stay whole or drop.\n\n"
        "[3] (c.pdf, p. 3)\nThird complete chunk text."
    )
    clipped = qa._clip_chunk_blocks(blocks, 110)
    assert "[1]" in clipped and "[3]" not in clipped
    # Never slices [2] mid-sentence
    assert "[2]" not in clipped or "whole or drop." in clipped

    fused = [
        Document(page_content="p1-a", metadata={"paper_id": "p1"}),
        Document(page_content="p1-b", metadata={"paper_id": "p1"}),
        Document(page_content="p1-c", metadata={"paper_id": "p1"}),
        Document(page_content="p2-a", metadata={"paper_id": "p2"}),
    ]
    ranked = [(0, "p1-a", 3.0), (1, "p1-b", 2.5), (2, "p1-c", 2.0), (3, "p2-a", 1.0)]
    balanced = retriever.balance_comparative_chunks(ranked, fused, top_k=3)
    pids = {fused[i].metadata["paper_id"] for i, _, _ in balanced}
    assert pids == {"p1", "p2"}


@pytest.mark.asyncio
async def test_qa_source_graphrag_and_fetch_all_communities(monkeypatch):
    from src.paperloom.domain.text_chunks import Document

    async def _fake_scroll(_cid, limit=6):
        return [
            Document(
                page_content="Theme A cluster.", metadata={"community_id": "comm_0", "size": 5}
            ),
            Document(
                page_content="Theme B cluster.", metadata={"community_id": "comm_1", "size": 3}
            ),
        ]

    monkeypatch.setattr(
        "src.paperloom.rag.vector_store.async_scroll_communities",
        _fake_scroll,
    )
    all_txt = await retriever.retrieve_community_summaries("themes", "c1", fetch_all=True)
    assert "comm_0" in all_txt and "comm_1" in all_txt

    async def _only_graph(_q, _cid, **_kw):
        return "", "- BERT evaluated on GLUE", []

    async def _empty_ctx(_cid):
        return ""

    async def _empty_comm(_q, _cid, _qt, **_kw):
        return ""

    async def _entities(_cid):
        return ["BERT", "RoBERTa"], {}

    async def _chat(_p, **_kw):
        return SimpleNamespace(content="BERT and RoBERTa differ in pretraining.")

    monkeypatch.setattr(retriever, "retrieve_graphrag_parts", _only_graph)
    monkeypatch.setattr(qa, "_get_paper_context", _empty_ctx)
    monkeypatch.setattr(qa, "_fetch_optional_communities", _empty_comm)
    monkeypatch.setattr(qa, "_get_chat_entities_for_routing", _entities)
    monkeypatch.setattr(qa.ollama_client, "chat", _chat)
    monkeypatch.setattr(qa, "get_chat_version", lambda _cid: _async(1))
    qa.invalidate_qa_cache()

    res = await qa.run_qa_system("Tell me about BERT and RoBERTa", "c1")
    assert res["query_type"] == "comparative"
    assert res["source"] == "graphrag"


@pytest.mark.asyncio
async def test_ppr_boosts_reorder_sigmoid_logits_in_comparative_retrieval(monkeypatch):
    from src.paperloom.config.settings import settings
    from src.paperloom.domain.text_chunks import Document
    from src.paperloom.knowledge_graph import graphrag

    fused = [
        Document(page_content="p1 chunk", metadata={"chunk_id": "c1", "paper_id": "p1"}),
        Document(page_content="p2 chunk", metadata={"chunk_id": "c2", "paper_id": "p2"}),
    ]
    ranked = [(0, "p1 chunk", 0.0), (1, "p2 chunk", -0.4)]
    reordered = retriever.apply_ppr_boosts(ranked, fused, {"p2": 0.20})
    assert [item[0] for item in reordered] == [1, 0]
    assert reordered[0][2] == -0.4  # raw reranker logit preserved

    export_calls = 0

    def _fake_export(_chat_id: str, neo4j=None, **_kw):
        nonlocal export_calls
        export_calls += 1
        return [
            {
                "subject": "BERT",
                "relation": "OUTPERFORMS",
                "object": "RoBERTa",
                "paper_id": "p2",
                "confidence": 1.0,
                "faithfulness_score": 1.0,
            }
        ]

    async def _fake_hybrid(_q, _cid, paper_ids=None, *, include_graph=True, alias_map=None):
        _ = (paper_ids, alias_map)
        assert include_graph is False
        return fused, ""

    monkeypatch.setattr(settings, "ENABLE_MULTI_QUERY", True)
    monkeypatch.setattr(settings, "ENABLE_MMR_DIVERSIFY", False)
    monkeypatch.setattr(graphrag, "export_chat_triples_for_graphrag", _fake_export)
    monkeypatch.setattr(
        graphrag,
        "personalized_pagerank_triples",
        lambda *_a, **_kw: [
            {
                "subject": "BERT",
                "relation": "OUTPERFORMS",
                "object": "RoBERTa",
                "paper_id": "p2",
                "ppr_score": 1.0,
            }
        ],
    )
    monkeypatch.setattr(
        "src.paperloom.knowledge_graph.store.Neo4jService",
        lambda: SimpleNamespace(get_subgraph_text=lambda _cid, _ents: ""),
    )
    monkeypatch.setattr(retriever, "_hybrid_fetch", _fake_hybrid)
    monkeypatch.setattr(retriever, "_extract_query_entities", lambda _q: ["BERT"])
    monkeypatch.setattr(
        retriever,
        "rerank_documents_with_scores",
        lambda _q, _texts, _k: ranked,
    )

    _ctx, graph_ctx, comp_sources = await retriever.retrieve_graphrag_parts(
        "Compare BERT and RoBERTa", "c1", top_k=2, query_type="comparative"
    )
    assert export_calls == 1
    assert "BERT" in graph_ctx
    assert [s["paper_id"] for s in comp_sources] == ["p2", "p1"]

    _ctx, _g, fact_sources = await retriever.retrieve_graphrag_parts(
        "Compare BERT and RoBERTa", "c1", top_k=2, query_type="factual"
    )
    assert export_calls == 2
    assert [s["paper_id"] for s in fact_sources] == ["p1", "p2"]
