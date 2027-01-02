"""Unit tests for ResourceCoordinator, OllamaClient, PDF parsing, vector store, retriever, reranker, verifier, and QA."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from src.paperloom.config.settings import settings
from src.paperloom.domain.schemas import TripleListOutput
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra.ollama_client import OllamaClient, _is_high_value_figure
from src.paperloom.infra.resources import (
    Priority,
    ResourceCoordinator,
    _is_cuda_oom,
    restore_order,
    run_with_oom_retry,
)
from src.paperloom.rag import qa, reranker, verifier
from src.paperloom.rag.chunking import (
    dedupe_and_mmr_diversify,
    format_contextual_header,
    multi_query_variants,
)
from src.paperloom.rag.pdf.docling_backend import _build_docling_pipeline_options
from src.paperloom.rag.pdf.protocol import table_to_markdown
from src.paperloom.rag.pdf.pymupdf_backend import _order_two_column_blocks
from src.paperloom.rag.pdf_parser import parse_pdf_document
from src.paperloom.rag.retriever import (
    _BM25Cache,
    _BM25Index,
    _extract_query_entities,
    _rrf_fuse,
)
from src.paperloom.rag.vector_store import (
    _extract_collection_dim,
    _point_id,
    collection_name_for_model,
)
from tests.fakes import FakeCrossEncoder


def test_resource_coordinator_and_oom_helpers():
    assert _is_cuda_oom(RuntimeError("CUDA out of memory. Tried to allocate 1 GiB")) is True
    assert _is_cuda_oom(MemoryError("RAM exhausted")) is False

    assert restore_order([2, 0, 1], ["c", "a", "b"]) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        restore_order([0, 1], ["only-one"])

    calls = []

    def _fn(batch, active_device="cuda"):
        calls.append((len(batch), active_device))
        if active_device == "cuda" and len(batch) > 1:
            raise RuntimeError("CUDA out of memory")
        return [f"ok:{x}" for x in batch]

    out = run_with_oom_retry(_fn, ["a", "b"], batch_size=2, device="cuda")
    assert out == ["ok:a", "ok:b"]
    assert any(dev == "cpu" for _, dev in calls) or any(sz == 1 for sz, _ in calls)

    coord = ResourceCoordinator(budget_gb=3.0)
    coord.register("dummy", loader=lambda dev: f"loaded:{dev}", approx_gb=0.1)
    assert coord.get("dummy").startswith("loaded:")
    coord.release("dummy")


@pytest.mark.asyncio
async def test_ollama_client_structured_stream_and_embed(monkeypatch):
    client = OllamaClient()
    captured: list[dict] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append({"path": request.url.path, "body": body})
        if request.url.path == "/api/chat" and body.get("stream") and not body.get("format"):
            lines = [
                json.dumps({"message": {"content": "Hello "}, "done": False}),
                json.dumps({"message": {"content": "world."}, "done": False}),
                json.dumps(
                    {
                        "message": {"content": ""},
                        "done": True,
                        "prompt_eval_count": 5,
                        "eval_count": 2,
                    }
                ),
            ]
            return httpx.Response(200, text="\n".join(lines) + "\n")
        if request.url.path == "/api/chat":
            # First structured attempt invalid single-triple dict, second valid
            if len([c for c in captured if c["path"] == "/api/chat"]) == 1:
                content = json.dumps({"subject": "BERT", "relation": "USES", "object": "attention"})
            else:
                content = json.dumps(
                    {"triples": [{"subject": "BERT", "relation": "USES", "object": "attention"}]}
                )
            return httpx.Response(
                200,
                json={"message": {"content": content}, "prompt_eval_count": 10, "eval_count": 5},
            )
        if request.url.path == "/api/embed":
            vecs = [[1.0] + [0.0] * 767 for _ in body["input"]]
            return httpx.Response(200, json={"embeddings": vecs})
        return httpx.Response(404)

    transport = httpx.MockTransport(_handler)
    client._client = httpx.AsyncClient(transport=transport)
    try:
        # Native JSON schema + repair
        obj, meta = await client.structured_chat("extract", TripleListOutput, max_repairs=1)
        assert len(obj.triples) == 1
        assert meta["repaired"] is True
        assert isinstance(captured[0]["body"]["format"], dict)

        # True incremental streaming
        tokens = [m.content async for m in client.stream_chat("hi", priority=Priority.QA)]
        assert tokens == ["Hello ", "world."]

        # Embed batch L2 norm
        vecs = await client.embed_batch(["a", "b"], batch_size=1)
        assert len(vecs) == 2 and len(vecs[0]) == 768
        assert pytest.approx(vecs[0][0], rel=1e-5) == 1.0
    finally:
        await client.aclose()

    assert _is_high_value_figure(SimpleNamespace(width=50, height=50)) is False
    assert _is_high_value_figure(SimpleNamespace(width=600, height=400)) is True


def test_pdf_backends_h18_and_docling_ocr_defaults():
    # H-18: mutually exclusive two-column assignment (zero duplicate blocks!)
    items = [
        {"kind": "text", "bbox": (20, 100, 290, 130), "text": "L1"},
        {"kind": "text", "bbox": (20, 150, 290, 180), "text": "L2"},
        {"kind": "text", "bbox": (285, 100, 560, 130), "text": "R1"},
        {"kind": "text", "bbox": (285, 150, 560, 180), "text": "R2"},
    ]
    ordered = _order_two_column_blocks(items, page_width=600.0)
    assert [b["text"] for b in ordered] == ["L1", "L2", "R1", "R2"]

    # Pipe escaping in table_to_markdown
    md = table_to_markdown([["Col|A", "B"], ["x|y", "1"]])
    assert r"Col\|A" in md and r"x\|y" in md

    # Docling RapidOCR ONNX defaults
    opts_off = _build_docling_pipeline_options(enable_ocr=False, device="cpu", extract_figures=True)
    assert opts_off.do_ocr is False
    opts_on = _build_docling_pipeline_options(enable_ocr=True, device="cpu", extract_figures=False)
    assert opts_on.do_ocr is True
    assert opts_on.ocr_options.backend == "onnxruntime"


@pytest.mark.asyncio
async def test_pdf_parser_on_fixture_sets_metadata():
    fixture = Path("tests/fixtures/sample_paper.pdf")
    if not fixture.exists():
        pytest.skip("fixture missing")
    chunks, parsed = await parse_pdf_document(
        str(fixture), chat_id="c1", paper_id="p1", source_filename="sample.pdf", backend="pymupdf"
    )
    assert len(chunks) > 0
    assert parsed.parser_name == "pymupdf"
    assert all(c.metadata.get("paper_id") == "p1" for c in chunks)
    for fc in [c for c in chunks if c.metadata.get("type") == "figure"]:
        assert isinstance(fc.metadata.get("figure_index"), int)
        assert fc.metadata.get("char_count", 0) > 0


def test_chunking_vector_store_and_retriever_helpers():
    assert format_contextual_header("abc.pdf", "results", "not-a-number") == "abc | Results"
    variants = multi_query_variants("What is the accuracy of SparseSciBERT on SciFact?")
    assert len(variants) >= 2
    assert "what" not in variants[-1].split()

    mmr = dedupe_and_mmr_diversify(
        [
            (0, "alpha beta gamma", 0.9),
            (1, "alpha beta gamma", 0.88),
            (2, "delta epsilon zeta", 0.5),
        ],
        top_k=2,
    )
    assert [idx for idx, _, _ in mmr] == [0, 2]

    assert (
        collection_name_for_model("research_papers", "embeddinggemma-2:740m")
        == "research_papers__embeddinggemma_2_740m"
    )
    assert _point_id("p1", {"chunk_id": "p1:p1:c0"}, 0) == _point_id(
        "p1", {"chunk_id": "p1:p1:c0"}, 0
    )
    fake_info = SimpleNamespace(
        config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=768)))
    )
    assert _extract_collection_dim(fake_info) == 768

    docs = [
        Document(
            page_content="SparseSciBERT scores 74.2 F1 on SciFact",
            metadata={"chunk_id": "c1", "paper_id": "p1"},
        ),
        Document(
            page_content="Graph neural networks on OGBN-Arxiv",
            metadata={"chunk_id": "c2", "paper_id": "p2"},
        ),
    ]
    bm25 = _BM25Index(docs)
    res = bm25.search("SciFact SparseSciBERT", k=5, paper_ids=["p1"])
    assert [d.metadata["chunk_id"] for d in res] == ["c1"]
    assert bm25.search("SciFact", k=5, paper_ids=["p2"]) == []

    cache = _BM25Cache(max_size=2, ttl_s=60.0)
    cache.set("c1", bm25, version=1)
    assert cache.get("c1", version=1) is bm25
    assert cache.get("c1", version=2) is None

    fused = _rrf_fuse([(docs[0], 0.9)], [docs[0], docs[1]])
    assert fused[0].metadata["chunk_id"] == "c1"
    ents = _extract_query_entities("What does SparseSciBERT achieve on SciFact?")
    assert "What" not in ents and "SparseSciBERT" in ents


def test_reranker_and_verifier_behavior(monkeypatch):
    assert callable(reranker.get_reranker)  # C-06 fix
    # Must score ALL docs even when len(docs) <= top_k (never fabricate 1.0)
    ranked = reranker.rerank_documents_with_scores(
        "scifact", ["unrelated text", "scifact benchmark"], top_k=2, model=FakeCrossEncoder()
    )
    assert ranked[0][0] == 1 and ranked[0][2] == 1.5
    assert ranked[1][0] == 0 and ranked[1][2] == -4.0

    assert not hasattr(verifier, "NLIVerifier")
    sents = verifier.split_sentences(
        "Dr. Smith used et al. results. Accuracy reached 92.4% on ImageNet."
    )
    assert len(sents) == 2
    assert verifier.split_sentences("Short. Valid one.") == ["Valid one."]

    # Explicit verifier_available=False when reranker raises
    def _boom(*_a, **_kw):
        raise RuntimeError("reranker unavailable")

    monkeypatch.setattr(verifier, "score_pairs", _boom)
    unavail = verifier.verify_summary(
        "SparseSciBERT achieved 74.2 F1.",
        [{"text": "SparseSciBERT achieved 74.2 F1 on SciFact.", "page": 1}],
    )
    assert unavail["verifier_available"] is False

    fake_ce = FakeCrossEncoder(fixed_score=2.0)
    monkeypatch.setattr(
        verifier, "score_pairs", lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]
    )
    ok = verifier.verify_summary(
        "SparseSciBERT achieved 74.2 F1 on SciFact.",
        [{"text": "SparseSciBERT achieved 74.2 F1 on SciFact.", "page": 2}],
    )
    assert ok["verifier_available"] is True
    assert ok["faithfulness_score"] > 0.5
    bad_num = verifier.verify_summary(
        "SparseSciBERT achieved 99.9 F1 on SciFact.",
        [{"text": "SparseSciBERT achieved 74.2 F1 on SciFact.", "page": 2}],
    )
    assert bad_num["hallucination_score"] > 0.0


@pytest.mark.asyncio
async def test_qa_pdf_only_formatting_and_streaming(monkeypatch):
    # H-11: dict research_gaps format cleanly
    assert qa._format_gap_item({"gap": "Multilingual eval"}) == "Multilingual eval"
    # H-14: no CamelCase/punctuation mangling
    assert (
        qa._format_answer("SparseSciBERT achieves 74.2 F1.e.g., SciFact.")
        == "SparseSciBERT achieves 74.2 F1.e.g., SciFact."
    )
    assert qa.sanitize_citations("Fact [1] and bad [9].", num_sources=2) == "Fact [1] and bad."

    async def _fake_gather(_q, _cid, *, paper_ids=None, query_type="factual", alias_map=None):
        _ = (paper_ids, query_type, alias_map)
        return (
            "### Retrieved Chunks\n[1] SparseSciBERT gets 74.2 F1.",
            "",
            [{"index": 1, "paper_id": "p1", "filename": "a.pdf", "page": 1, "score": 0.9}],
            "Paper: a.pdf",
        )

    async def _fake_stream(prompt, **_kw):
        yield SimpleNamespace(content="SparseSciBERT ")
        yield SimpleNamespace(content="scores 74.2 F1 [1].")

    monkeypatch.setattr(qa, "_gather_graphrag_context", _fake_gather)
    monkeypatch.setattr(qa.ollama_client, "stream_chat", _fake_stream)
    monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", False)

    events = [ev async for ev in qa.stream_qa_with_sources("score?", "chat-1", "qwen3.5:4b")]
    assert events[0] == "SparseSciBERT "
    assert events[1] == "scores 74.2 F1 [1]."
    assert isinstance(events[-1], dict) and events[-1]["type"] == "sources"
