"""Comprehensive offline unit tests for RAG, utils, and evaluation modules.

No network, no GPU, and no live Qdrant/Redis/Neo4j/Ollama services are used.
"""

from __future__ import annotations

import importlib.metadata
import io
import json
import logging
import math
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import httpx
import pymupdf
import pytest

from evaluation import metrics
from evaluation import run as eval_run
from evaluation.datasets import corpus_loader, download_papers
from src.paperloom.config.settings import settings
from src.paperloom.domain.text_chunks import Document
from src.paperloom.rag import (
    chunking,
    pdf_parser,
    qa,
    reranker,
    retriever,
    vector_store,
    verifier,
)
from src.paperloom.rag import pdf as pdf_pkg
from src.paperloom.rag.pdf import docling_backend, pymupdf_backend
from src.paperloom.rag.pdf import protocol as pdf_protocol
from src.paperloom.utils import (
    custom_exception,
    exporters,
    hf_loader,
    observability,
    text_utils,
)
from src.paperloom.utils import logger as app_logger
from tests.fakes import FakeCrossEncoder


# ── Helpers for synthetic PDFs & dummy objects ───────────────────────────────
def _make_png_bytes(width: int, height: int, color: tuple[int, int, int] = (20, 120, 200)) -> bytes:
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, width, height), False)
    pix.set_rect(pix.irect, color)
    return pix.tobytes("png")


def _build_rich_pdf(path: Path) -> Path:
    """Create a multi-page PDF with wide title, two columns, table, equation, images, and refs."""
    doc = pymupdf.open()

    # Page 1: wide title, headings, two-column layout, bordered table with pipe, equation, images
    p1 = doc.new_page(width=612, height=792)
    p1.insert_text((60, 48), "SparseSciBERT: Efficient Scientific Retrieval", fontsize=16)

    # Left column (>= 2 blocks)
    p1.insert_text((40, 100), "1. Introduction", fontsize=13)
    p1.insert_text(
        (40, 125),
        "Scientific retrieval requires accurate dense and lexical matching\n"
        "across complex multi-column PDF documents with tables and figures.",
        fontsize=10,
    )
    p1.insert_text((40, 180), "∑ x = λ + μ", fontsize=10)
    p1.insert_text(
        (40, 220),
        "Figure 1: Architecture overview of the sparse retrieval pipeline.",
        fontsize=9,
    )

    # Right column (>= 2 blocks)
    p1.insert_text((320, 100), "2. Methods", fontsize=13)
    p1.insert_text(
        (320, 125),
        "We combine BM25 Okapi scoring with quantized neural embeddings\n"
        "and fuse ranked lists using reciprocal rank fusion without extra APIs.",
        fontsize=10,
    )
    p1.insert_text(
        (320, 190),
        "Ablations confirm strong robustness on scientific benchmarks.",
        fontsize=10,
    )

    # Centered block spanning middle
    p1.insert_text((180, 290), "Centered Summary Highlight Block Across Columns", fontsize=10)

    # Drawn bordered table containing a literal pipe char
    x_cols = [60, 210, 360]
    y_rows = [330, 360, 390]
    for y in y_rows:
        p1.draw_line((x_cols[0], y), (x_cols[-1], y))
    for x in x_cols:
        p1.draw_line((x, y_rows[0]), (x, y_rows[-1]))
    p1.insert_text((68, 349), "Model|A", fontsize=10)
    p1.insert_text((218, 349), "F1 Score", fontsize=10)
    p1.insert_text((68, 379), "BERT", fontsize=10)
    p1.insert_text((218, 379), "74.2", fontsize=10)
    p1.insert_text((60, 410), "Table 1: Benchmark results on SciFact.", fontsize=9)

    # Large figure (>= 120x120) and tiny logo (< 120x120)
    p1.insert_image(pymupdf.Rect(60, 440, 220, 600), stream=_make_png_bytes(160, 160))
    p1.insert_image(pymupdf.Rect(480, 20, 520, 60), stream=_make_png_bytes(40, 40, (200, 30, 30)))

    # Page 2: two-column text with References heading and citation entries
    p2 = doc.new_page(width=612, height=792)
    p2.insert_text((40, 60), "3. Results", fontsize=13)
    p2.insert_text(
        (40, 88),
        "Our hybrid retriever improves Recall@5 by 12.4% on scientific queries "
        "compared to dense-only baselines while staying within a 4 GB VRAM budget.",
        fontsize=10,
    )
    p2.insert_text((320, 60), "4. Conclusion", fontsize=13)
    p2.insert_text(
        (320, 88),
        "Local PDF-only retrieval achieves strong faithfulness and provenance.",
        fontsize=10,
    )
    p2.insert_text((40, 180), "References", fontsize=13)
    p2.insert_text((40, 208), "[1] Smith et al. Neural Retrieval. 2022.", fontsize=10)

    doc.save(str(path))
    doc.close()
    return path


def _build_inline_refs_pdf(path: Path) -> Path:
    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text(
        (50, 80),
        "This body paragraph discusses evaluation setup thoroughly enough.\n"
        "References\n"
        "[1] Doe, J. Inline Reference Paper. 2023.",
        fontsize=11,
    )
    doc.save(str(path))
    doc.close()
    return path


def _fresh_vs_manager() -> vector_store.VectorStoreManager:
    mgr = object.__new__(vector_store.VectorStoreManager)
    mgr._setup()
    return mgr


# ── vector_store.py ──────────────────────────────────────────────────────────
class TestVectorStore:
    def setup_method(self) -> None:
        vector_store.invalidate_search_cache()

    def teardown_method(self) -> None:
        vector_store.invalidate_search_cache()

    def test_cache_ttl_eviction_and_copy_isolation(self, monkeypatch: pytest.MonkeyPatch) -> None:
        docs = [(Document(page_content="alpha", metadata={"k": 1}), 0.8)]
        key1 = vector_store._cache_key("q", 5, "c1", ["p2", "p1"], version=1)
        key2 = vector_store._cache_key("q", 5, "c1", ["p1", "p2"], version=1)
        assert key1 == key2

        vector_store._set_cache(key1, docs)
        hit = vector_store._get_cached(key1)
        assert hit is not None
        hit[0][0].metadata["k"] = 999
        assert vector_store._get_cached(key1)[0][0].metadata["k"] == 1

        # Expired entry removed on read
        now = time.monotonic()
        monkeypatch.setattr(
            vector_store.time, "monotonic", lambda: now + vector_store._CACHE_TTL + 5
        )
        assert vector_store._get_cached(key1) is None

        # Overflow evicts expired first, then oldest active
        monkeypatch.setattr(vector_store, "_MAX_CACHE_SIZE", 2)
        monkeypatch.setattr(vector_store.time, "monotonic", lambda: 100.0)
        vector_store._set_cache("c1:old", docs)
        monkeypatch.setattr(vector_store.time, "monotonic", lambda: 105.0)
        vector_store._set_cache("c2:new", docs)
        monkeypatch.setattr(vector_store.time, "monotonic", lambda: 106.0)
        vector_store._set_cache("c1:newest", docs)
        assert "c1:old" not in vector_store._search_cache
        vector_store.invalidate_search_cache("c1")
        assert "c1:newest" not in vector_store._search_cache
        assert "c2:new" in vector_store._search_cache

        # Expired eviction path (fill cache to _MAX_CACHE_SIZE=2 first)
        monkeypatch.setattr(vector_store.time, "monotonic", lambda: 105.0)
        vector_store._set_cache("c2:other", docs)
        monkeypatch.setattr(vector_store.time, "monotonic", lambda: 500.0)
        vector_store._set_cache("c3:fresh", docs)
        assert "c2:new" not in vector_store._search_cache
        assert "c2:other" not in vector_store._search_cache
        assert "c3:fresh" in vector_store._search_cache

    def test_naming_filters_point_id_and_dim_helpers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "OLLAMA_EMBEDDING_MODEL", "embeddinggemma-2:740m")
        monkeypatch.setattr(settings, "EMBEDDING_DIM", 768)
        monkeypatch.setattr(settings, "QDRANT_COLLECTION_PER_MODEL", True)
        assert vector_store.active_embedding_model() == "embeddinggemma-2:740m"
        assert vector_store.active_embedding_dim() == 768
        assert vector_store.collection_name_for_model("base", None) == "base"
        assert vector_store.collection_name_for_model("base", "!!!") == "base"
        assert vector_store.active_collection_name().endswith("embeddinggemma_2_740m")
        monkeypatch.setattr(settings, "QDRANT_COLLECTION_PER_MODEL", False)
        assert vector_store.active_collection_name() == vector_store.COLLECTION_NAME

        assert vector_store._chat_filter() is None
        f_both = vector_store._chat_filter("c1", ["p1", "p2"])
        assert f_both is not None and len(f_both.must) == 2
        assert len(vector_store._paper_filter("p1").must) == 1
        assert len(vector_store._paper_filter("p1", "c1").must) == 2

        id_chunk = vector_store._point_id("p1", {"chunk_id": "ch0"}, 0)
        assert id_chunk == vector_store._point_id("p1", {"chunk_id": "ch0"}, 9)
        id_idx = vector_store._point_id("p1", {}, 3)
        assert id_idx == vector_store._point_id("p1", {}, 3)
        assert id_idx != id_chunk
        assert vector_store._point_id(None, {}, 0) != vector_store._point_id(None, {}, 0)

        assert vector_store._extract_collection_dim(SimpleNamespace()) is None
        named = SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(vectors={"default": SimpleNamespace(size=512)})
            )
        )
        assert vector_store._extract_collection_dim(named) == 512
        weird = SimpleNamespace(config=SimpleNamespace(params=SimpleNamespace(vectors="bad")))
        assert vector_store._extract_collection_dim(weird) is None

    def test_ollama_embeddings_success_and_errors(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "EMBEDDING_DIM", 4)
        calls: list[list[str]] = []

        real_client = httpx.Client

        def _client_factory(handler):
            transport = httpx.MockTransport(handler)
            return lambda **_kw: real_client(transport=transport)

        def _ok(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            calls.append(payload["input"])
            vecs = [
                [3.0, 4.0, 0.0, 0.0, 99.0] if t != "zero" else [0.0, 0.0, 0.0, 0.0]
                for t in payload["input"]
            ]
            return httpx.Response(200, json={"embeddings": vecs})

        monkeypatch.setattr(vector_store.httpx, "Client", _client_factory(_ok))
        emb = vector_store.OllamaEmbeddings(
            model_name="m", base_url="http://localhost:11434/", batch_size=2
        )
        assert emb.embed_documents([]) == []
        vecs = emb.embed_documents(["a", "b", "zero"])
        assert len(calls) == 2
        assert len(vecs) == 3 and len(vecs[0]) == 4
        assert pytest.approx(vecs[0][0], rel=1e-5) == 0.6
        assert pytest.approx(vecs[0][1], rel=1e-5) == 0.8
        assert vecs[2] == [0.0, 0.0, 0.0, 0.0]
        assert len(emb.embed_query("hi")) == 4

        monkeypatch.setattr(
            vector_store.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(500, text="boom")),
        )
        with pytest.raises(vector_store.CustomException, match="HTTP 500"):
            emb.embed_query("fail")

        monkeypatch.setattr(
            vector_store.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(200, json={"embeddings": []})),
        )
        with pytest.raises(vector_store.CustomException, match="returned 0 vectors"):
            emb.embed_query("fail")

        monkeypatch.setattr(
            vector_store.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(200, json={"embeddings": [[1.0, 2.0]]})),
        )
        with pytest.raises(vector_store.CustomException, match="Embedding dim 2 < expected 4"):
            emb.embed_query("fail")

    def test_manager_connect_ensure_crud_and_close(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(settings, "EMBEDDING_DIM", 4)
        monkeypatch.setattr(settings, "QDRANT_COLLECTION_PER_MODEL", False)
        monkeypatch.setattr(vector_store.time, "sleep", lambda _s: None)

        # Retry succeeds on 2nd attempt, failed client close error tolerated
        attempts = {"n": 0}
        created_clients: list[MagicMock] = []

        def _qdrant_factory(**_kw):
            attempts["n"] += 1
            cli = MagicMock()
            if attempts["n"] == 1:
                cli.get_collections.side_effect = RuntimeError("refused")
                cli.close.side_effect = RuntimeError("close err")
            else:
                cli.get_collections.return_value = SimpleNamespace(collections=[])
                cli.create_payload_index.side_effect = RuntimeError("already exists")
            created_clients.append(cli)
            return cli

        monkeypatch.setattr(vector_store, "QdrantClient", _qdrant_factory)
        mgr = _fresh_vs_manager()
        assert mgr.embeddings is mgr.embeddings
        client = mgr.client
        assert attempts["n"] == 2
        client.create_collection.assert_called_once()

        # Re-entering client skips _ensure_collection when dim matches
        assert mgr.client is client
        assert client.create_collection.call_count == 1

        # Existing collection with dim mismatch raises
        bad_mgr = _fresh_vs_manager()
        bad_cli = MagicMock()
        bad_cli.get_collections.return_value = SimpleNamespace(
            collections=[SimpleNamespace(name=vector_store.COLLECTION_NAME)]
        )
        bad_cli.get_collection.return_value = SimpleNamespace(
            config=SimpleNamespace(params=SimpleNamespace(vectors=SimpleNamespace(size=999)))
        )
        bad_mgr._client = bad_cli
        with pytest.raises(vector_store.CustomException, match="dimension mismatch"):
            bad_mgr._ensure_collection(vector_store.COLLECTION_NAME)

        # Upsert (>500 points split across batches), validation errors, delete, query
        with pytest.raises(vector_store.CustomException, match="No chunks"):
            mgr.upsert_embedded([], [], "c1")
        with pytest.raises(vector_store.CustomException, match="mismatch"):
            mgr.upsert_embedded([Document(page_content="x")], [], "c1")

        docs = [
            Document(page_content=f"chunk {i}", metadata={"chunk_id": f"c{i}"}) for i in range(505)
        ]
        vecs = [[0.1, 0.2, 0.3, 0.4]] * 505
        mgr.upsert_embedded(docs, vecs, chat_id="c1", paper_id="p1")
        assert client.upsert.call_count == 2
        first_pts = client.upsert.call_args_list[0].kwargs["points"]
        assert first_pts[0].id == vector_store._point_id("p1", {"chunk_id": "c0"}, 0)

        monkeypatch.setattr(settings, "CONTEXTUAL_CHUNK_HEADERS", True)
        monkeypatch.setattr(
            mgr.embeddings, "embed_documents", lambda ts: [[0.5, 0.0, 0.0, 0.0] for _ in ts]
        )
        mgr.add(
            [Document(page_content="hi", metadata={"source_filename": "a.pdf", "page_number": 1})],
            "c1",
            "p1",
        )

        mgr.delete("c1")
        mgr.delete_by_paper("p1", chat_id="c1")
        assert client.delete.call_count == 2

        client.query_points.return_value = SimpleNamespace(
            points=[
                SimpleNamespace(
                    payload={"page_content": "found", "metadata": {"p": 1}}, score=0.75
                ),
                SimpleNamespace(payload=None, score=None),
            ]
        )
        monkeypatch.setattr(mgr.embeddings, "embed_query", lambda _q: [1.0, 0.0, 0.0, 0.0])
        res = mgr.search_with_score("test", k=2, chat_id="c1", paper_ids=["p1"])
        assert res[0][0].page_content == "found" and res[0][1] == 0.75
        assert res[1][0].page_content == "" and res[1][1] == 0.0

        # Close handles error cleanly
        client.close.side_effect = RuntimeError("close fail")
        mgr.close()
        assert mgr._client is None and not mgr._ensured_collections

        # Retry exhaustion raises CustomException
        def _always_fail(**_kw):
            raise RuntimeError("down")

        monkeypatch.setattr(vector_store, "QdrantClient", _always_fail)
        fail_mgr = _fresh_vs_manager()
        with pytest.raises(vector_store.CustomException, match="Qdrant connection failed"):
            fail_mgr._connect_with_retry()

    async def test_async_wrappers_version_cache_and_health(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_store = MagicMock()
        fake_store.query_with_vector.return_value = [
            (Document(page_content="cached doc", metadata={"m": 1}), 0.9)
        ]
        monkeypatch.setattr(vector_store, "_store", fake_store)

        with pytest.raises(vector_store.CustomException, match="No chunks"):
            await vector_store.async_add_documents([], "c1")

        embed_calls: list[list[str]] = []

        async def _fake_embed(texts, **_kw):
            embed_calls.append(texts)
            return [[1.0, 0.0] for _ in texts]

        monkeypatch.setattr(vector_store.ollama_client, "embed_batch", _fake_embed)
        monkeypatch.setattr(settings, "CONTEXTUAL_CHUNK_HEADERS", True)
        await vector_store.async_add_documents(
            [Document(page_content="body", metadata={"source_filename": "p.pdf"})],
            "c1",
            paper_id="p1",
        )
        assert embed_calls[0][0].startswith("[p]")
        fake_store.upsert_embedded.assert_called_once()

        await vector_store.async_delete_by_chat("c1")
        await vector_store.async_delete_by_paper("p1", chat_id="c1")
        fake_store.delete.assert_called_once_with("c1")
        fake_store.delete_by_paper.assert_called_once_with("p1", "c1")

        ver = {"v": 1}

        async def _get_ver(_cid):
            return ver["v"]

        monkeypatch.setattr(vector_store, "get_chat_version", _get_ver)
        r1 = await vector_store.async_search_with_score("q", k=3, chat_id="c1")
        r2 = await vector_store.async_search_with_score("q", k=3, chat_id="c1")
        assert len(r1) == 1 and len(r2) == 1
        assert fake_store.query_with_vector.call_count == 1
        # Bump chat version -> cache miss
        ver["v"] = 2
        await vector_store.async_search_with_score("q", k=3, chat_id="c1")
        assert fake_store.query_with_vector.call_count == 2

        vector_store.close_qdrant_client()
        fake_store.close.assert_called_once()

        ok_cli = MagicMock()
        monkeypatch.setattr(vector_store, "QdrantClient", lambda **_kw: ok_cli)
        assert await vector_store.check_qdrant_health(timeout_s=1.0) is True
        ok_cli.close.assert_called_once()

        bad_cli = MagicMock()
        bad_cli.get_collections.side_effect = RuntimeError("timeout")
        monkeypatch.setattr(vector_store, "QdrantClient", lambda **_kw: bad_cli)
        assert await vector_store.check_qdrant_health(timeout_s=1.0) is False


# ── retriever.py ─────────────────────────────────────────────────────────────
class TestRetriever:
    def setup_method(self) -> None:
        retriever.invalidate_retriever_cache()

    def teardown_method(self) -> None:
        retriever.invalidate_retriever_cache()

    def test_bm25_index_cache_rrf_entities_and_page_resolution(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        empty_idx = retriever._BM25Index([])
        assert empty_idx.search("query") == []

        docs = [
            Document(
                page_content="Transformer self-attention achieves 28.4 BLEU",
                metadata={"paper_id": "p1", "chunk_id": "c1"},
            ),
            Document(
                page_content="Convolutional nets classify images",
                metadata={"paper_id": "p2", "chunk_id": "c2"},
            ),
        ]
        idx = retriever._BM25Index(docs)
        assert idx.search("") == []
        assert idx.search("nonexistentword") == []
        hits = idx.search("attention BLEU", k=5, paper_ids=["p1"])
        assert [h.metadata["chunk_id"] for h in hits] == ["c1"]
        hits[0].metadata["paper_id"] = "mutated"
        assert docs[0].metadata["paper_id"] == "p1"

        # Cache TTL + LRU eviction + version mismatch + invalidation
        cache = retriever._BM25Cache(max_size=2, ttl_s=10.0)
        monkeypatch.setattr(retriever.time, "monotonic", lambda: 100.0)
        cache.set("a", idx, 1)
        cache.set("b", idx, 1)
        assert cache.get("a", 1) is idx  # moves "a" to MRU
        cache.set("c", idx, 1)  # evicts "b"
        assert cache.get("b", 1) is None
        assert cache.get("a", 2) is None  # version mismatch pops "a"
        monkeypatch.setattr(retriever.time, "monotonic", lambda: 120.0)
        assert cache.get("c", 1) is None  # TTL expired
        cache.set("d", idx, 1)
        cache.invalidate("d")
        assert cache.get("d", 1) is None
        cache.set("e", idx, 1)
        cache.invalidate_all()
        assert cache.get("e", 1) is None

        # _doc_key fallback + RRF collision freedom
        d_no_cid1 = Document(
            page_content="Same header text one", metadata={"paper_id": "p1", "page_number": 1}
        )
        d_no_cid2 = Document(
            page_content="Same header text two", metadata={"paper_id": "p1", "page_number": 1}
        )
        assert retriever._doc_key(d_no_cid1) != retriever._doc_key(d_no_cid2)
        fused = retriever._rrf_fuse([(d_no_cid1, 0.9)], [d_no_cid2, d_no_cid1])
        assert fused[0].page_content == "Same header text one"

        # Entity extraction with stopwords & bigrams
        ents = retriever._extract_query_entities(
            "What does GraphSAGE-v2 improve over Alpha Zero on OGBN-Arxiv in 2024 Benchmark Eval Suite Test Run Extra?"
        )
        assert "What" not in ents
        assert "GraphSAGE-v2" in ents
        assert "Alpha Zero" in ents
        assert len(ents) <= 10

        # Page resolution edge cases
        assert retriever._resolve_page_number({"page_number": "3"}) == 3
        assert retriever._resolve_page_number({"page_number": "bad", "page": 1}) == 2
        assert retriever._resolve_page_number({"page": "bad"}) == 1
        assert retriever._resolve_page_number({}) == 1

    def test_build_bm25_pagination_and_graph_context(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        fake_client = MagicMock()
        fake_client.scroll.side_effect = [
            (
                [
                    SimpleNamespace(
                        payload={"page_content": "alpha beta", "metadata": {"chunk_id": "1"}}
                    ),
                    SimpleNamespace(payload={"page_content": "", "metadata": {"chunk_id": "skip"}}),
                ],
                "cursor-1",
            ),
            (
                [
                    SimpleNamespace(
                        payload={"page_content": "gamma delta", "metadata": {"chunk_id": "2"}}
                    )
                ],
                None,
            ),
        ]
        monkeypatch.setattr(
            retriever,
            "scroll_chunks",
            lambda _cid, **_kw: [
                Document(page_content="alpha beta", metadata={"chunk_id": "1"}),
                Document(page_content="gamma delta", metadata={"chunk_id": "2"}),
            ],
        )
        idx = retriever._build_bm25("chat-1")
        assert len(idx.docs) == 2

        from src.paperloom.rag.bm25_index import build_bm25_index

        with caplog.at_level(logging.WARNING):
            build_bm25_index(
                "chat-cap",
                lambda _cid, **_kw: [
                    Document(page_content="alpha beta", metadata={"chunk_id": "1"}),
                    Document(page_content="gamma delta", metadata={"chunk_id": "2"}),
                ],
                max_docs=2,
            )
        assert any("max_docs=2" in rec.message for rec in caplog.records)

        monkeypatch.setattr(retriever, "scroll_chunks", lambda _cid, **_kw: [])
        with pytest.raises(retriever.CustomException, match="No documents"):
            retriever._build_bm25("empty-chat")

        # Graph context: no entities, success, and non-fatal failure
        assert retriever._get_graph_context("c1", "what how why") == ""

        fake_neo4j_mod = SimpleNamespace(
            Neo4jService=lambda: SimpleNamespace(
                get_subgraph_text=lambda _cid, _ents: "BERT -> USES -> Attention"
            )
        )
        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.knowledge_graph.store",
            fake_neo4j_mod,
        )
        assert "Attention" in retriever._get_graph_context("c1", "Tell me about BERT")

        def _boom_neo4j():
            raise RuntimeError("neo4j offline")

        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.knowledge_graph.store",
            SimpleNamespace(Neo4jService=_boom_neo4j),
        )
        assert retriever._get_graph_context("c1", "Tell me about BERT") == ""

    async def test_retrieve_multi_query_mmr_fallback_and_sources(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        d1 = Document(
            page_content="SparseSciBERT achieves 74.2 F1 on SciFact.",
            metadata={
                "chunk_id": "c1",
                "paper_id": "p1",
                "page_number": 2,
                "source_filename": "a.pdf",
            },
        )
        d2 = Document(
            page_content="Graph neural networks perform message passing on citation graphs.",
            metadata={"chunk_id": "c2", "paper_id": "p2", "page": 0},
        )

        async def _fake_ver(_cid):
            return 1

        async def _fake_dense(_q, k=0, chat_id=None, paper_ids=None, **_kw):
            assert paper_ids == ["p1"]
            return [(d1, 0.9), (d2, 0.7)]

        monkeypatch.setattr(retriever, "get_chat_version", _fake_ver)
        monkeypatch.setattr(retriever, "_build_bm25", lambda _cid: retriever._BM25Index([d1, d2]))
        monkeypatch.setattr(retriever, "async_search_with_score", _fake_dense)
        monkeypatch.setattr(
            retriever, "_get_graph_context_and_boosts", lambda _cid, _q, **_kw: ("A -USES-> B", {})
        )
        monkeypatch.setattr(
            retriever,
            "rerank_documents_with_scores",
            lambda _q, texts, top_k: [(i, t, 2.0 - i * 0.2) for i, t in enumerate(texts[:top_k])],
        )
        monkeypatch.setattr(settings, "ENABLE_MULTI_QUERY", True)
        monkeypatch.setattr(settings, "ENABLE_MMR_DIVERSIFY", True)
        monkeypatch.setattr(settings, "MMR_LAMBDA", 0.75)

        ctx, sources = await retriever.retrieve_context_with_sources(
            "What does SparseSciBERT achieve on SciFact?", "c1", top_k=1, paper_ids=["p1"]
        )
        assert "### Retrieved Chunks" in ctx and "### Knowledge Graph Context" in ctx
        assert len(sources) == 1 and sources[0]["page"] == 2
        # Cache hit on second call does not rebuild BM25
        monkeypatch.setattr(
            retriever,
            "_build_bm25",
            lambda _cid: (_ for _ in ()).throw(AssertionError("should be cached")),
        )
        ctx_only = await retriever.retrieve_documents_async(
            "What does SparseSciBERT achieve?", "c1", top_k=1, paper_ids=["p1"]
        )
        assert "SparseSciBERT" in ctx_only

        # Fallback when BM25 raises CustomException + empty result path
        retriever.invalidate_retriever_cache("c1")
        monkeypatch.setattr(settings, "ENABLE_MULTI_QUERY", False)
        monkeypatch.setattr(settings, "ENABLE_MMR_DIVERSIFY", False)

        def _no_bm25(_cid):
            raise retriever.CustomException("no bm25")

        async def _empty_dense(_q, k=0, chat_id=None, paper_ids=None, **_kw):
            return []

        monkeypatch.setattr(retriever, "_build_bm25", _no_bm25)
        monkeypatch.setattr(retriever, "async_search_with_score", _empty_dense)
        monkeypatch.setattr(
            retriever, "_get_graph_context_and_boosts", lambda _cid, _q, **_kw: ("", {})
        )
        assert await retriever.retrieve_context_with_sources("q", "c1") == ("", [])

        # _build_sources_and_context out-of-range doc_idx
        ctx_oor, src_oor = retriever._build_sources_and_context([(99, "orphan", 0.1)], [], "")
        assert "orphan" in ctx_oor and src_oor[0]["page"] == 1
        retriever.invalidate_retriever_cache()


# ── qa.py ────────────────────────────────────────────────────────────────────
class TestQA:
    def setup_method(self) -> None:
        qa.invalidate_qa_cache()

    def teardown_method(self) -> None:
        qa.invalidate_qa_cache()

    def test_helpers_confidence_and_abstention(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert qa.sanitize_citations("", 2) == ""
        assert qa.sanitize_citations("A [1] B [9] , C [2].", 2) == "A [1] B, C [2]."
        assert qa._format_answer("FooBar\n\n\n\nBaz") == "FooBar\n\nBaz"
        assert qa._format_gap_item({"description": "Need datasets"}) == "Need datasets"
        assert qa._format_gap_item("Plain gap") == "Plain gap"
        assert qa._format_gap_item(None) == ""

        assert qa._compute_confidence("q", "", "") == 0.1
        high = qa._compute_confidence("scifact f1", "scifact f1", "", [{"score": 0.9}] * 5)
        logit = qa._compute_confidence("scifact", "scifact", "", [{"score": 3.5}])
        no_src = qa._compute_confidence("scifact", "", "scifact paper context", [])
        no_ctx_src = qa._compute_confidence("scifact", "scifact", "", [])
        assert 0.5 < high <= 1.0
        assert 0.0 < logit <= 1.0
        assert 0.0 < no_src < 1.0
        assert 0.0 < no_ctx_src < 1.0

        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", False)
        assert qa.should_abstain(0.01) is False
        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", True)
        monkeypatch.setattr(settings, "QA_ABSTENTION_THRESHOLD", 0.5)
        assert qa.should_abstain(0.49) is True
        assert qa.should_abstain(0.50) is False

        prompt = qa._build_prompt("Q?", "chunk", "paper", history_context="prev")
        assert "untrusted_conversation_history" in prompt
        assert "untrusted_paper_context" in prompt

    async def test_get_paper_context_and_gather_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        class _FakeSession:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *_a):
                return False

        analysis = SimpleNamespace(
            filename="paper.pdf",
            refined_summary="A concise summary.",
            entities={
                "models": ["BERT"],
                "datasets": ["SciFact"],
                "metrics": ["F1"],
                "methods": ["RRF"],
            },
            research_gaps=[{"gap": "Multilingual"}, {"description": "Low-resource"}, "Scale"],
        )

        async def _get_analyses(_db, _cid):
            return [analysis]

        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.database.engine",
            SimpleNamespace(AsyncSessionLocal=lambda: _FakeSession()),
        )
        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.database.repos.papers",
            SimpleNamespace(get_chat_analyses=_get_analyses),
        )
        txt = await qa._get_paper_context("c1")
        assert "Models: BERT" in txt and "Research Gaps: Multilingual; Low-resource; Scale" in txt

        async def _empty_analyses(_db, _cid):
            return []

        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.database.repos.papers",
            SimpleNamespace(get_chat_analyses=_empty_analyses),
        )
        assert await qa._get_paper_context("c1") == ""

        async def _broken_analyses(_db, _cid):
            raise RuntimeError("db down")

        monkeypatch.setitem(
            sys.modules,
            "src.paperloom.database.repos.papers",
            SimpleNamespace(get_chat_analyses=_broken_analyses),
        )
        assert await qa._get_paper_context("c1") == ""

        # _gather_context handles individual task exceptions & outer failure
        async def _boom_retrieve(*_a, **_kw):
            raise RuntimeError("rag boom")

        async def _boom_ctx(_cid):
            raise RuntimeError("ctx boom")

        monkeypatch.setattr(qa, "retrieve_context_with_sources", _boom_retrieve)
        monkeypatch.setattr(qa, "_get_paper_context", _boom_ctx)
        assert await qa._gather_context("q", "c1") == ("", [], "")

        with pytest.MonkeyPatch.context() as mp:

            def _noop_wait(coro, **_kw):
                coro.close()
                return None

            async def _outer_close(*_args, **_kw):
                raise RuntimeError("gather boom")

            mp.setattr(qa.asyncio, "wait_for", _noop_wait)
            mp.setattr(qa.asyncio, "gather", _outer_close)
            assert await qa._gather_context("q", "c1") == ("", [], "")

    async def test_run_qa_system_cache_abstention_camelcase_and_errors(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ver = {"v": 1}

        async def _get_ver(_cid):
            return ver["v"]

        seen_queries: list[str] = []

        async def _fake_gather(q, _cid, *, paper_ids=None, query_type="factual", alias_map=None):
            _ = (paper_ids, query_type, alias_map)
            seen_queries.append(q)
            return (
                "### Retrieved Chunks\n[1] SparseSciBERT reaches 74.2 F1 on SciFact.",
                "",
                [{"index": 1, "paper_id": "p1", "filename": "a.pdf", "page": 1, "score": 0.9}],
                "Paper: a.pdf",
            )

        chat_calls = {"n": 0}
        long_answer = (
            "SparseSciBERT achieves 74.2 F1 on SciFact [1], outperforming baseline BERT "
            "and DenseRetrieval models across multi-hop scientific queries."
        )

        async def _fake_chat(prompt, model=None, **_kw):
            chat_calls["n"] += 1
            return SimpleNamespace(content=long_answer)

        monkeypatch.setattr(qa, "get_chat_version", _get_ver)
        monkeypatch.setattr(qa, "_gather_graphrag_context", _fake_gather)
        monkeypatch.setattr(qa.ollama_client, "chat", _fake_chat)
        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", False)

        # raw_user_message takes precedence over transformed query; CamelCase preserved
        res1 = await qa.run_qa_system(
            "history-wrapped query",
            "c1",
            llm_id="model-a",
            raw_user_message="How does SparseSciBERT score?",
        )
        assert seen_queries[0] == "How does SparseSciBERT score?"
        assert "SparseSciBERT" in res1["answer"] and "DenseRetrieval" in res1["answer"]
        assert res1.get("cached") is None

        # Cache hit
        res2 = await qa.run_qa_system(
            "ignored", "c1", llm_id="model-a", raw_user_message="How does SparseSciBERT score?"
        )
        assert res2["cached"] is True and chat_calls["n"] == 1

        # Version bump -> cache miss
        ver["v"] = 2
        await qa.run_qa_system(
            "ignored", "c1", llm_id="model-a", raw_user_message="How does SparseSciBERT score?"
        )
        assert chat_calls["n"] == 2

        # Model change -> cache miss
        await qa.run_qa_system(
            "ignored", "c1", llm_id="model-b", raw_user_message="How does SparseSciBERT score?"
        )
        assert chat_calls["n"] == 3

        # Abstention is NOT cached
        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", True)
        monkeypatch.setattr(settings, "QA_ABSTENTION_THRESHOLD", 0.99)
        abst = await qa.run_qa_system("abstain?", "c1", llm_id="model-c")
        assert abst["abstained"] is True and abst["answer"] == qa.ABSTENTION_MESSAGE
        assert len(qa._answer_cache) == 3

        # Cache eviction (expired + oldest)
        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", False)
        monkeypatch.setattr(qa, "_MAX_CACHE_SIZE", 2)
        qa.invalidate_qa_cache("c1")
        monkeypatch.setattr(qa.time, "monotonic", lambda: 100.0)
        await qa.run_qa_system("q1", "c1", llm_id="m")
        monkeypatch.setattr(qa.time, "monotonic", lambda: 105.0)
        await qa.run_qa_system("q2", "c1", llm_id="m")
        monkeypatch.setattr(qa.time, "monotonic", lambda: 106.0)
        await qa.run_qa_system("q3", "c1", llm_id="m")
        assert len(qa._answer_cache) == 2
        monkeypatch.setattr(qa.time, "monotonic", lambda: 900.0)
        await qa.run_qa_system("q4", "c1", llm_id="m")
        assert len(qa._answer_cache) == 1

        # Ollama failure returns honest QA_ERROR_MESSAGE, skips abstention, and is never cached
        async def _boom_chat(*_a, **_kw):
            raise RuntimeError("ollama down")

        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", True)
        monkeypatch.setattr(settings, "QA_ABSTENTION_THRESHOLD", 0.99)
        monkeypatch.setattr(qa.ollama_client, "chat", _boom_chat)
        cache_before = len(qa._answer_cache)
        fb = await qa.run_qa_system("fail-q", "c1", llm_id="m")
        assert fb["generation_failed"] is True
        assert fb["answer"] == qa.QA_ERROR_MESSAGE
        assert fb["source"] == "error"
        assert fb["confidence"] == 0.0
        assert fb["abstained"] is False
        assert len(qa._answer_cache) == cache_before

        # No context returns source="none"
        async def _empty_gather(*_a, **_kw):
            return "", "", [], ""

        monkeypatch.setattr(qa, "_gather_graphrag_context", _empty_gather)
        none_res = await qa.run_qa_system("missing?", "c1")
        assert none_res["source"] == "none"

        qa.invalidate_qa_cache()
        assert not qa._answer_cache

    async def test_stream_qa_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def _empty_gather(*_a, **_kw):
            return "", "", [], ""

        monkeypatch.setattr(qa, "_gather_graphrag_context", _empty_gather)
        evs_empty = [ev async for ev in qa.stream_qa_with_sources("q", "c1")]
        assert "No relevant information" in evs_empty[0]
        assert evs_empty[-1]["type"] == "sources"

        async def _gather_ok(*_a, **_kw):
            return "chunk text", "", [{"index": 1, "score": 0.2}], ""

        monkeypatch.setattr(qa, "_gather_graphrag_context", _gather_ok)
        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", True)
        monkeypatch.setattr(settings, "QA_ABSTENTION_THRESHOLD", 0.99)
        evs_abs = [ev async for ev in qa.stream_qa_with_sources("q", "c1")]
        assert evs_abs[0] == qa.ABSTENTION_MESSAGE and evs_abs[-1]["abstained"] is True

        monkeypatch.setattr(settings, "QA_CONFIDENCE_ABSTAIN_ENABLED", False)

        async def _stream_fail(*_a, **_kw):
            raise RuntimeError("stream reset")
            yield  # pragma: no cover

        monkeypatch.setattr(qa.ollama_client, "stream_chat", _stream_fail)
        evs_err = [ev async for ev in qa.stream_qa_with_sources("q", "c1")]
        assert evs_err == [
            {"type": "error", "detail": qa.QA_ERROR_MESSAGE, "query_type": "factual"}
        ]

        async def _stream_ok(*_a, **_kw):
            yield SimpleNamespace(content="tok1 ")
            yield SimpleNamespace(content="")
            yield SimpleNamespace(content="tok2")

        monkeypatch.setattr(qa.ollama_client, "stream_chat", _stream_ok)
        tokens_only = [t async for t in qa.stream_qa("q", "c1")]
        assert tokens_only == ["tok1 ", "tok2"]


# ── reranker.py ──────────────────────────────────────────────────────────────
class TestReranker:
    def setup_method(self) -> None:
        reranker.clear_rerank_cache()

    def teardown_method(self) -> None:
        reranker.clear_rerank_cache()

    def test_cache_key_hashes_all_docs_and_load_unload(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs_a = [f"doc {i}" for i in range(10)]
        docs_b = [*docs_a[:9], "doc 9 MODIFIED"]
        assert reranker._cache_key("q", docs_a, 5) != reranker._cache_key("q", docs_b, 5)

        moved: list[str] = []
        model = SimpleNamespace(model=SimpleNamespace(to=lambda dev: moved.append(dev)))
        reranker._unload_reranker(model)
        assert moved == ["cpu"]
        reranker._unload_reranker(SimpleNamespace())  # no inner model attribute

        # _load_reranker CPU, CUDA dtype, and TypeError torch_dtype fallback
        seen_kwargs: list[dict[str, Any]] = []

        def _fake_load(cls, name, **kw):
            seen_kwargs.append(kw)
            if "dtype" in kw.get("model_kwargs", {}):
                raise TypeError("dtype unsupported")
            return f"ce:{name}:{kw['device']}"

        monkeypatch.setattr(reranker, "load_with_local_fallback", _fake_load)
        fake_st = SimpleNamespace(CrossEncoder=object)
        fake_torch = SimpleNamespace(float16="fp16", inference_mode=lambda: _NullCtx())
        monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
        monkeypatch.setitem(sys.modules, "torch", fake_torch)
        assert reranker._load_reranker("cpu").endswith(":cpu")
        assert reranker._load_reranker("cuda").endswith(":cuda")
        assert seen_kwargs[-1]["model_kwargs"] == {"torch_dtype": "fp16"}

        # get_reranker delegates to coordinator (and propagates unavailable)
        monkeypatch.setattr(reranker.coordinator, "register", lambda *_a, **_kw: None)
        monkeypatch.setattr(reranker.coordinator, "get", lambda _k, prefer_gpu=True: "loaded")
        assert reranker.get_reranker() == "loaded"
        monkeypatch.setattr(
            reranker.coordinator,
            "get",
            lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no gpu/ram")),
        )
        with pytest.raises(RuntimeError, match="no gpu/ram"):
            reranker.get_reranker()

    def test_score_pairs_oom_fallback_and_cache_eviction(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert reranker.score_pairs([]) == []
        assert reranker.rerank_documents_with_scores("q", [], top_k=3) == []
        assert reranker.rerank_documents_with_scores("q", ["a"], top_k=0) == []

        # OOM fallback on coordinator path moves inner model to cpu and calls set_device
        class _OomModel:
            def __init__(self) -> None:
                self._target_device = "cuda"
                self.moved_to: list[str] = []
                self.model = self

            def to(self, dev: str):
                self.moved_to.append(dev)
                return self

            def float(self):
                return self

            def predict(self, batch):
                if self._target_device == "cuda":
                    raise RuntimeError("CUDA out of memory")
                return [float(len(b[1])) for b in batch]

        oom_model = _OomModel()
        set_dev_calls: list[tuple[str, str]] = []

        class _FakeAcquire:
            def __enter__(self):
                return oom_model

            def __exit__(self, *_a):
                return False

        monkeypatch.setattr(reranker.coordinator, "register", lambda *_a, **_kw: None)
        monkeypatch.setattr(reranker.coordinator, "acquire", lambda *_a, **_kw: _FakeAcquire())
        monkeypatch.setattr(
            reranker.coordinator,
            "status",
            lambda: {"models": {reranker._MODEL_KEY: {"device": "cuda"}}},
        )
        monkeypatch.setattr(
            reranker.coordinator,
            "set_device",
            lambda k, d: set_dev_calls.append((k, d)),
        )
        scores = reranker.score_pairs([("q", "short"), ("q", "much longer doc")], batch_size=2)
        assert scores == [5.0, 15.0]
        assert "cpu" in oom_model.moved_to
        assert set_dev_calls and set_dev_calls[0] == (reranker._MODEL_KEY, "cpu")

        # Real scores even when len(docs) <= top_k + cache hit + overflow eviction
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(
                reranker, "score_pairs", lambda pairs, **_kw: [float(i) for i in range(len(pairs))]
            )
            mp.setattr(reranker, "_MAX_CACHE_SIZE", 2)
            mp.setattr(reranker.time, "monotonic", lambda: 10.0)
            r1 = reranker.rerank_documents_with_scores("q1", ["a", "b"], top_k=5)
            assert [s for _, _, s in r1] == [1.0, 0.0]
            # Second call hits cache without invoking score_pairs
            mp.setattr(
                reranker,
                "score_pairs",
                lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("cache miss")),
            )
            assert reranker.rerank_documents_with_scores("q1", ["a", "b"], top_k=5) == r1

            mp.setattr(reranker, "score_pairs", lambda pairs, **_kw: [0.5] * len(pairs))
            mp.setattr(reranker.time, "monotonic", lambda: 15.0)
            reranker.rerank_documents_with_scores("q2", ["a"], top_k=1)
            mp.setattr(reranker.time, "monotonic", lambda: 16.0)
            reranker.rerank_documents_with_scores("q3", ["a"], top_k=1)
            assert len(reranker._cache) == 2

            mp.setattr(reranker.time, "monotonic", lambda: 500.0)
            reranker.rerank_documents_with_scores("q4", ["a"], top_k=1)
            assert len(reranker._cache) == 1

        # Explicit model passed directly to score_pairs & bypasses rerank cache
        assert (
            len(reranker.score_pairs([("scifact", "scifact hit")], model=FakeCrossEncoder())) == 1
        )
        out = reranker.rerank_documents_with_scores(
            "scifact", ["irrelevant", "scifact hit"], top_k=2, model=FakeCrossEncoder()
        )
        assert out[0][0] == 1


class _NullCtx:
    def __enter__(self):
        return None

    def __exit__(self, *_a):
        return False


# ── rag/pdf/* & pdf_parser.py ────────────────────────────────────────────────
class TestPdfBackendsAndParser:
    def test_pymupdf_helpers_and_multipage_parse(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert pdf_protocol.table_to_markdown([]) == ""
        md = pdf_protocol.table_to_markdown([["A|B", "C"], ["1"], ["", ""]])
        assert r"A\|B" in md and "| 1 |  |" in md

        assert pdf_protocol.is_equation_text("x") is False
        assert pdf_protocol.is_equation_text("∑ x = λ + μ") is True
        assert pymupdf_backend._rect_overlaps((0, 0, 10, 10), (20, 20, 30, 30)) is False
        assert pymupdf_backend._rect_overlaps((0, 0, 10, 10), (0, 0, 10, 10)) is True
        assert pymupdf_backend._rect_overlaps((0, 0, 10, 10), (6, 0, 16, 10)) is False

        # _order_two_column_blocks: single item, trailing References, single-column fallback
        single = [{"kind": "text", "bbox": (0, 0, 100, 10), "text": "only"}]
        assert pymupdf_backend._order_two_column_blocks(single, 600.0) == single
        with_refs = [
            {"kind": "text", "bbox": (20, 10, 580, 30), "text": "Wide Title"},
            {"kind": "text", "bbox": (20, 60, 280, 90), "text": "L1"},
            {"kind": "text", "bbox": (20, 110, 280, 140), "text": "L2"},
            {"kind": "text", "bbox": (320, 60, 580, 90), "text": "R1"},
            {"kind": "text", "bbox": (320, 110, 580, 140), "text": "R2"},
            {"kind": "text", "bbox": (20, 200, 580, 220), "text": "Wide Footer"},
            {"kind": "text", "bbox": (20, 300, 580, 330), "text": "References\n[1] Ref"},
        ]
        ordered = [b["text"] for b in pymupdf_backend._order_two_column_blocks(with_refs, 600.0)]
        assert ordered[0] == "Wide Title" and ordered[-1].startswith("References")
        assert ordered.index("L2") < ordered.index("R1")

        # Rich generated PDF: multi-page, two-column, centered block, table with |, image/logo, refs
        pdf_path = _build_rich_pdf(tmp_path / "rich.pdf")
        assert pdf_protocol.check_pdf_page_limit(str(pdf_path), max_pages=10) == 2
        with pytest.raises(pdf_protocol.CustomException, match="exceeding limit"):
            pdf_protocol.check_pdf_page_limit(str(pdf_path), max_pages=1)

        monkeypatch.setattr(settings, "EXTRACT_FIGURES", True)
        parsed = pymupdf_backend.PyMuPDFParser().parse(str(pdf_path))
        assert parsed.parser_name == "pymupdf"
        assert len(parsed.pages) == 2
        assert parsed.tables and any("|" in t.markdown for t in parsed.tables)
        assert len(parsed.figures) == 1  # tiny 40x40 logo filtered out
        assert "Smith et al." in parsed.references_raw
        block_types = {b.block_type for p in parsed.pages for b in p.blocks}
        assert "table" in block_types
        assert "figure_caption" in block_types
        assert "reference" in block_types

        # Inline references split
        inline_pdf = _build_inline_refs_pdf(tmp_path / "inline_refs.pdf")
        monkeypatch.setattr(settings, "EXTRACT_FIGURES", False)
        inline_parsed = pymupdf_backend.PyMuPDFParser().parse(str(inline_pdf))
        assert "Inline Reference Paper" in inline_parsed.references_raw
        assert inline_parsed.figures == []

    def test_docling_parser_mocked_and_backend_factory(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from docling_core.types.doc import (
            FormulaItem,
            PictureItem,
            SectionHeaderItem,
            TableItem,
            TextItem,
            TitleItem,
        )

        pdf_path = _build_inline_refs_pdf(tmp_path / "docling_stub.pdf")

        def _prov(page_no: int) -> list[Any]:
            return [SimpleNamespace(page_no=page_no)]

        title = MagicMock(spec=TitleItem)
        title.prov = _prov(1)
        title.text = "Paper Title"

        sec_intro = MagicMock(spec=SectionHeaderItem)
        sec_intro.prov = _prov(1)
        sec_intro.text = "1. Introduction"

        tbl_ok = MagicMock(spec=TableItem)
        tbl_ok.prov = _prov(1)
        tbl_ok.export_to_dataframe.return_value = SimpleNamespace(
            columns=["Col", "Val"],
            values=SimpleNamespace(tolist=lambda: [["A|B", "1"]]),
        )
        tbl_ok.caption_text.return_value = "Table 1: OK"

        tbl_fb = MagicMock(spec=TableItem)
        tbl_fb.prov = _prov(1)
        tbl_fb.export_to_dataframe.side_effect = RuntimeError("df fail")
        tbl_fb.export_to_markdown.return_value = "| X | Y |\n| --- | --- |\n| 1 | 2 |"
        tbl_fb.caption_text.side_effect = RuntimeError("no caption")

        tbl_skip = MagicMock(spec=TableItem)
        tbl_skip.prov = _prov(1)
        tbl_skip.export_to_dataframe.side_effect = RuntimeError("df fail")
        tbl_skip.export_to_markdown.side_effect = RuntimeError("md fail")

        pic_with_img = MagicMock(spec=PictureItem)
        pic_with_img.prov = _prov(1)
        pic_with_img.caption_text.return_value = "Figure 1: Plot"

        class _FakePil:
            size = (150, 150)
            mode = "L"

            def convert(self, _mode: str):
                return self

            def save(self, buf: io.BytesIO, format: str = "PNG"):
                buf.write(_make_png_bytes(150, 150))

        pic_with_img.get_image.return_value = _FakePil()

        pic_err = MagicMock(spec=PictureItem)
        pic_err.prov = _prov(1)
        pic_err.caption_text.side_effect = RuntimeError("cap fail")
        pic_err.get_image.side_effect = RuntimeError("img fail")

        formula = MagicMock(spec=FormulaItem)
        formula.prov = _prov(1)
        formula.text = "E = mc^2"

        para = MagicMock(spec=TextItem)
        para.prov = _prov(1)
        para.text = "Body paragraph text."

        sec_refs = MagicMock(spec=SectionHeaderItem)
        sec_refs.prov = _prov(2)
        sec_refs.text = "References"

        ref_item = MagicMock(spec=TextItem)
        ref_item.prov = _prov(2)
        ref_item.text = "[1] Author 2024."

        fake_doc = SimpleNamespace(
            iterate_items=lambda: [
                (title, 0),
                (sec_intro, 1),
                (tbl_ok, 1),
                (tbl_fb, 1),
                (tbl_skip, 1),
                (pic_with_img, 1),
                (pic_err, 1),
                (formula, 1),
                (para, 1),
                (sec_refs, 1),
                (ref_item, 1),
            ]
        )
        fake_converter = MagicMock()
        fake_converter.convert.return_value = SimpleNamespace(document=fake_doc)
        monkeypatch.setattr(docling_backend, "_get_docling_converter", lambda: fake_converter)
        monkeypatch.setattr(settings, "EXTRACT_FIGURES", True)

        parsed = docling_backend.DoclingParser().parse(str(pdf_path))
        assert parsed.parser_name == "docling"
        assert len(parsed.tables) == 2
        assert len(parsed.figures) == 1 and parsed.figures[0].image_bytes is not None
        assert "Author 2024." in parsed.references_raw
        types = {b.block_type for p in parsed.pages for b in p.blocks}
        assert {"heading", "table", "figure_caption", "equation", "paragraph", "reference"} <= types

        # Fallback figure extraction path when Docling returns zero image_bytes
        pic_with_img.get_image.return_value = None
        fallback_fig = pdf_protocol.ParsedFigure(
            page=0, caption="Fallback Fig", width=200, height=200, image_bytes=b"png"
        )
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(docling_backend, "extract_figures_from_pdf", lambda _p: [fallback_fig])
            parsed_fb = docling_backend.DoclingParser().parse(str(pdf_path))
            assert parsed_fb.figures == [fallback_fig]

            # Fallback figure extraction failure logged and tolerated
            mp.setattr(
                docling_backend,
                "extract_figures_from_pdf",
                lambda _p: (_ for _ in ()).throw(RuntimeError("fallback fail")),
            )
            parsed_fb2 = docling_backend.DoclingParser().parse(str(pdf_path))
            assert parsed_fb2.pages

        # _build_docling_pipeline_options CUDA + OCR, and lazy converter singleton
        opts_cuda = docling_backend._build_docling_pipeline_options(
            enable_ocr=True, device="cuda", extract_figures=False
        )
        assert opts_cuda.do_ocr is True

        # extract_figures_from_pdf: skips corrupt xref and converts non-PNG image
        fake_doc_figs = MagicMock()
        fake_doc_figs.__enter__.return_value = fake_doc_figs
        fake_doc_figs.__exit__.return_value = False
        fake_page = MagicMock()
        fake_page.get_images.return_value = [(1,), (1,), (2,), (3,)]
        fake_page.get_image_rects.return_value = []
        fake_page.get_text.return_value = []
        fake_doc_figs.__iter__.return_value = [fake_page]
        fake_doc_figs.extract_image.side_effect = [
            RuntimeError("bad xref"),
            {"image": b"", "width": 200, "height": 200, "ext": "png"},
            {"image": b"rawjpeg", "width": 200, "height": 200, "ext": "jpeg"},
        ]
        monkeypatch.setattr(
            pymupdf_backend, "_match_nearest_figure_caption", lambda *_a, **_kw: "Fig"
        )
        with pytest.MonkeyPatch.context() as mp:
            import pymupdf as real_pymupdf

            mp.setattr(real_pymupdf, "open", lambda _p: fake_doc_figs)
            mp.setattr(
                real_pymupdf,
                "Pixmap",
                lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("conv fail")),
            )
            extracted = pymupdf_backend.extract_figures_from_pdf(str(pdf_path))
            assert len(extracted) == 1 and extracted[0].image_ext == "jpeg"

        # Backend factory (including docling ImportError fallback)
        assert isinstance(pdf_pkg.get_pdf_parser("pymupdf"), pymupdf_backend.PyMuPDFParser)
        assert isinstance(pdf_pkg.get_pdf_parser("docling"), docling_backend.DoclingParser)
        assert isinstance(pdf_pkg.get_pdf_parser("unknown_backend"), pymupdf_backend.PyMuPDFParser)
        import builtins

        real_import = builtins.__import__

        def _block_docling(name, *args, **kwargs):
            if name == "docling":
                raise ImportError("no docling")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _block_docling)
        assert isinstance(pdf_pkg.get_pdf_parser("docling"), pymupdf_backend.PyMuPDFParser)

    async def test_pdf_parser_orchestration_fallbacks_and_errors(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert pdf_parser._clean_preserve_breaks("") == ""
        assert pdf_parser._clean_preserve_breaks("a  b\r\n\r\n\r\n\r\nc") == "a b\n\nc"

        fig_dir = tmp_path / "figs"
        figs = [
            pdf_protocol.ParsedFigure(page=0, image_bytes=None),
            pdf_protocol.ParsedFigure(page=0, image_bytes=b"img1", image_ext="weird"),
            pdf_protocol.ParsedFigure(page=1, image_bytes=b"img2", image_ext="JPG"),
        ]
        pdf_parser._persist_figure_images(figs, None)
        pdf_parser._persist_figure_images(figs, str(fig_dir))
        assert figs[1].image_path.endswith("p1_fig1.png")
        assert figs[2].image_path.endswith("p2_fig2.jpg")
        assert Path(figs[1].image_path).read_bytes() == b"img1"

        with pytest.raises(pdf_parser.CustomException, match="No documents"):
            await pdf_parser.create_text_chunks([])

        assert pdf_parser._chunk_documents_sync([Document(page_content="tiny")]) == []
        chunks_default_page = pdf_parser._chunk_documents_sync(
            [Document(page_content="A" * 200, metadata={"section": "body"})],
            chat_id="c1",
            paper_id="p1",
            source_filename="s.pdf",
        )
        assert chunks_default_page[0].metadata["page_number"] == 1
        assert chunks_default_page[0].metadata["paper_id"] == "p1"

        # Missing file
        with pytest.raises(pdf_parser.CustomException, match="File not found"):
            await pdf_parser.parse_pdf_document(str(tmp_path / "missing.pdf"))

        # Page limit error
        pdf_path = _build_rich_pdf(tmp_path / "p.pdf")
        monkeypatch.setattr(pdf_parser, "MAX_PDF_PAGES", 1)
        with pytest.raises(pdf_parser.CustomException, match="exceeding limit"):
            await pdf_parser.parse_pdf_document(str(pdf_path), backend="pymupdf")
        monkeypatch.setattr(pdf_parser, "MAX_PDF_PAGES", 50)

        # Docling failure falls back to PyMuPDF
        class _FailingDocling:
            name = "docling"

            def parse(self, _p: str):
                raise RuntimeError("docling crash")

        monkeypatch.setattr(pdf_parser, "get_pdf_parser", lambda _b=None: _FailingDocling())
        monkeypatch.setattr(settings, "EXTRACT_FIGURES", True)
        all_chunks, parsed = await pdf_parser.parse_pdf_document(
            str(pdf_path),
            chat_id="c1",
            paper_id="p1",
            source_filename="rich.pdf",
            figures_dir=str(tmp_path / "out_figs"),
        )
        assert parsed.parser_name == "pymupdf"
        assert any(c.metadata.get("type") == "table" for c in all_chunks)
        assert any(c.metadata.get("type") == "figure" for c in all_chunks)

        # PyMuPDF failure re-raises
        class _FailingMuPdf:
            name = "pymupdf"

            def parse(self, _p: str):
                raise ValueError("corrupt")

        monkeypatch.setattr(pdf_parser, "get_pdf_parser", lambda _b=None: _FailingMuPdf())
        with pytest.raises(ValueError, match="corrupt"):
            await pdf_parser.parse_pdf_document(str(pdf_path), backend="pymupdf")

        # Empty pages raises CustomException
        class _EmptyParser:
            name = "pymupdf"

            def parse(self, _p: str):
                return pdf_protocol.ParsedDocument(pages=[], parser_name="pymupdf")

        monkeypatch.setattr(pdf_parser, "get_pdf_parser", lambda _b=None: _EmptyParser())
        with pytest.raises(pdf_parser.CustomException, match="No content extracted"):
            await pdf_parser.parse_pdf_document(str(pdf_path), backend="pymupdf")

        # Convenience wrappers
        monkeypatch.setattr(pdf_parser, "get_pdf_parser", pdf_pkg.get_pdf_parser)
        s_chunks, s_tables, s_refs = await pdf_parser.parse_pdf_structured(
            str(pdf_path), backend="pymupdf"
        )
        assert s_chunks and s_tables and "Smith" in s_refs
        monkeypatch.setattr(settings, "PDF_PARSER", "pymupdf")
        assert await pdf_parser.parse_pdf(str(pdf_path))


# ── chunking.py & verifier.py ────────────────────────────────────────────────
class TestChunkingAndVerifier:
    def test_chunking_edge_cases(self) -> None:
        assert chunking.format_contextual_header() == ""
        assert (
            chunking.format_contextual_header("abc.pdf", "methods", "bad-page") == "abc | Methods"
        )
        assert chunking.format_contextual_header("abc.pdf", "methods", 0) == "abc | Methods"
        assert chunking.prepend_contextual_header("raw text", {}) == "raw text"
        assert chunking.prepend_contextual_header(
            "raw", {"filename": "a.pdf", "section": "intro", "page_number": 2}
        ).startswith("[a | Intro | p. 2]\n")

        assert chunking.dedupe_and_mmr_diversify([], top_k=3) == []
        assert chunking.dedupe_and_mmr_diversify([(0, "a", 1.0)], top_k=0) == []
        assert chunking.dedupe_and_mmr_diversify([(0, "a", 1.0)], top_k=3) == [(0, "a", 1.0)]
        # Identical scores (span=1 fallback) + dup filtering
        mmr = chunking.dedupe_and_mmr_diversify(
            [(0, "one two three", 1.0), (1, "one two three", 1.0)], top_k=2, dup_threshold=0.8
        )
        assert [x[0] for x in mmr] == [0]

        assert chunking.multi_query_variants("") == []
        assert chunking.multi_query_variants("ai") == ["ai"]

    def test_verifier_edge_cases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert verifier._sigmoid(0.0) == 0.5
        assert verifier._sigmoid(100.0) == 1.0
        assert verifier._sigmoid(-100.0) < 1e-12
        assert verifier.split_sentences("") == []
        assert verifier.split_sentences("Short. Ten chars!!") == ["Ten chars!!"]
        assert verifier.split_sentences("Too tiny. 1234567890") == ["1234567890"]

        # No 15-sentence truncation
        many_sents = " ".join(
            f"Sentence number {i} reports valid experimental findings here." for i in range(20)
        )
        assert len(verifier.split_sentences(many_sents)) == 20

        assert "BERT" in verifier.verbalize_triple("BERT", "USES", "Attention")
        assert verifier.verbalize_triple("A", "CUSTOM_REL", "B") == "A custom rel B."

        assert verifier._expand_numeric_forms("abc", "") == set()
        assert "0.75" in verifier._expand_numeric_forms("75", "%")
        assert "75" in verifier._expand_numeric_forms("0.75", "")
        nums = verifier.extract_numbers("In 2024, 3 runs hit 92.5% and 0.80 F1.")
        raw_nums = [r for r, _ in nums]
        assert "2024" not in raw_nums and "3" not in raw_nums
        assert "92.5%" in raw_nums and "0.80" in raw_nums

        # Deterministic checks: percent vs fraction match + entity missing
        assert verifier.run_deterministic_checks("Score was 75%.", "Accuracy was 0.75.") == []
        fails = verifier.run_deterministic_checks(
            "Model-V9 achieved 88% on GLUE.",
            "Baseline achieved 70% on GLUE.",
            known_entities=["BERT"],
        )
        assert "numeric_mismatch:88%" in fails
        assert "entity_missing:Model-V9" in fails
        assert (
            verifier.run_deterministic_checks(
                "Model-V9 ran on GLUE.",
                "Baseline ran on GLUE.",
                known_entities=["Model-V9"],
            )
            == []
        )

        # Deterministic check re-runs against top-3 joined candidate chunks
        monkeypatch.setattr(verifier, "score_pairs", lambda _p, **_kw: [3.0, 2.5, 2.0])
        split_rows, split_ok = verifier.verify_claims(
            ["Model-V9 achieved 88% on GLUE benchmark."],
            [
                "Model-V9 is introduced as a sparse architecture here.",
                "Evaluation on GLUE benchmark reaches exactly 88% accuracy.",
                "Unrelated discussion about optimization schedules and warmup.",
            ],
            threshold=0.5,
            known_entities=["BERT"],
        )
        assert split_ok is True and split_rows[0]["is_supported"] is True

        # Numbers checked against FULL chunk text beyond char 220
        long_chunk = ("filler text " * 30) + "Final reported score is 81.3% on SciFact."
        monkeypatch.setattr(verifier, "score_pairs", lambda pairs, **_kw: [3.0] * len(pairs))
        rows, ok = verifier.verify_claims(
            ["The final reported score is 81.3% on SciFact."],
            [{"page_content": long_chunk, "page_number": 4}],
            threshold=0.5,
        )
        assert ok is True and rows[0]["is_supported"] is True and rows[0]["best_page"] == 4

        assert verifier.verify_claims([], ["a" * 40], threshold=0.5) == ([], True)
        assert verifier.verify_claims(["claim"], ["tiny"], threshold=0.5) == ([], False)
        assert verifier.verify_summary("", [])["verifier_available"] is False

        # filter_triples & score_gaps (empty, available, unavailable)
        assert verifier.filter_triples([], []) == []
        assert verifier.score_gaps([], []) == []
        triples = [
            {"subject": "A", "relation": "USES", "object": "B"},
            {"subject": "A", "relation": "USES", "object": "C"},
        ]
        monkeypatch.setattr(verifier, "score_pairs", lambda _p, **_kw: [2.0, -3.0])
        ann = verifier.filter_triples(triples, ["A uses B in detail with enough characters."])
        assert ann[0]["is_supported"] is True and ann[0]["rejected_reason"] is None
        assert ann[1]["is_supported"] is False and str(ann[1]["rejected_reason"]).startswith(
            "low_support:"
        )

        monkeypatch.setattr(verifier, "score_pairs", lambda _p, **_kw: [2.0])
        bad_num_ann = verifier.filter_triples(
            [{"subject": "M", "relation": "ACHIEVES", "object": "99.9%"}],
            ["M achieves 74.2% on benchmark dataset evaluation."],
        )
        assert "numeric_mismatch:99.9%" in str(bad_num_ann[0]["rejected_reason"])

        gaps = verifier.score_gaps(
            [{"gap": "No multilingual evaluation yet"}],
            ["Multilingual benchmarks remain untested across domains."],
        )
        assert 0.0 < gaps[0]["evidence_score"] <= 1.0

        def _boom(*_a, **_kw):
            raise RuntimeError("offline")

        monkeypatch.setattr(verifier, "score_pairs", _boom)
        fb_triples = verifier.filter_triples(triples, ["enough text " * 5])
        assert all(
            t["is_supported"] is None
            and t["faithfulness_score"] is None
            and t["rejected_reason"] == "verifier_unavailable"
            for t in fb_triples
        )
        fb_gaps = verifier.score_gaps([{"gap": "x"}], ["enough text " * 5])
        assert fb_gaps[0]["evidence_score"] is None


# ── utils/* ──────────────────────────────────────────────────────────────────
class TestUtils:
    def test_exporters_bibtex_ris_docx_latex_and_zotero_imports(self) -> None:
        assert exporters.escape_latex("a&b%c$d#e_f{g}h~i^j") == (
            r"a\&b\%c\$d\#e\_f\{g\}h\textasciitilde{}i\textasciicircum{}j"
        )
        papers = [
            {
                "filename": "p1.pdf",
                "entities": {
                    "title": "Alpha {Beta} % Paper",
                    "authors": ["Alice Smith", "Bob Jones"],
                    "year": 2024,
                    "doi": "10.1000/ABC",
                    "arxiv_id": "2401.00001",
                },
                "similar_papers": [
                    {"title": "Dup DOI", "doi": "10.1000/abc"},  # deduped
                    {
                        "title": "Related Paper",
                        "authors": ["Cara Lee"],
                        "venue": "ICLR",
                        "year": 2023,
                        "url": "https://example.org",
                    },
                    {"title": ""},  # skipped
                ],
                "references": [
                    {"title": "Arxiv Ref", "arxiv_id": "2301.12345"},
                    {"title": "Arxiv Ref Dup", "arxiv_id": "2301.12345"},  # deduped
                ],
            },
            {
                "filename": "p2.pdf",
                "entities": {"title": "Alpha Beta Paper", "authors": ["Alice Smith"], "year": 2024},
            },
        ]
        entries = exporters.collect_bibliographic_entries(papers)
        assert len(entries) == 4
        assert (
            len(
                exporters.collect_bibliographic_entries(
                    papers, include_related=False, include_resolved_refs=False
                )
            )
            == 2
        )

        bib = exporters.build_bibtex(papers, extra_entries=[{"title": "Extra", "year": 2025}])
        assert "@article{" in bib and "@misc{" in bib and "archivePrefix = {arXiv}" in bib
        assert exporters.build_bibtex([]) == ""

        # Duplicate citekey numbering + empty author fallback
        used: set[str] = set()
        assert exporters._make_citekey({"title": "a b"}, used) == "paperndwork"
        assert exporters._make_citekey({"title": "a b"}, used) == "paperndwork2"

        ris = exporters.build_ris(
            papers,
            extra_entries=[{"title": "Inject\r\nAU  - Evil", "arxiv_id": "2501.00001"}],
        )
        assert "Inject  AU  - Evil" in ris
        assert "https://arxiv.org/abs/2501.00001" in ris
        assert exporters.build_ris([]) == ""

        lit = {
            "overall_quality": 8.5,
            "themes": ["Retrieval", {"gap": "Efficiency"}],
            "review_text": "First paragraph.\n\nSecond paragraph.",
            "research_gaps_summary": "Gap summary.",
            "future_directions": "Future work.",
            "bibliography": [{"formatted": "Smith 2024."}],
        }
        md = exporters.build_lit_review_markdown(lit)
        assert "## Themes" in md and "## Bibliography" in md
        docx_bytes = exporters.build_lit_review_docx(lit)
        with zipfile.ZipFile(io.BytesIO(docx_bytes)) as zf:
            assert "word/document.xml" in zf.namelist()
        tex_with_bib = exporters.build_lit_review_latex(lit)
        assert r"\begin{enumerate}" in tex_with_bib
        tex_no_bib = exporters.build_lit_review_latex(
            {"review_text": "Only body."}, bib_stem="refs"
        )
        assert r"\bibliography{refs}" in tex_no_bib

        # BibTeX scanner edge cases: nested braces, quoted escaped quote, bareword, unclosed
        raw_bib = """
        @article{k1,
          title = {{Deep} Learning for {NLP}},
          author = "Alice \\"A\\" Smith and Bob Jones",
          year = 2024,
          journal = {NeurIPS},
          doi = {10.1234/TEST},
          eprint = {2402.00001},
        }
        @misc{notitle, year = {2021}}
        @misc{unclosed, title = {Cut off
        """
        parsed_bib = exporters.parse_zotero_bibtex(raw_bib)
        assert len(parsed_bib) == 1
        assert parsed_bib[0]["year"] == 2024 and parsed_bib[0]["doi"] == "10.1234/test"
        assert exporters.parse_zotero_bibtex("@article no brace") == []
        assert exporters._parse_bibtex_fields("nocomma") == {}

        # CSV import edge cases
        raw_csv = (
            "Title,Author,Publication Year,DOI,Publication Title,URL,Abstract Note\n"
            "Paper One,Alice; Bob and Cara,2023-05,10.1/X,ACL,https://x.org,Summary\n"
            ",Missing Title,2022,,,\n"
            "Paper Two,Dan,invalid,,,\n"
        )
        parsed_csv = exporters.parse_zotero_csv(raw_csv)
        assert len(parsed_csv) == 2
        assert parsed_csv[0]["authors"] == ["Alice", "Bob", "Cara"]
        assert parsed_csv[0]["year"] == 2023
        assert parsed_csv[1]["year"] == ""

    def test_exporters_escape_latex_backslash_single_pass(self) -> None:
        assert exporters.escape_latex(r"a\b") == r"a\textbackslash{}b"

    def test_custom_exception_inside_and_outside_except(self) -> None:
        outside = custom_exception.CustomException("outside err")
        assert "Unknown File" in str(outside) and "Line: 0" in str(outside)
        assert outside.__cause__ is None

        try:
            raise ValueError("inner boom")
        except ValueError as err:
            inside = custom_exception.CustomException("wrapped", err)
        assert "ValueError: inner boom" in str(inside)
        assert "test_cov_rag_eval_utils.py" in str(inside)
        assert inside.__cause__ is not None

    def test_logger_redaction_formatters_and_configure_logging(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        red = app_logger._redact("Bearer abc.def-123 eyJhbGciOi.payload.sig user@example.com")
        assert "abc.def-123" not in red and "user@example.com" not in red
        assert "[REDACTED_TOKEN]" in red and "[REDACTED_EMAIL]" in red

        tok = observability.request_id_var.set("req-123")
        try:
            try:
                raise RuntimeError("secret alice@test.com")
            except RuntimeError:
                rec = logging.LogRecord(
                    "t", logging.ERROR, "f.py", 1, "Bearer tok123", (), sys.exc_info()
                )
            json_out = json.loads(app_logger._JsonFormatter().format(rec))
            assert json_out["request_id"] == "req-123"
            assert "[REDACTED_TOKEN]" in json_out["message"]
            assert "[REDACTED_EMAIL]" in json_out["exception"]
            txt_out = app_logger._TextFormatter().format(rec)
            assert "[REDACTED_TOKEN]" in txt_out
        finally:
            observability.request_id_var.reset(tok)

        # Configure logging in text + file mode inside tmp_path
        root = logging.getLogger()
        orig_handlers = list(root.handlers)
        orig_level = root.level
        orig_configured = app_logger._configured
        try:
            root.handlers = []
            app_logger._configured = False
            monkeypatch.chdir(tmp_path)
            monkeypatch.setenv("LOG_FORMAT", "text")
            monkeypatch.setenv("LOG_LEVEL", "DEBUG")
            monkeypatch.setenv("LOG_TO_FILE", "1")
            app_logger.configure_logging()
            app_logger.configure_logging()  # idempotent second call
            assert (tmp_path / "logs").is_dir()
            assert app_logger.get_logger("unit.test").name == "unit.test"
            # OSError creating logs directory is silently handled
            root.handlers = []
            app_logger._configured = False
            monkeypatch.setattr(
                app_logger.os,
                "makedirs",
                lambda *_a, **_kw: (_ for _ in ()).throw(OSError("read-only")),
            )
            app_logger.configure_logging()
        finally:
            for h in root.handlers:
                if h not in orig_handlers:
                    h.close()
            root.handlers = orig_handlers
            root.setLevel(orig_level)
            app_logger._configured = orig_configured

    async def test_observability_contextvars_and_usage(self) -> None:
        assert observability._safe_int("bad", 7) == 7
        assert observability._safe_int(None, 3) == 3

        # No active bucket -> noop
        observability.record_llm_usage("m", SimpleNamespace(usage_metadata={"input_tokens": 5}))

        tok_empty = observability.begin_stage_usage()
        assert observability.end_stage_usage(tok_empty) == {
            "model_name": None,
            "input_tokens": None,
            "output_tokens": None,
            "total_tokens": None,
        }

        # Invalid token reset raises ValueError -> caught and sets None
        other_tok: Any = None
        with ThreadPoolExecutor(max_workers=1) as pool:
            other_tok = pool.submit(observability.begin_stage_usage).result()
        observability.end_stage_usage(other_tok)

        tok = observability.begin_stage_usage()
        observability.record_llm_usage(
            "fallback",
            SimpleNamespace(
                usage_metadata={"input_tokens": 10, "output_tokens": 5},
                response_metadata={"model_name": "qwen3.5:4b"},
            ),
        )
        observability.record_llm_usage(
            "ignored",
            SimpleNamespace(
                usage_metadata=None,
                response_metadata={"token_usage": {"prompt_tokens": 4, "completion_tokens": 6}},
            ),
        )
        summary = observability.end_stage_usage(tok)
        assert summary == {
            "model_name": "ignored",
            "input_tokens": 14,
            "output_tokens": 11,
            "total_tokens": 25,
        }

        t_req = observability.request_id_var.set("r-1")
        t_usr = observability.user_id_var.set("u-1")
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                ctx = await observability.run_in_context(pool, observability.get_log_context)
            assert ctx == {"request_id": "r-1", "user_id": "u-1"}
        finally:
            observability.request_id_var.reset(t_req)
            observability.user_id_var.reset(t_usr)

    def test_text_utils_and_hf_loader(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert text_utils.clean_hyphenated_text("") == ""
        assert text_utils.clean_hyphenated_text("multi-   modal  model") == "multimodal model"
        assert text_utils.clean_paper_title("", default="Untitled") == "Untitled"
        assert text_utils.clean_paper_title("a" * 32 + "_My_Paper.PDF") == "My Paper"
        assert text_utils.clean_paper_title(".pdf", default="Fallback") == "Fallback"

        assert text_utils.strip_latex_subscript("") == ""
        assert text_utils.strip_latex_subscript("DeepNetmse") == "DeepNet"
        for word in ("Dropout", "Layout", "Retrieval", "CrossRef", "Minimax"):
            assert text_utils.strip_latex_subscript(word) == word

        with pytest.raises(ValueError, match="Empty LLM response"):
            text_utils.parse_llm_json("   ")
        assert text_utils.parse_llm_json('```json\n{"a": 1}\n```') == {"a": 1}
        assert text_utils.parse_llm_json('prefix [1,2] {"b": {"c": 3}} trailing') == {"b": {"c": 3}}
        assert text_utils.parse_llm_json('{not valid json} {"ok": true}') == {"ok": True}
        with pytest.raises(ValueError, match="No JSON object"):
            text_utils.parse_llm_json("[1, 2, 3]")

        # hf_loader: local hit, offline failure, online fallback
        calls: list[bool] = []

        def _hit(_name, local_files_only=False, **_kw):
            calls.append(local_files_only)
            return "ok-local"

        assert hf_loader.load_with_local_fallback(_hit, "repo/model") == "ok-local"
        assert calls == [True]

        def _miss_then_hit(_name, local_files_only=False, **_kw):
            if local_files_only:
                raise OSError("not cached")
            return "ok-hub"

        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        with pytest.raises(RuntimeError, match="HF_HUB_OFFLINE=1"):
            hf_loader.load_with_local_fallback(_miss_then_hit, "repo/model")

        monkeypatch.setenv("HF_HUB_OFFLINE", "0")
        assert hf_loader.load_with_local_fallback(_miss_then_hit, "repo/model") == "ok-hub"


# ── evaluation/* ─────────────────────────────────────────────────────────────
class TestEvaluation:
    def test_corpus_loader_sections_manifest_and_papers(self, tmp_path: Path) -> None:
        assert corpus_loader._classify_heading("") is None
        assert corpus_loader._classify_heading("A" * 80) is None
        assert corpus_loader._classify_heading("Introduction.") is None
        assert corpus_loader._classify_heading("2. Methodology") == "methodology"
        assert corpus_loader._classify_heading("3. Experimental Results") == "results"
        assert corpus_loader._classify_heading("5. Conclusion and Future Work") == "conclusion"

        long_text = " ".join(
            f"Sentence {i} contains enough content to test sentence chunk splitting."
            for i in range(40)
        )
        chunks = corpus_loader._chunk_sentences(long_text, max_chars=250)
        assert len(chunks) > 1 and all(len(c) >= 60 for c in chunks)

        secs = corpus_loader.split_text_into_sections(
            "Title Line\nAuthors\nAbstract\nShort.\n1. Introduction\nBody text.\nReferences\n[1] X",
            fallback_abstract="A" * 120,
        )
        assert secs["frontmatter"] == "Title Line Authors"
        assert secs["abstract"] == "A" * 120
        assert "X" not in secs["introduction"]

        pdf_path = _build_rich_pdf(tmp_path / "paper1.pdf")
        assert "SparseSciBERT" in corpus_loader.extract_pdf_text_pymupdf(pdf_path, max_pages=1)

        assert corpus_loader.load_corpus_manifest(tmp_path / "missing.csv") == []
        manifest = tmp_path / "manifest.csv"
        manifest.write_text(
            "arxiv_id,title,year,authors,abstract,categories,pdf_path\n"
            f"2401.00001,Paper One,2024,Alice,{'A' * 110},cs.IR,{pdf_path}\n"
            f"2401.00002,Missing PDF,bad,Bob,Abs,cs.IR,{tmp_path / 'nope.pdf'}\n"
            f",No ID,2024,Cara,Abs,cs.IR,{pdf_path}\n",
            encoding="utf-8",
        )
        assert len(corpus_loader.load_corpus_manifest(manifest, require_pdf=True)) == 1
        assert len(corpus_loader.load_corpus_manifest(manifest, require_pdf=False, limit=1)) == 1
        assert len(corpus_loader.load_corpus_manifest(manifest, require_pdf=False)) == 2

        papers = corpus_loader.load_corpus_papers(manifest, exclude_abstract_from_body=True)
        assert len(papers) == 1
        assert "abstract" not in papers[0]["sections"]
        assert "frontmatter" not in papers[0]["sections"]
        assert papers[0]["chunks"]

    def test_download_papers_validation_cap_and_cli(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        records_file = tmp_path / "papers.jsonl"
        records_file.write_text(
            '{"arxiv_id": "2401.00001"}\n\n{"arxiv_id": "cs/0101001"}\n',
            encoding="utf-8",
        )
        assert len(download_papers.load_paper_records(records_file)) == 2
        real_load = download_papers.load_paper_records
        monkeypatch.setattr(
            download_papers, "load_paper_records", lambda path=records_file: real_load(path)
        )

        # Pre-existing >1024B file skipped without hitting HTTP
        out_dir = tmp_path / "pdfs"
        out_dir.mkdir()
        existing = out_dir / "2401.00001.pdf"
        existing.write_bytes(b"%PDF-" + b"0" * 2048)

        real_client = httpx.Client

        def _client_factory(handler):
            transport = httpx.MockTransport(handler)
            return lambda **_kw: real_client(transport=transport)

        monkeypatch.setattr(
            download_papers.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(200, content=b"%PDF-1.4\nbody")),
        )
        saved = download_papers.download_all(
            limit=2, delay_s=0.0, out_dir=out_dir, papers_file=records_file
        )
        assert [p.name for p in saved] == ["2401.00001.pdf", "cs_0101001.pdf"]

        # Invalid arXiv ID rejected
        bad_file = tmp_path / "bad.jsonl"
        bad_file.write_text('{"arxiv_id": "../evil"}\n', encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid arXiv identifier"):
            download_papers.download_all(out_dir=tmp_path / "pdfs2", papers_file=bad_file)

        # Streaming size cap exceeded
        monkeypatch.setattr(download_papers, "_MAX_PDF_BYTES", 10)
        with pytest.raises(ValueError, match="exceeds 10 bytes"):
            download_papers.download_all(out_dir=tmp_path / "pdfs3", papers_file=records_file)

        # Non-PDF payload rejected
        monkeypatch.setattr(download_papers, "_MAX_PDF_BYTES", 1024)
        monkeypatch.setattr(
            download_papers.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(200, content=b"<html>not pdf</html>")),
        )
        with pytest.raises(ValueError, match="non-PDF payload"):
            download_papers.download_all(out_dir=tmp_path / "pdfs4", papers_file=records_file)

        # Polite sleep triggered when delay_s > 0 and multiple downloads occur
        slept: list[float] = []
        monkeypatch.setattr(download_papers.time, "sleep", lambda s: slept.append(s))
        existing.unlink()
        monkeypatch.setattr(
            download_papers.httpx,
            "Client",
            _client_factory(lambda _r: httpx.Response(200, content=b"%PDF-1.4\nbody")),
        )
        download_papers.download_all(
            limit=2, delay_s=0.25, out_dir=out_dir, papers_file=records_file
        )
        assert slept == [0.25]

        # CLI main
        monkeypatch.setattr(
            download_papers, "download_all", lambda limit=None, delay_s=3.0: [existing]
        )
        monkeypatch.setattr(sys, "argv", ["download_papers", "--limit", "1", "--delay", "0"])
        download_papers.main()

    async def test_eval_run_render_update_docs_and_unknown(self, tmp_path: Path) -> None:
        doc = eval_run.render_evaluation_doc(
            {
                "metadata": {"mode": "fake", "seed": 7},
                "suites": {"retrieval": {"markdown": "| k | v |\n| --- | --- |\n| r | 1 |"}},
            }
        )
        assert "## 1. Retrieval Ablation" in doc
        assert "## 2. Answer Quality" not in doc

        doc_path = tmp_path / "docs" / "EVALUATION.md"
        res = await eval_run.execute_suite(
            suite="retrieval",
            mode="fake",
            limit=2,
            out_dir=tmp_path / "out",
            update_docs=True,
            doc_path=doc_path,
        )
        assert doc_path.exists() and Path(res["json_path"]).exists()

        with pytest.raises(ValueError, match="Unknown suite"):
            await eval_run.execute_suite(suite="nope", mode="fake", out_dir=tmp_path / "out")

    def test_eval_run_cli(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def _fake_exec(**_kw):
            return {"json_path": "a.json", "md_path": "a.md"}

        monkeypatch.setattr(eval_run, "execute_suite", _fake_exec)
        monkeypatch.setattr(
            sys,
            "argv",
            ["evaluation.run", "--suite", "retrieval", "--mode", "fake", "--limit", "1"],
        )
        eval_run.main()

    def test_metrics_edge_cases(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert metrics.recall_at_k(["a"], [], k=5) == 0.0
        assert metrics.recall_at_k(["a", "b"], ["b", "c"], k=2) == 0.5
        assert metrics.mrr(["a"], []) == 0.0
        assert metrics.mrr(["a", "b"], ["z"]) == 0.0
        assert metrics.mrr(["a", "b", "c"], ["c"]) == pytest.approx(1.0 / 3.0)
        assert metrics.ndcg_at_k(["a"], [], k=3) == 0.0
        assert metrics.ndcg_at_k(["a"], ["a"], k=0) == 0.0
        assert metrics.ndcg_at_k(["a", "a", "b"], ["a", "b"], k=3) == pytest.approx(
            (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
        )

        assert metrics.token_f1("", "a") == 0.0
        assert metrics.token_f1("a b", "c d") == 0.0
        assert metrics.token_f1("a b", "a b") == 1.0
        assert metrics.rouge_n("a", "a b", n=2) == 0.0
        assert metrics.rouge_n("a b", "a b", n=0) == 0.0
        assert metrics.rouge_n("a b c", "a b d", n=2) == 0.5
        assert metrics.rouge_n("a b", "c d", n=1) == 0.0
        assert metrics.rouge_l("", "a") == 0.0
        assert metrics.rouge_l("a b", "c d") == 0.0
        assert metrics.rouge_l("a x b", "a y b") == pytest.approx(2.0 / 3.0)

        assert metrics.semantic_similarity([], []) == 0.0
        assert metrics.semantic_similarity([1.0], [1.0, 2.0]) == 0.0
        assert metrics.semantic_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
        assert metrics.semantic_similarity([-1.0, 0.0], [1.0, 0.0]) == 0.0
        assert metrics.semantic_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0

        assert metrics._str_similarity("", "a") == 0.0
        assert (
            metrics.fuzzy_triple_match(
                {"subject": "X", "relation": "USES", "object": "Y"},
                {"subject": "Z", "relation": "USES", "object": "Y"},
            )
            is False
        )
        assert (
            metrics.fuzzy_triple_match(
                {"subject": "BERT", "relation": "TRAINED_ON", "object": "BookCorpus"},
                {"subject": "BERT", "relation": "USES", "object": "BookCorpus"},
            )
            is False
        )
        assert metrics.triple_precision_recall_f1([], [])["f1"] == 1.0
        assert (
            metrics.triple_precision_recall_f1(
                [], [{"subject": "a", "relation": "r", "object": "b"}]
            )["fn"]
            == 1
        )
        assert (
            metrics.triple_precision_recall_f1(
                [{"subject": "a", "relation": "r", "object": "b"}], []
            )["fp"]
            == 1
        )
        t_res = metrics.triple_precision_recall_f1(
            [
                {"subject": "BERT", "relation": "USES", "object": "Attention"},
                {"subject": "BERT", "relation": "USES", "object": "Attention"},
            ],
            [{"subject": "BERT", "relation": "USES", "object": "Attention"}],
        )
        assert t_res["tp"] == 1 and t_res["fp"] == 1 and t_res["fn"] == 0

        assert metrics.mean([]) == 0.0
        assert metrics.mean([1.0, 3.0]) == 2.0
        assert "a | b" in metrics.format_markdown_table(["h1", "h2"], [["a", "b"]])
        assert metrics.fmt_pct(0.12345) == "0.123"
        assert metrics.fmt_ms(12.34) == "12.3"

        monkeypatch.setattr(
            subprocess,
            "check_output",
            lambda *_a, **_kw: (_ for _ in ()).throw(OSError("no git")),
        )
        monkeypatch.setattr(
            importlib.metadata,
            "version",
            lambda _pkg: (_ for _ in ()).throw(importlib.metadata.PackageNotFoundError("x")),
        )
        meta = metrics.build_provenance_metadata("s", "fake", seed=9, extra={"tag": "t"})
        assert meta["git_commit"] == "unknown"
        assert meta["libraries"]["torch"] == "not-installed"
        assert meta["tag"] == "t"
