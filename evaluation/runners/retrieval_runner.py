"""Retrieval ablation runner comparing dense, BM25, hybrid RRF, rerank, and GraphRAG PPR."""

from __future__ import annotations

import asyncio
import math
import time
from typing import Any

from langchain_core.documents import Document

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    format_markdown_table,
    mean,
    mrr,
    ndcg_at_k,
    paired_bootstrap_delta,
    recall_at_k,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import DENSE_FETCH_K, FINAL_TOP_K
from src.research_intelligence_system.knowledge_graph.graphrag import (
    detect_communities,
    personalized_pagerank_triples,
)
from src.research_intelligence_system.rag.reranker import get_reranker
from src.research_intelligence_system.rag.retriever import _BM25Index, _rrf_fuse
from src.research_intelligence_system.rag.router import route_query
from src.research_intelligence_system.rag.vector_store import (
    active_embedding_dim,
    active_embedding_model,
)
from tests.fakes import FakeCrossEncoder, FakeEmbeddings


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def _get_embedder(mode: str):
    if mode == "fake":
        dim = active_embedding_dim()
        return FakeEmbeddings(dim=dim), f"FakeEmbeddings({dim}d)"
    from src.research_intelligence_system.rag.vector_store import _store

    return _store.embeddings, active_embedding_model()


def _get_reranker(mode: str, reranker_override: Any | None = None):
    if reranker_override is not None:
        return reranker_override, getattr(
            reranker_override, "name", type(reranker_override).__name__
        )
    if mode == "fake":
        return FakeCrossEncoder(), "FakeCrossEncoder(overlap)"
    reranker = get_reranker()
    if reranker is None:
        raise RuntimeError(f"Reranker unavailable: {settings.RERANKER_MODEL_NAME}")
    return reranker, settings.RERANKER_MODEL_NAME


def _load_distractor_docs(limit: int = 12) -> list[Document]:
    from evaluation.datasets.corpus_loader import load_corpus_papers

    docs: list[Document] = []
    for paper in load_corpus_papers(limit=limit, max_pages=6, exclude_abstract_from_body=False):
        pid = str(paper["paper_id"])
        for idx, ch in enumerate(paper.get("chunks") or []):
            docs.append(
                Document(
                    page_content=ch["text"],
                    metadata={
                        "chunk_id": f"corpus:{pid}:c{idx}",
                        "paper_id": f"corpus:{pid}",
                        "page": 1,
                        "section": ch.get("section", "body"),
                        "title": paper.get("title", pid),
                        "is_distractor": True,
                    },
                )
            )
    return docs


async def run_retrieval_eval(
    mode: str = "fake",
    limit: int | None = None,
    top_k: int = FINAL_TOP_K,
    seed: int = 42,
    split: str = "all",
    distractor_corpus: bool = False,
    distractor_limit: int = 12,
    n_resamples: int = 1000,
    reranker_override: Any | None = None,
) -> dict[str, Any]:
    # Always index the full 16-paper pool so dev queries retrieve against all-paper distractors.
    papers = load_jsonl("papers.jsonl")
    all_questions = load_jsonl("qa_benchmark.jsonl", limit=limit, split=split)
    answerable = [q for q in all_questions if not q.get("unanswerable")]
    unanswerable_count = len(all_questions) - len(answerable)

    embedder, embedder_name = _get_embedder(mode)
    reranker, reranker_name = _get_reranker(mode, reranker_override=reranker_override)
    reset_pytorch_peak_vram()

    docs: list[Document] = []
    all_triples: list[dict[str, Any]] = []
    graph_triples_by_paper: dict[str, list[dict[str, str]]] = {}
    for p in papers:
        pid = p["paper_id"]
        p_triples = p.get("graph_triples", [])
        graph_triples_by_paper[pid] = p_triples
        for tr in p_triples:
            all_triples.append({**tr, "paper_id": pid})
        for ch in p["chunks"]:
            docs.append(
                Document(
                    page_content=ch["text"],
                    metadata={
                        "chunk_id": ch["chunk_id"],
                        "paper_id": pid,
                        "page": ch["page"],
                        "section": ch["section"],
                        "title": p["title"],
                    },
                )
            )

    distractor_count = 0
    if distractor_corpus:
        extra_docs = await asyncio.to_thread(_load_distractor_docs, distractor_limit)
        distractor_count = len(extra_docs)
        docs.extend(extra_docs)

    communities = detect_communities(all_triples, min_size=2, max_communities=8)
    doc_texts = [d.page_content for d in docs]
    doc_vecs = embedder.embed_documents(doc_texts)
    bm25_idx = _BM25Index(docs)

    strategies = (
        "dense",
        "bm25",
        "hybrid_rrf",
        "hybrid_rerank",
        "hybrid_rerank_graph",
        "hybrid_rerank_ppr",
    )
    per_strategy: dict[str, dict[str, list[float]]] = {
        s: {"recall": [], "mrr": [], "ndcg": [], "page_recall": [], "latency_ms": [], "groups": []}  # type: ignore[dict-item]
        for s in strategies
    }
    by_type_mrr: dict[str, dict[str, list[float]]] = {}
    per_item: list[dict[str, Any]] = []

    router_total = 0
    router_ok = 0
    for q in all_questions:
        gold_type = str(q.get("query_type") or "factual")
        pred_type = route_query(q["question"]).query_type
        router_total += 1
        if pred_type == gold_type:
            router_ok += 1
    router_acc = (router_ok / float(router_total)) if router_total > 0 else 0.0

    for q in answerable:
        query = q["question"]
        qid = str(q["question_id"])
        q_pid = str(q["paper_id"])
        gold_type = str(q.get("query_type") or "factual")
        # Use PREDICTED route at eval time (no gold-label leakage!).
        pred_type = route_query(query).query_type
        rel_chunks = set(q["relevant_chunk_ids"])
        rel_pages = {str(pg) for pg in q["relevant_pages"]}
        q_vec = embedder.embed_query(query)
        q_toks = set(query.lower().split())

        t_dense0 = time.perf_counter()
        dense_scored = sorted(
            [(docs[i], _cosine(q_vec, doc_vecs[i])) for i in range(len(docs))],
            key=lambda x: x[1],
            reverse=True,
        )[:DENSE_FETCH_K]
        dense_ms = (time.perf_counter() - t_dense0) * 1000.0

        t_bm250 = time.perf_counter()
        bm25_docs = bm25_idx.search(query, k=DENSE_FETCH_K)
        bm25_ms = (time.perf_counter() - t_bm250) * 1000.0

        t_rrf0 = time.perf_counter()
        fused = _rrf_fuse(dense_scored, bm25_docs)
        rrf_ms = dense_ms + bm25_ms + (time.perf_counter() - t_rrf0) * 1000.0

        t_rerank0 = time.perf_counter()
        if fused:
            ce_scores = list(reranker.predict([(query, d.page_content) for d in fused]))
            reranked = [
                d
                for d, _ in sorted(
                    zip(fused, ce_scores, strict=True),
                    key=lambda x: float(x[1]),
                    reverse=True,
                )
            ]
        else:
            reranked = []
        rerank_ms = rrf_ms + (time.perf_counter() - t_rerank0) * 1000.0

        t_graph0 = time.perf_counter()
        graph_boosted = []
        for rank, d in enumerate(reranked):
            pid = d.metadata["paper_id"]
            triples = graph_triples_by_paper.get(pid, [])
            triple_words = {
                w
                for tr in triples
                for field in ("subject", "relation", "object")
                for w in str(tr.get(field, "")).lower().split()
            }
            boost = 0.25 if (q_toks & triple_words) else 0.0
            graph_boosted.append((d, (len(reranked) - rank) / max(1, len(reranked)) + boost))
        graph_ranked = [d for d, _ in sorted(graph_boosted, key=lambda x: x[1], reverse=True)]
        graph_ms = rerank_ms + (time.perf_counter() - t_graph0) * 1000.0

        t_ppr0 = time.perf_counter()
        ppr_triples = personalized_pagerank_triples(all_triples, list(q_toks), top_k=10)
        ppr_paper_scores: dict[str, float] = {}
        for tr in ppr_triples:
            tpid = str(tr.get("paper_id") or "")
            if tpid:
                ppr_paper_scores[tpid] = max(
                    ppr_paper_scores.get(tpid, 0.0), float(tr.get("ppr_score") or 0.0)
                )
        ppr_boosted = []
        for rank, d in enumerate(reranked):
            pid = d.metadata["paper_id"]
            raw_ppr = ppr_paper_scores.get(pid, 0.0)
            ppr_b = 0.0 if pred_type == "factual" else min(0.05, raw_ppr * 0.08)
            ppr_boosted.append((d, (len(reranked) - rank) / max(1, len(reranked)) + ppr_b))
        ppr_ranked = [d for d, _ in sorted(ppr_boosted, key=lambda x: x[1], reverse=True)]
        ppr_ms = rerank_ms + (time.perf_counter() - t_ppr0) * 1000.0

        runs: list[tuple[str, list[Document], float]] = [
            ("dense", [d for d, _ in dense_scored], dense_ms),
            ("bm25", bm25_docs, bm25_ms),
            ("hybrid_rrf", fused, rrf_ms),
            ("hybrid_rerank", reranked, rerank_ms),
            ("hybrid_rerank_graph", graph_ranked, graph_ms),
            ("hybrid_rerank_ppr", ppr_ranked, ppr_ms),
        ]

        for name, ranked_docs, lat_ms in runs:
            ret_ids = [d.metadata["chunk_id"] for d in ranked_docs]
            ret_pages = [str(d.metadata["page"]) for d in ranked_docs]
            q_rec = recall_at_k(ret_ids, rel_chunks, top_k)
            q_mrr = mrr(ret_ids, rel_chunks)
            q_ndcg = ndcg_at_k(ret_ids, rel_chunks, top_k)
            q_page = recall_at_k(ret_pages, rel_pages, top_k)
            per_strategy[name]["recall"].append(q_rec)
            per_strategy[name]["mrr"].append(q_mrr)
            per_strategy[name]["ndcg"].append(q_ndcg)
            per_strategy[name]["page_recall"].append(q_page)
            per_strategy[name]["latency_ms"].append(lat_ms)
            per_strategy[name]["groups"].append(q_pid)  # type: ignore[arg-type]
            by_type_mrr.setdefault(gold_type, {}).setdefault(name, []).append(q_mrr)
            per_item.append(
                {
                    "item_id": qid,
                    "question_id": qid,
                    "paper_id": q_pid,
                    "strategy": name,
                    "config": name,
                    "question": query,
                    "gold_query_type": gold_type,
                    "predicted_query_type": pred_type,
                    "relevant_chunk_ids": sorted(rel_chunks),
                    "top_k_chunk_ids": ret_ids[:top_k],
                    "scores": {
                        "recall_at_5": round(q_rec, 4),
                        "mrr": round(q_mrr, 4),
                        "ndcg_at_5": round(q_ndcg, 4),
                        "page_recall_at_5": round(q_page, 4),
                        "latency_ms": round(lat_ms, 4),
                    },
                }
            )

    summary_rows = []
    aggregates: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    for name in strategies:
        groups: list[str] = list(per_strategy[name]["groups"])  # type: ignore[arg-type]
        rec_ci = cluster_bootstrap_ci(
            per_strategy[name]["recall"], groups, n_resamples=n_resamples, seed=seed
        )
        mrr_ci = cluster_bootstrap_ci(
            per_strategy[name]["mrr"], groups, n_resamples=n_resamples, seed=seed
        )
        ndcg_ci = cluster_bootstrap_ci(
            per_strategy[name]["ndcg"], groups, n_resamples=n_resamples, seed=seed
        )
        pg_ci = cluster_bootstrap_ci(
            per_strategy[name]["page_recall"], groups, n_resamples=n_resamples, seed=seed
        )
        lat_mean = mean(per_strategy[name]["latency_ms"])
        agg = {
            "recall_at_5": rec_ci["mean"],
            "mrr": mrr_ci["mean"],
            "ndcg_at_5": ndcg_ci["mean"],
            "page_recall_at_5": pg_ci["mean"],
            "latency_ms": lat_mean,
        }
        aggregates[name] = agg
        cis[name] = {
            "recall_at_5": rec_ci,
            "mrr": mrr_ci,
            "ndcg_at_5": ndcg_ci,
            "page_recall_at_5": pg_ci,
        }
        summary_rows.append(
            [
                name,
                format_ci(rec_ci["mean"], rec_ci["ci_low"], rec_ci["ci_high"]),
                format_ci(mrr_ci["mean"], mrr_ci["ci_low"], mrr_ci["ci_high"]),
                format_ci(ndcg_ci["mean"], ndcg_ci["ci_low"], ndcg_ci["ci_high"]),
                f"{pg_ci['mean']:.3f}",
                f"{lat_mean:.2f}",
            ]
        )

    paired_vs_rrf: dict[str, dict[str, Any]] = {}
    base_groups: list[str] = list(per_strategy["hybrid_rrf"]["groups"])  # type: ignore[arg-type]
    for name in strategies:
        if name == "hybrid_rrf":
            continue
        paired_vs_rrf[name] = {
            "mrr": paired_bootstrap_delta(
                per_strategy["hybrid_rrf"]["mrr"],
                per_strategy[name]["mrr"],
                groups=base_groups,
                n_resamples=n_resamples,
                seed=seed,
            ),
            "ndcg_at_5": paired_bootstrap_delta(
                per_strategy["hybrid_rrf"]["ndcg"],
                per_strategy[name]["ndcg"],
                groups=base_groups,
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    vram_mb = sample_gpu_vram_mb()
    table_md = format_markdown_table(
        [
            "Strategy",
            f"Recall@{top_k} (95% CI)",
            "MRR (95% CI)",
            f"nDCG@{top_k} (95% CI)",
            f"PageRecall@{top_k}",
            "Latency (ms)",
        ],
        summary_rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="retrieval",
            mode=mode,
            seed=seed,
            split=split,
            extra={
                "embedder": embedder_name,
                "reranker": reranker_name,
                "top_k": top_k,
                "query_count": len(answerable),
                "unanswerable_count": unanswerable_count,
                "paper_count": len({q["paper_id"] for q in answerable}),
                "corpus_chunks": len(docs),
                "distractor_corpus": distractor_corpus,
                "distractor_chunks": distractor_count,
                "community_count": len(communities),
                "router_accuracy": round(router_acc, 4),
                "bootstrap_resamples": n_resamples,
                "vram_mb": vram_mb,
            },
        ),
        "metrics": aggregates,
        "confidence_intervals": cis,
        "paired_vs_hybrid_rrf": paired_vs_rrf,
        "by_query_type_mrr": {
            qt: {strat: round(mean(vals), 4) for strat, vals in smap.items()}
            for qt, smap in by_type_mrr.items()
        },
        "router_accuracy": round(router_acc, 4),
        "per_item": per_item,
        "markdown": table_md,
    }
