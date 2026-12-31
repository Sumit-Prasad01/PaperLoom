"""Answer quality runner (PDF-only): real retrieved context vs oracle, abstention, and GraphRAG."""

from __future__ import annotations

import json
import math
import re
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
    paired_bootstrap_delta,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
    token_f1,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import DENSE_FETCH_K, FINAL_TOP_K
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.rag.qa import (
    ABSTENTION_MESSAGE,
    _build_prompt,
    assemble_budgeted_context,
)
from src.research_intelligence_system.rag.reranker import get_reranker
from src.research_intelligence_system.rag.retriever import _BM25Index, _rrf_fuse
from src.research_intelligence_system.rag.router import route_query
from src.research_intelligence_system.rag.vector_store import active_embedding_dim
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import begin_stage_usage, end_stage_usage
from tests.fakes import FakeCrossEncoder, FakeEmbeddings, FakeLLM

logger = get_logger(__name__)

JUDGE_PROMPT_VERSION = "qa-judge-v3"

_JUDGE_PROMPT = """You are a strict RAG evaluator. Score the answer from 0.0 to 1.0 on four criteria.
Return ONLY valid JSON with keys: faithfulness, answer_relevance, context_precision, context_recall.

Question: {question}
Reference Answer: {reference}
Retrieved Context: {context}
Generated Answer: {answer}
"""

_ABSTENTION_PATTERNS = (
    "do not have enough",
    "not enough grounded evidence",
    "insufficient evidence",
    "not mentioned in the provided",
    "cannot be determined from",
    "not stated in the",
    "no information in the provided",
)


def _is_abstention(text: str) -> bool:
    low = (text or "").strip().lower()
    if not low:
        return True
    if ABSTENTION_MESSAGE.lower()[:32] in low:
        return True
    return any(p in low for p in _ABSTENTION_PATTERNS)


def _parse_judge_json(raw: str) -> tuple[dict[str, float], bool]:
    zero = {
        "faithfulness": 0.0,
        "answer_relevance": 0.0,
        "context_precision": 0.0,
        "context_recall": 0.0,
    }
    m = re.search(r"\{.*\}", raw or "", re.S)
    if not m:
        return zero, False
    try:
        data = json.loads(m.group())
        if not isinstance(data, dict):
            return zero, False
        scores = {
            k: max(0.0, min(1.0, float(data.get(k, 0.0))))
            for k in ("faithfulness", "answer_relevance", "context_precision", "context_recall")
        }
        return scores, True
    except (ValueError, TypeError) as exc:
        logger.warning(f"[ANSWER EVAL] malformed judge JSON: {exc}")
        return zero, False


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "what",
        "which",
        "how",
        "was",
        "were",
        "are",
        "did",
        "does",
        "use",
        "used",
        "using",
        "many",
        "much",
        "during",
        "after",
        "before",
        "into",
        "over",
        "than",
        "vs",
        "versus",
        "about",
        "compare",
        "between",
        "main",
        "key",
        "all",
        "these",
        "their",
        "its",
        "model",
        "models",
        "paper",
        "papers",
        "achieve",
        "achieved",
        "exact",
        "total",
    }
)


def _overlap_score(a: str, b: str, *, strip_stopwords: bool = False) -> float:
    ta = set(re.findall(r"[a-z0-9]{2,}", (a or "").lower()))
    tb = set(re.findall(r"[a-z0-9]{2,}", (b or "").lower()))
    if strip_stopwords:
        ta = {w for w in ta if w not in _STOPWORDS}
        tb = {w for w in tb if w not in _STOPWORDS}
    if not ta or not tb:
        return 0.0
    return round(min(1.0, len(ta & tb) / max(1, len(ta))), 4)


def _get_retrieval_stack(mode: str):
    if mode == "fake":
        return FakeEmbeddings(dim=active_embedding_dim()), FakeCrossEncoder()
    from src.research_intelligence_system.rag.vector_store import _store

    reranker = get_reranker()
    if reranker is None:
        raise RuntimeError(f"Reranker unavailable: {settings.RERANKER_MODEL_NAME}")
    return _store.embeddings, reranker


async def run_answer_eval(
    mode: str = "fake",
    limit: int | None = None,
    llm_id: str | None = None,
    judge_model: str | None = None,
    seed: int = 42,
    split: str = "all",
    context_mode: str = "retrieved",
    n_resamples: int = 1000,
) -> dict[str, Any]:
    if context_mode not in ("retrieved", "oracle"):
        raise ValueError(f"Unsupported context_mode: {context_mode!r} (expected retrieved|oracle)")

    all_papers = load_jsonl("papers.jsonl")
    papers = {p["paper_id"]: p for p in all_papers}
    questions = load_jsonl("qa_benchmark.jsonl", limit=limit, split=split)
    model = llm_id or settings.OLLAMA_MODEL
    judge = judge_model or settings.OLLAMA_MODEL
    reset_pytorch_peak_vram()

    # Build real retrieval index for `context_mode="retrieved"`.
    docs: list[Document] = []
    doc_vecs: list[list[float]] = []
    bm25_idx: _BM25Index | None = None
    embedder: Any = None
    reranker: Any = None
    if context_mode == "retrieved":
        embedder, reranker = _get_retrieval_stack(mode)
        for p in all_papers:
            for ch in p["chunks"]:
                docs.append(
                    Document(
                        page_content=ch["text"],
                        metadata={
                            "chunk_id": ch["chunk_id"],
                            "paper_id": p["paper_id"],
                            "page": ch["page"],
                            "section": ch["section"],
                            "title": p["title"],
                        },
                    )
                )
        doc_vecs = embedder.embed_documents([d.page_content for d in docs])
        bm25_idx = _BM25Index(docs)

    if mode == "fake":

        def _fake_handler(prompt: str) -> str:
            if "strict rag evaluator" in prompt.lower():
                ans_m = re.search(r"Generated Answer:\s*(.*)", prompt, re.S)
                ref_m = re.search(r"Reference Answer:\s*(.*?)\nRetrieved Context:", prompt, re.S)
                ctx_m = re.search(r"Retrieved Context:\s*(.*?)\nGenerated Answer:", prompt, re.S)
                ans = ans_m.group(1).strip() if ans_m else ""
                ref = ref_m.group(1).strip() if ref_m else ""
                ctx = ctx_m.group(1).strip() if ctx_m else ""
                # Honest overlap-based deterministic proxy (no artificial `"paper:"` boost!).
                if ref.lower() == "unanswerable":
                    abstained = _is_abstention(ans)
                    val = 1.0 if abstained else 0.0
                    return json.dumps(
                        {
                            "faithfulness": val,
                            "answer_relevance": val,
                            "context_precision": 1.0,
                            "context_recall": 1.0,
                        }
                    )
                return json.dumps(
                    {
                        "faithfulness": max(0.5, _overlap_score(ans, ctx)),
                        "answer_relevance": max(0.4, _overlap_score(ref, ans)),
                        "context_precision": max(0.4, _overlap_score(ref, ctx)),
                        "context_recall": max(0.4, _overlap_score(ref, ctx)),
                    }
                )
            q_m = re.search(
                r"<untrusted_user_question[^>]*>\s*(.*?)\s*</untrusted_user_question>",
                prompt,
                re.S,
            )
            m = re.search(r"Retrieved Chunks\n(.*?)\n</untrusted_retrieved_chunks>", prompt, re.S)
            full_chunks_txt = m.group(1).strip() if m else ""
            lines = full_chunks_txt.splitlines()
            first = lines[0] if lines else ""
            top_txt = "\n".join(lines[:3])
            if q_m and _overlap_score(q_m.group(1), top_txt, strip_stopwords=True) < 0.33:
                return ABSTENTION_MESSAGE
            return (
                f"1. **Finding**: {first}\n\n**Summary:** {first}" if first else ABSTENTION_MESSAGE
            )

        fake = FakeLLM(handler=_fake_handler)

        async def _call_llm(prompt: str, target_model: str) -> str:
            _ = target_model
            return fake.invoke(prompt).content

        ans_name = judge_name = "FakeLLM(deterministic)"
    else:

        async def _call_llm(prompt: str, target_model: str) -> str:
            msg: ChatMessage = await ollama_client.chat(prompt, model=target_model, temperature=0.0)
            return msg.content

        ans_name, judge_name = model, judge

    configs = (
        ("rag_only", False, False),
        ("rag_plus_paper_context", True, False),
        ("graphrag_budgeted", True, True),
    )
    results: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    by_query_type: dict[str, dict[str, list[float]]] = {}
    per_item: list[dict[str, Any]] = []
    raw_f1_by_cfg: dict[str, list[float]] = {}
    raw_faith_by_cfg: dict[str, list[float]] = {}
    raw_groups_by_cfg: dict[str, list[str]] = {}
    rows = []

    for label, with_paper_ctx, with_graphrag in configs:
        faiths: list[float] = []
        rels: list[float] = []
        precs: list[float] = []
        recs: list[float] = []
        f1s: list[float] = []
        latencies: list[float] = []
        tokens_list: list[float] = []
        groups: list[str] = []
        unans_total = 0
        unans_abstained = 0
        ans_total = 0
        ans_abstained = 0
        parse_errors = 0

        for q in questions:
            qid = str(q["question_id"])
            pid = str(q["paper_id"])
            paper = papers[pid]
            is_unans = bool(q.get("unanswerable"))
            gold_type = str(q.get("query_type") or "factual")
            # PREDICTED route only (no gold-label leakage).
            pred_type = route_query(q["question"]).query_type
            rel_chunks = set(q.get("relevant_chunk_ids") or [])
            ret_ids: list[str] = []

            if context_mode == "oracle" and not is_unans:
                rag_ctx = "### Retrieved Chunks\n[1] " + q["supporting_passage"]
                ret_ids = list(rel_chunks)
            elif context_mode == "oracle" and is_unans:
                rag_ctx = "### Retrieved Chunks\n" + "\n".join(
                    f"[{i}] {ch['text']}" for i, ch in enumerate(paper["chunks"][:2], start=1)
                )
                ret_ids = [ch["chunk_id"] for ch in paper["chunks"][:2]]
            else:
                q_vec = embedder.embed_query(q["question"])
                dense_scored = sorted(
                    [(docs[i], _cosine(q_vec, doc_vecs[i])) for i in range(len(docs))],
                    key=lambda x: x[1],
                    reverse=True,
                )[:DENSE_FETCH_K]
                bm25_docs = bm25_idx.search(q["question"], k=DENSE_FETCH_K) if bm25_idx else []
                fused = _rrf_fuse(dense_scored, bm25_docs)
                ce_scores = list(reranker.predict([(q["question"], d.page_content) for d in fused]))
                top_docs = [
                    d
                    for d, _ in sorted(
                        zip(fused, ce_scores, strict=True),
                        key=lambda x: float(x[1]),
                        reverse=True,
                    )
                ][:FINAL_TOP_K]
                ret_ids = [d.metadata["chunk_id"] for d in top_docs]
                rag_ctx = "### Retrieved Chunks\n" + "\n".join(
                    f"[{i}] (p.{d.metadata.get('page', '?')}) {d.page_content}"
                    for i, d in enumerate(top_docs, start=1)
                )

            # Paper metadata context (no reference_summary leakage!).
            entity_names = sorted(
                {
                    str(tr.get(k) or "").strip()
                    for tr in (paper.get("graph_triples") or [])
                    for k in ("subject", "object")
                    if str(tr.get(k) or "").strip()
                }
            )
            paper_ctx = (
                f"Paper: {paper['title']} ({paper['year']})"
                + (f"; Entities: {', '.join(entity_names)}" if entity_names else "")
                if with_paper_ctx
                else ""
            )

            if with_graphrag:
                triples_txt = "\n".join(
                    f"- {tr.get('subject', '')} {str(tr.get('relation', '')).replace('_', ' ').lower()} {tr.get('object', '')}"
                    for tr in (paper.get("graph_triples") or [])[:6]
                )
                buckets = assemble_budgeted_context(
                    query_type=pred_type,
                    chunks_text=rag_ctx,
                    graph_context=triples_txt,
                    paper_context=paper_ctx,
                )
                prompt = _build_prompt(
                    q["question"],
                    buckets["chunks"],
                    buckets["analysis"],
                    graph_context=buckets["graph"],
                    query_type=pred_type,
                )
                full_ctx = f"{buckets['chunks']}\n{buckets['graph']}\n{buckets['analysis']}".strip()
            else:
                prompt = _build_prompt(q["question"], rag_ctx, paper_ctx, query_type=pred_type)
                full_ctx = f"{rag_ctx}\n{paper_ctx}".strip()

            tok_handle = begin_stage_usage()
            t0 = time.perf_counter()
            answer = await _call_llm(prompt, model)
            lat_ms = (time.perf_counter() - t0) * 1000.0
            usage = end_stage_usage(tok_handle)
            toks = float(usage.get("total_tokens") or 0.0)
            abstained = _is_abstention(answer)

            judge_raw = await _call_llm(
                _JUDGE_PROMPT.format(
                    question=q["question"],
                    reference=q["reference_answer"],
                    context=full_ctx,
                    answer=answer,
                ),
                judge,
            )
            scores, parse_ok = _parse_judge_json(judge_raw)
            if not parse_ok:
                parse_errors += 1

            tf1 = (
                (1.0 if abstained else 0.0) if is_unans else token_f1(answer, q["reference_answer"])
            )
            if is_unans:
                unans_total += 1
                if abstained:
                    unans_abstained += 1
            else:
                ans_total += 1
                if abstained:
                    ans_abstained += 1
                faiths.append(scores["faithfulness"])
                rels.append(scores["answer_relevance"])
                precs.append(scores["context_precision"])
                recs.append(scores["context_recall"])
                f1s.append(tf1)
                groups.append(pid)
                by_query_type.setdefault(gold_type, {}).setdefault(label, []).append(tf1)

            latencies.append(lat_ms)
            tokens_list.append(toks)
            per_item.append(
                {
                    "item_id": qid,
                    "question_id": qid,
                    "paper_id": pid,
                    "config": label,
                    "question": q["question"],
                    "unanswerable": is_unans,
                    "abstained": abstained,
                    "gold_query_type": gold_type,
                    "predicted_query_type": pred_type,
                    "relevant_chunk_ids": sorted(rel_chunks),
                    "top_k_chunk_ids": ret_ids,
                    "judge_parse_ok": parse_ok,
                    "answer_excerpt": (answer or "")[:240],
                    "scores": {
                        "faithfulness": scores["faithfulness"],
                        "answer_relevance": scores["answer_relevance"],
                        "context_precision": scores["context_precision"],
                        "context_recall": scores["context_recall"],
                        "token_f1": round(tf1, 4),
                        "latency_ms": round(lat_ms, 2),
                        "tokens": toks,
                    },
                }
            )

        faith_ci = cluster_bootstrap_ci(faiths, groups, n_resamples=n_resamples, seed=seed)
        rel_ci = cluster_bootstrap_ci(rels, groups, n_resamples=n_resamples, seed=seed)
        prec_ci = cluster_bootstrap_ci(precs, groups, n_resamples=n_resamples, seed=seed)
        rec_ci = cluster_bootstrap_ci(recs, groups, n_resamples=n_resamples, seed=seed)
        f1_ci = cluster_bootstrap_ci(f1s, groups, n_resamples=n_resamples, seed=seed)
        abstain_unans = (unans_abstained / unans_total) if unans_total else 0.0
        over_abstain = (ans_abstained / ans_total) if ans_total else 0.0
        lat_mean = mean(latencies)
        tok_mean = mean(tokens_list)

        raw_f1_by_cfg[label] = f1s
        raw_faith_by_cfg[label] = faiths
        raw_groups_by_cfg[label] = groups

        agg = {
            "faithfulness": faith_ci["mean"],
            "answer_relevance": rel_ci["mean"],
            "context_precision": prec_ci["mean"],
            "context_recall": rec_ci["mean"],
            "token_f1": f1_ci["mean"],
            "abstention_rate_unanswerable": round(abstain_unans, 4),
            "over_abstention_rate": round(over_abstain, 4),
            "judge_parse_errors": float(parse_errors),
            "avg_tokens": tok_mean,
            "latency_ms": lat_mean,
        }
        results[label] = agg
        cis[label] = {
            "faithfulness": faith_ci,
            "answer_relevance": rel_ci,
            "context_precision": prec_ci,
            "context_recall": rec_ci,
            "token_f1": f1_ci,
        }
        rows.append(
            [
                label,
                format_ci(faith_ci["mean"], faith_ci["ci_low"], faith_ci["ci_high"]),
                f"{rel_ci['mean']:.3f}",
                format_ci(f1_ci["mean"], f1_ci["ci_low"], f1_ci["ci_high"]),
                f"{abstain_unans:.2f}/{over_abstain:.2f}",
                f"{tok_mean:.1f}",
                f"{lat_mean:.1f}",
            ]
        )

    paired_vs_rag: dict[str, dict[str, Any]] = {}
    for label in ("rag_plus_paper_context", "graphrag_budgeted"):
        paired_vs_rag[label] = {
            "token_f1": paired_bootstrap_delta(
                raw_f1_by_cfg["rag_only"],
                raw_f1_by_cfg[label],
                groups=raw_groups_by_cfg["rag_only"],
                n_resamples=n_resamples,
                seed=seed,
            ),
            "faithfulness": paired_bootstrap_delta(
                raw_faith_by_cfg["rag_only"],
                raw_faith_by_cfg[label],
                groups=raw_groups_by_cfg["rag_only"],
                n_resamples=n_resamples,
                seed=seed,
            ),
        }

    vram_mb = sample_gpu_vram_mb()
    table_md = format_markdown_table(
        [
            "Config",
            "Faithfulness (95% CI)",
            "Relevance",
            "Token F1 (95% CI)",
            "Abstain/OverAbst",
            "Avg Tokens",
            "Latency (ms)",
        ],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="answer",
            mode=mode,
            seed=seed,
            split=split,
            extra={
                "answer_model": ans_name,
                "judge_model": judge_name,
                "judge_unvalidated": ans_name == judge_name,
                "judge_prompt_version": JUDGE_PROMPT_VERSION,
                "context_mode": context_mode,
                "temperature": 0.0,
                "query_count": len(questions),
                "unanswerable_count": sum(1 for q in questions if q.get("unanswerable")),
                "paper_count": len({q["paper_id"] for q in questions}),
                "bootstrap_resamples": n_resamples,
                "vram_mb": vram_mb,
            },
        ),
        "metrics": results,
        "confidence_intervals": cis,
        "paired_vs_rag_only": paired_vs_rag,
        "by_query_type_f1": {
            qt: {cfg: round(mean(vals), 4) for cfg, vals in cmap.items()}
            for qt, cmap in by_query_type.items()
        },
        "per_item": per_item,
        "markdown": table_md,
    }
