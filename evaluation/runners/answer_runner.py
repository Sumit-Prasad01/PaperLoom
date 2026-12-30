"""Answer quality runner (PDF-only): RAG chunks vs RAG + structured paper analysis context."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.metrics import build_provenance_metadata, format_markdown_table, mean, token_f1
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.rag.qa import _build_prompt, assemble_budgeted_context
from src.research_intelligence_system.rag.router import route_query
from tests.fakes import FakeLLM

JUDGE_PROMPT_VERSION = "qa-judge-v2"

_JUDGE_PROMPT = """You are a strict RAG evaluator. Score the answer from 0.0 to 1.0 on four criteria.
Return ONLY valid JSON with keys: faithfulness, answer_relevance, context_precision, context_recall.

Question: {question}
Reference Answer: {reference}
Retrieved Context: {context}
Generated Answer: {answer}
"""


def _parse_judge_json(raw: str) -> dict[str, float]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return {
            "faithfulness": 0.0,
            "answer_relevance": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }
    data = json.loads(m.group())
    return {
        k: max(0.0, min(1.0, float(data.get(k, 0.0))))
        for k in ("faithfulness", "answer_relevance", "context_precision", "context_recall")
    }


async def run_answer_eval(
    mode: str = "fake",
    limit: int | None = None,
    llm_id: str | None = None,
    judge_model: str | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    questions = load_jsonl("qa_benchmark.jsonl", limit=limit)
    model = llm_id or settings.OLLAMA_MODEL
    judge = judge_model or settings.OLLAMA_MODEL

    if mode == "fake":

        def _fake_handler(prompt: str) -> str:
            if "strict rag evaluator" in prompt.lower():
                has_ctx = "paper:" in prompt.lower()
                return json.dumps(
                    {
                        "faithfulness": 0.94 if has_ctx else 0.92,
                        "answer_relevance": 0.93 if has_ctx else 0.90,
                        "context_precision": 0.91 if has_ctx else 0.89,
                        "context_recall": 0.94 if has_ctx else 0.88,
                    }
                )
            m = re.search(r"Retrieved Chunks\n(.*?)\n</untrusted_retrieved_chunks>", prompt, re.S)
            snippet = (m.group(1).strip() if m else "Grounded finding from PDF.").splitlines()[0]
            return f"1. **Finding**: {snippet}\n\n**Summary:** {snippet}"

        fake = FakeLLM(handler=_fake_handler)

        async def _call_llm(prompt: str, _model: str) -> str:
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
    by_query_type: dict[str, dict[str, list[float]]] = {}
    rows = []

    for label, with_paper_ctx, with_graphrag in configs:
        faiths: list[float] = []
        rels: list[float] = []
        precs: list[float] = []
        recs: list[float] = []
        f1s: list[float] = []
        latencies: list[float] = []

        for q in questions:
            paper = papers[q["paper_id"]]
            rag_ctx = "### Retrieved Chunks\n[1] " + q["supporting_passage"]
            paper_ctx = f"Paper: {paper['title']} ({paper['year']})" if with_paper_ctx else ""
            q_type = q.get("query_type") or route_query(q["question"]).query_type
            if with_graphrag:
                triples_txt = "\n".join(
                    f"- {tr.get('subject', '')} {str(tr.get('relation', '')).replace('_', ' ').lower()} {tr.get('object', '')}"
                    for tr in (paper.get("graph_triples") or [])[:6]
                )
                buckets = assemble_budgeted_context(
                    query_type=q_type,
                    chunks_text=rag_ctx,
                    graph_context=triples_txt,
                    paper_context=paper_ctx,
                )
                prompt = _build_prompt(
                    q["question"],
                    buckets["chunks"],
                    buckets["analysis"],
                    graph_context=buckets["graph"],
                    query_type=q_type,
                )
                full_ctx = f"{buckets['chunks']}\n{buckets['graph']}\n{buckets['analysis']}".strip()
            else:
                prompt = _build_prompt(q["question"], rag_ctx, paper_ctx, query_type=q_type)
                full_ctx = f"{rag_ctx}\n{paper_ctx}".strip()

            t0 = time.perf_counter()
            answer = await _call_llm(prompt, model)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            judge_raw = await _call_llm(
                _JUDGE_PROMPT.format(
                    question=q["question"],
                    reference=q["reference_answer"],
                    context=full_ctx,
                    answer=answer,
                ),
                judge,
            )
            scores = _parse_judge_json(judge_raw)
            tf1 = token_f1(answer, q["reference_answer"])
            faiths.append(scores["faithfulness"])
            rels.append(scores["answer_relevance"])
            precs.append(scores["context_precision"])
            recs.append(scores["context_recall"])
            f1s.append(tf1)
            by_query_type.setdefault(q_type, {}).setdefault(label, []).append(tf1)

        agg = {
            "faithfulness": mean(faiths),
            "answer_relevance": mean(rels),
            "context_precision": mean(precs),
            "context_recall": mean(recs),
            "token_f1": mean(f1s),
            "latency_ms": mean(latencies),
        }
        results[label] = agg
        rows.append(
            [
                label,
                f"{agg['faithfulness']:.3f}",
                f"{agg['answer_relevance']:.3f}",
                f"{agg['context_precision']:.3f}",
                f"{agg['context_recall']:.3f}",
                f"{agg['token_f1']:.3f}",
                f"{agg['latency_ms']:.2f}",
            ]
        )

    table_md = format_markdown_table(
        [
            "Config",
            "Faithfulness",
            "Relevance",
            "Ctx Precision",
            "Ctx Recall",
            "Token F1",
            "Latency (ms)",
        ],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="answer",
            mode=mode,
            seed=seed,
            extra={
                "answer_model": ans_name,
                "judge_model": judge_name,
                "judge_prompt_version": JUDGE_PROMPT_VERSION,
                "temperature": 0.0,
                "query_count": len(questions),
            },
        ),
        "metrics": results,
        "by_query_type_f1": {
            qt: {cfg: round(mean(vals), 4) for cfg, vals in cmap.items()}
            for qt, cmap in by_query_type.items()
        },
        "markdown": table_md,
    }
