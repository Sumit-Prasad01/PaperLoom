"""Summarization & critic ablation runner using local Ollama `qwen3.5:4b` (no BART/OpenRouter)."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.datasets.corpus_loader import load_corpus_papers
from evaluation.metrics import (
    build_provenance_metadata,
    format_markdown_table,
    mean,
    rouge_l,
    rouge_n,
    semantic_similarity,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import CriticEvaluation
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from src.research_intelligence_system.rag.vector_store import (
    active_embedding_dim,
    active_embedding_model,
)
from tests.fakes import FakeCrossEncoder, FakeEmbeddings


def _load_eval_items(
    source: str = "gold",
    limit: Optional[int] = None,
    exclude_abstract: bool = False,
) -> List[Dict[str, Any]]:
    if source == "corpus":
        return load_corpus_papers(
            limit=limit, max_pages=12, exclude_abstract_from_body=exclude_abstract
        )
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    refs = load_jsonl("summaries_gold.jsonl", limit=limit)
    items: List[Dict[str, Any]] = []
    for row in refs:
        pid = row["paper_id"]
        paper = papers[pid]
        sections = {ch["section"]: ch["text"] for ch in paper["chunks"]}
        if exclude_abstract:
            sections = {k: v for k, v in sections.items() if k != "abstract"} or sections
        items.append(
            {
                "paper_id": pid,
                "title": paper["title"],
                "sections": sections,
                "reference_summary": row["reference_summary"],
                "chunks": [
                    {"text": ch["text"], "page": ch.get("page", 1)} for ch in paper["chunks"]
                ],
            }
        )
    return items


async def run_summary_eval(
    mode: str = "fake",
    limit: Optional[int] = None,
    llm_id: Optional[str] = None,
    seed: int = 42,
    source: str = "gold",
    exclude_abstract: bool = False,
) -> Dict[str, Any]:
    items = _load_eval_items(source=source, limit=limit, exclude_abstract=exclude_abstract)
    model = llm_id or settings.OLLAMA_MODEL

    orig_chat = ollama_client.chat
    orig_struct = ollama_client.structured_chat
    orig_score_pairs = verifier.score_pairs

    if mode == "fake":
        emb = FakeEmbeddings(dim=active_embedding_dim())
        fake_ce = FakeCrossEncoder()

        async def _fake_chat(prompt: str, **_kw: Any) -> ChatMessage:
            for p in items:
                if p["title"].split(":")[0].lower() in str(prompt).lower():
                    return ChatMessage(content=" ".join(list(p["sections"].values())[:2])[:600])
            return ChatMessage(
                content="The model uses self-attention and achieves strong benchmark results."
            )

        async def _fake_struct(prompt: str, schema: Any, **_kw: Any):
            if schema is CriticEvaluation:
                return CriticEvaluation(
                    quality_score=6.5,
                    is_complete=False,
                    missing_entities=["benchmark metrics"],
                    feedback="Include key quantitative metrics.",
                ), {"attempts": 1, "repaired": False}
            raise ValueError(f"Unexpected schema: {schema}")

        ollama_client.chat = _fake_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = _fake_struct  # type: ignore[method-assign]
        verifier.score_pairs = lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]  # type: ignore[assignment]
        embed_label = f"FakeEmbeddings({active_embedding_dim()}d)"
    else:
        from src.research_intelligence_system.rag.vector_store import _store

        emb = _store.embeddings
        embed_label = active_embedding_model()

    configs = ("ollama_draft", "ollama_plus_critic")
    buckets: Dict[str, Dict[str, List[float]]] = {
        c: {"r1": [], "r2": [], "rl": [], "sim": [], "faith": [], "lat": []} for c in configs
    }

    try:
        for item in items:
            ref_sum = item["reference_summary"]
            ref_vec = emb.embed_query(ref_sum)
            sections: Dict[str, str] = item["sections"]
            chunks = [
                c if isinstance(c, dict) else {"text": str(c), "page": 1} for c in item["chunks"]
            ]
            entities = {
                "models": [item["title"].split(":")[0]],
                "datasets": [],
                "metrics": [],
                "methods": [],
            }

            t0 = time.perf_counter()
            sums = await stages.summarize_paper(sections, entities, model=model)
            draft_text = sums["comprehensive"]
            t_draft = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            crit_out = await stages.critique_and_refine(draft_text, entities, chunks, model=model)
            refined_text = crit_out["refined_summary"]
            t_crit = t_draft + (time.perf_counter() - t1) * 1000.0

            for cfg, cand, lat in (
                ("ollama_draft", draft_text, t_draft),
                ("ollama_plus_critic", refined_text, t_crit),
            ):
                ver = verifier.verify_summary(cand, chunks)
                cand_vec = emb.embed_query(cand)
                buckets[cfg]["r1"].append(rouge_n(cand, ref_sum, n=1))
                buckets[cfg]["r2"].append(rouge_n(cand, ref_sum, n=2))
                buckets[cfg]["rl"].append(rouge_l(cand, ref_sum))
                buckets[cfg]["sim"].append(semantic_similarity(cand_vec, ref_vec))
                buckets[cfg]["faith"].append(float(ver["faithfulness_score"]))
                buckets[cfg]["lat"].append(lat)
    finally:
        ollama_client.chat = orig_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    aggregates: Dict[str, Dict[str, float]] = {}
    rows = []
    for cfg in configs:
        agg = {
            "rouge_1": mean(buckets[cfg]["r1"]),
            "rouge_2": mean(buckets[cfg]["r2"]),
            "rouge_l": mean(buckets[cfg]["rl"]),
            "semantic_sim": mean(buckets[cfg]["sim"]),
            "faithfulness": mean(buckets[cfg]["faith"]),
            "latency_ms": mean(buckets[cfg]["lat"]),
        }
        aggregates[cfg] = agg
        rows.append(
            [
                cfg,
                f"{agg['rouge_1']:.3f}",
                f"{agg['rouge_2']:.3f}",
                f"{agg['rouge_l']:.3f}",
                f"{agg['semantic_sim']:.3f}",
                f"{agg['faithfulness']:.3f}",
                f"{agg['latency_ms']:.1f}",
            ]
        )

    return {
        "metadata": build_provenance_metadata(
            suite="summary",
            mode=mode,
            seed=seed,
            extra={
                "llm_id": model,
                "embedder": embed_label,
                "source": source,
                "exclude_abstract": exclude_abstract,
                "paper_count": len(items),
            },
        ),
        "metrics": aggregates,
        "markdown": format_markdown_table(
            [
                "Config",
                "ROUGE-1",
                "ROUGE-2",
                "ROUGE-L",
                "Semantic Sim",
                "Faithfulness",
                "Latency (ms)",
            ],
            rows,
        ),
    }
