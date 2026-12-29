"""Cost and stage-latency runner benchmarking `pipeline.stages` end-to-end."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

from evaluation.datasets import load_jsonl
from evaluation.metrics import build_provenance_metadata, format_markdown_table, mean
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import (
    CriticEvaluation,
    ExtractedEntities,
    GapInterpretationOutput,
    KnowledgeTriple,
    ResearchGapItem,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from src.research_intelligence_system.utils.observability import begin_stage_usage, end_stage_usage
from tests.fakes import FakeCrossEncoder


async def run_cost_eval(
    mode: str = "fake",
    limit: Optional[int] = 2,
    llm_id: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    papers = load_jsonl("papers.jsonl", limit=limit or 2)
    model = llm_id or settings.OLLAMA_MODEL
    stage_records: List[Dict[str, Any]] = []

    orig_chat = ollama_client.chat
    orig_struct = ollama_client.structured_chat
    orig_score_pairs = verifier.score_pairs

    if mode == "fake":

        async def _fake_chat(prompt: str, **_kw: Any) -> ChatMessage:
            return ChatMessage(
                content="Transformer uses multi-head self-attention and achieves strong results.",
                usage_metadata={"input_tokens": 200, "output_tokens": 80, "total_tokens": 280},
            )

        async def _fake_struct(prompt: str, schema: Any, **_kw: Any):
            if schema is ExtractedEntities:
                return ExtractedEntities(
                    models=["Transformer"], datasets=["WMT14"], metrics=["BLEU"]
                ), {"attempts": 1, "repaired": False}
            if schema is CriticEvaluation:
                return CriticEvaluation(quality_score=8.0, is_complete=True), {
                    "attempts": 1,
                    "repaired": False,
                }
            if schema is TripleListOutput:
                return TripleListOutput(
                    triples=[
                        KnowledgeTriple(
                            subject="Transformer",
                            relation="EVALUATED_ON",
                            object="WMT14",
                            confidence=0.9,
                        )
                    ]
                ), {"attempts": 1, "repaired": False}
            if schema is GapInterpretationOutput:
                return GapInterpretationOutput(
                    research_gaps=[
                        ResearchGapItem(gap="Low-resource evaluation", novelty_score=7.5)
                    ],
                    overall_novelty_score=7.5,
                ), {"attempts": 1, "repaired": False}
            raise ValueError(f"Unexpected schema {schema}")

        fake_ce = FakeCrossEncoder()
        ollama_client.chat = _fake_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = _fake_struct  # type: ignore[method-assign]
        verifier.score_pairs = lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]  # type: ignore[assignment]

    async def _timed(name: str, coro):
        tok = begin_stage_usage()
        t0 = time.perf_counter()
        res = await coro
        dur_ms = (time.perf_counter() - t0) * 1000.0
        usage = end_stage_usage(tok)
        stage_records.append(
            {
                "stage": name,
                "duration_ms": dur_ms,
                "total_tokens": float(usage.get("total_tokens") or 0),
            }
        )
        return res

    try:
        for p in papers:
            sections = {ch["section"]: ch["text"] for ch in p["chunks"]}
            chunks = [{"text": ch["text"], "page": ch.get("page", 1)} for ch in p["chunks"]]
            entities = await _timed(
                "entity_extraction", stages.extract_entities(sections, model=model)
            )
            sums = await _timed(
                "summarization", stages.summarize_paper(sections, entities, model=model)
            )
            await _timed(
                "critic_and_verify",
                stages.critique_and_refine(sums["comprehensive"], entities, chunks, model=model),
            )
            triples = await _timed(
                "triple_extraction", stages.extract_triples(sections, entities, model=model)
            )
            await _timed("triple_filter", _wrap_sync(verifier.filter_triples, triples, chunks))
            await _timed(
                "gap_detection", stages.detect_paper_gaps("eval", entities, neo4j=None, model=model)
            )
    finally:
        ollama_client.chat = orig_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    grouped: Dict[str, Dict[str, List[float]]] = {}
    for rec in stage_records:
        st = rec["stage"]
        grouped.setdefault(st, {"duration_ms": [], "total_tokens": []})
        grouped[st]["duration_ms"].append(rec["duration_ms"])
        grouped[st]["total_tokens"].append(rec["total_tokens"])

    agg: Dict[str, Dict[str, float]] = {}
    rows = []
    for stage_name, vals in grouped.items():
        d_ms = mean(vals["duration_ms"])
        toks = mean(vals["total_tokens"])
        agg[stage_name] = {"avg_duration_ms": d_ms, "avg_tokens": toks}
        rows.append([stage_name, f"{d_ms:.2f}", f"{toks:.1f}"])

    return {
        "metadata": build_provenance_metadata(
            suite="cost",
            mode=mode,
            seed=seed,
            extra={"llm_id": model, "paper_count": len(papers)},
        ),
        "metrics": agg,
        "markdown": format_markdown_table(
            ["Stage", "Avg Duration (ms)", "Avg Ollama Tokens"], rows
        ),
    }


async def _wrap_sync(fn, *args):
    return fn(*args)
