"""Cost and stage-latency runner benchmarking `pipeline.stages` end-to-end."""

from __future__ import annotations

import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    format_markdown_table,
    mean,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import (
    ExtractedEntities,
    GapInterpretationOutput,
    KnowledgeTriple,
    ResearchGapItem,
    SummaryPatchOutput,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from src.research_intelligence_system.utils.observability import begin_stage_usage, end_stage_usage
from tests.fakes import FakeCrossEncoder


async def run_cost_eval(
    mode: str = "fake",
    limit: int | None = 2,
    llm_id: str | None = None,
    seed: int = 42,
    split: str = "all",
    n_resamples: int = 1000,
) -> dict[str, Any]:
    papers = load_jsonl("papers.jsonl", limit=limit or 2, split=split)
    model = llm_id or settings.OLLAMA_MODEL
    stage_records: list[dict[str, Any]] = []
    reset_pytorch_peak_vram()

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
            if schema is SummaryPatchOutput:
                return SummaryPatchOutput(patches=[], missing_additions=[]), {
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
        ollama_client.chat = _fake_chat  # type: ignore[assignment,method-assign]
        ollama_client.structured_chat = _fake_struct  # type: ignore[assignment,method-assign]
        verifier.score_pairs = lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]  # type: ignore[assignment]

    async def _timed(paper_id: str, name: str, coro):
        tok = begin_stage_usage()
        t0 = time.perf_counter()
        res = await coro
        dur_ms = (time.perf_counter() - t0) * 1000.0
        usage = end_stage_usage(tok)
        toks = float(usage.get("total_tokens") or 0)
        stage_records.append(
            {
                "item_id": f"{paper_id}:{name}",
                "paper_id": paper_id,
                "config": name,
                "stage": name,
                "duration_ms": dur_ms,
                "total_tokens": toks,
                "scores": {"duration_ms": round(dur_ms, 2), "total_tokens": toks},
            }
        )
        return res

    try:
        for p in papers:
            pid = str(p["paper_id"])
            sections = {ch["section"]: ch["text"] for ch in p["chunks"]}
            chunks = [{"text": ch["text"], "page": ch.get("page", 1)} for ch in p["chunks"]]
            entities = await _timed(
                pid, "entity_extraction", stages.extract_entities(sections, model=model)
            )
            sums = await _timed(
                pid, "summarization", stages.summarize_paper(sections, entities, model=model)
            )
            await _timed(
                pid,
                "critic_and_verify",
                stages.critique_and_refine(sums["comprehensive"], entities, chunks, model=model),
            )
            triples = await _timed(
                pid, "triple_extraction", stages.extract_triples(sections, entities, model=model)
            )
            await _timed(pid, "triple_filter", _wrap_sync(verifier.filter_triples, triples, chunks))
            await _timed(
                pid,
                "gap_detection",
                stages.detect_paper_gaps("eval", entities, neo4j=None, model=model),
            )
    finally:
        ollama_client.chat = orig_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    grouped: dict[str, dict[str, list[Any]]] = {}
    for rec in stage_records:
        st = rec["stage"]
        grouped.setdefault(st, {"duration_ms": [], "total_tokens": [], "groups": []})
        grouped[st]["duration_ms"].append(rec["duration_ms"])
        grouped[st]["total_tokens"].append(rec["total_tokens"])
        grouped[st]["groups"].append(rec["paper_id"])

    agg: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    rows = []
    for stage_name, vals in grouped.items():
        d_ci = cluster_bootstrap_ci(
            vals["duration_ms"], vals["groups"], n_resamples=n_resamples, seed=seed
        )
        toks = mean(vals["total_tokens"])
        agg[stage_name] = {"avg_duration_ms": d_ci["mean"], "avg_tokens": toks}
        cis[stage_name] = {"duration_ms": d_ci}
        rows.append(
            [
                stage_name,
                format_ci(d_ci["mean"], d_ci["ci_low"], d_ci["ci_high"], digits=1),
                f"{toks:.1f}",
            ]
        )

    vram_mb = sample_gpu_vram_mb()
    return {
        "metadata": build_provenance_metadata(
            suite="cost",
            mode=mode,
            seed=seed,
            split=split,
            extra={
                "llm_id": model,
                "paper_count": len(papers),
                "bootstrap_resamples": n_resamples,
                "gap_neo4j_enabled": False,
                "vram_mb": vram_mb,
            },
        ),
        "metrics": agg,
        "confidence_intervals": cis,
        "per_item": stage_records,
        "markdown": format_markdown_table(
            ["Stage", "Avg Duration ms (95% CI)", "Avg Ollama Tokens"], rows
        ),
    }


async def _wrap_sync(fn, *args):
    return fn(*args)
