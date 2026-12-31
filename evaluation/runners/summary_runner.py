"""Summarization, surgical critic & structured-output ablation runner (local Ollama `qwen3.5:4b`)."""

from __future__ import annotations

import time
from typing import Any

from evaluation.datasets import load_jsonl
from evaluation.datasets.corpus_loader import load_corpus_papers
from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    format_markdown_table,
    mean,
    paired_bootstrap_delta,
    reset_pytorch_peak_vram,
    rouge_l,
    rouge_n,
    sample_gpu_vram_mb,
    semantic_similarity,
)
from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.schemas import (
    ExtractedEntities,
    SummaryPatchOutput,
)
from src.research_intelligence_system.infra.ollama_client import ChatMessage, ollama_client
from src.research_intelligence_system.pipeline import stages
from src.research_intelligence_system.rag import verifier
from src.research_intelligence_system.rag.vector_store import (
    active_embedding_dim,
    active_embedding_model,
)
from src.research_intelligence_system.utils.observability import begin_stage_usage, end_stage_usage
from tests.fakes import FakeCrossEncoder, FakeEmbeddings


def _load_eval_items(
    source: str = "gold",
    limit: int | None = None,
    exclude_abstract: bool = False,
    split: str = "all",
) -> list[dict[str, Any]]:
    if source == "corpus":
        return load_corpus_papers(
            limit=limit, max_pages=12, exclude_abstract_from_body=exclude_abstract
        )
    papers = {p["paper_id"]: p for p in load_jsonl("papers.jsonl")}
    refs = load_jsonl("summaries_gold.jsonl", limit=limit, split=split)
    items: list[dict[str, Any]] = []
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
    limit: int | None = None,
    llm_id: str | None = None,
    seed: int = 42,
    split: str = "all",
    source: str = "gold",
    exclude_abstract: bool | None = None,
    n_resamples: int = 1000,
) -> dict[str, Any]:
    # Prevent reference-summary leakage when evaluating corpus papers against their own abstract.
    effective_exclude = (source == "corpus") if exclude_abstract is None else bool(exclude_abstract)
    items = _load_eval_items(
        source=source, limit=limit, exclude_abstract=effective_exclude, split=split
    )
    model = llm_id or settings.OLLAMA_MODEL

    orig_chat = ollama_client.chat
    orig_struct = ollama_client.structured_chat
    orig_score_pairs = verifier.score_pairs

    schema_stats: dict[str, dict[str, int]] = {
        cls.__name__: {"total": 0, "first_pass_ok": 0, "repaired_ok": 0, "failed": 0}
        for cls in (ExtractedEntities, SummaryPatchOutput)
    }

    emb: Any
    base_struct: Any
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
            if schema is ExtractedEntities:
                return ExtractedEntities(
                    models=["Transformer"],
                    datasets=["WMT14"],
                    metrics=["BLEU"],
                    methods=["self-attention"],
                    tasks=["translation"],
                ), {"attempts": 1, "repaired": False}
            if schema is SummaryPatchOutput:
                return SummaryPatchOutput(patches=[], missing_additions=[]), {
                    "attempts": 1,
                    "repaired": False,
                }
            raise ValueError(f"Unexpected schema: {schema}")

        base_struct = _fake_struct
        ollama_client.chat = _fake_chat  # type: ignore[assignment,method-assign]
        verifier.score_pairs = lambda pairs, **_kw: [float(s) for s in fake_ce.predict(pairs)]  # type: ignore[assignment]
        embed_label = f"FakeEmbeddings({active_embedding_dim()}d)"
    else:
        from src.research_intelligence_system.rag.vector_store import _store

        emb = _store.embeddings
        embed_label = active_embedding_model()
        base_struct = orig_struct

    async def _tracked_struct(prompt: str, schema: Any, **kw: Any):
        sname = getattr(schema, "__name__", str(schema))
        bucket = schema_stats.setdefault(
            sname, {"total": 0, "first_pass_ok": 0, "repaired_ok": 0, "failed": 0}
        )
        bucket["total"] += 1
        try:
            validated, meta = await base_struct(prompt, schema, **kw)
            if meta.get("repaired"):
                bucket["repaired_ok"] += 1
            else:
                bucket["first_pass_ok"] += 1
            return validated, meta
        except Exception:
            bucket["failed"] += 1
            raise

    ollama_client.structured_chat = _tracked_struct  # type: ignore[assignment,method-assign]

    configs = ("ollama_draft", "ollama_plus_critic")
    buckets: dict[str, dict[str, list[float]]] = {
        c: {
            "r1": [],
            "r2": [],
            "rl": [],
            "sim": [],
            "faith": [],
            "lat": [],
            "tokens": [],
            "pt_vram": [],
            "gpu_vram": [],
        }
        for c in configs
    }
    groups: list[str] = []
    per_item: list[dict[str, Any]] = []

    try:
        for item in items:
            pid = str(item["paper_id"])
            ref_sum = item["reference_summary"]
            ref_vec = emb.embed_query(ref_sum)
            sections: dict[str, str] = item["sections"]
            chunks = [
                c if isinstance(c, dict) else {"text": str(c), "page": 1} for c in item["chunks"]
            ]

            try:
                entities = await stages.extract_entities(sections, model=model)
            except ValueError:
                entities = {
                    "models": [item["title"].split(":")[0]],
                    "datasets": [],
                    "metrics": [],
                    "methods": [],
                }

            reset_pytorch_peak_vram()
            tok_draft = begin_stage_usage()
            t0 = time.perf_counter()
            sums = await stages.summarize_paper(sections, entities, model=model)
            draft_text = sums["comprehensive"]
            t_draft = (time.perf_counter() - t0) * 1000.0
            draft_usage = end_stage_usage(tok_draft)
            draft_tokens = float(draft_usage.get("total_tokens") or 0.0)
            draft_vram = sample_gpu_vram_mb()

            reset_pytorch_peak_vram()
            tok_crit = begin_stage_usage()
            t1 = time.perf_counter()
            crit_out = await stages.critique_and_refine(
                draft_text, entities, chunks, model=model, max_attempts=1
            )
            refined_text = crit_out["refined_summary"]
            t_crit = t_draft + (time.perf_counter() - t1) * 1000.0
            crit_usage = end_stage_usage(tok_crit)
            crit_tokens = draft_tokens + float(crit_usage.get("total_tokens") or 0.0)
            crit_vram_now = sample_gpu_vram_mb()
            crit_vram = {
                "pytorch_peak_mb": max(
                    draft_vram["pytorch_peak_mb"], crit_vram_now["pytorch_peak_mb"]
                ),
                "gpu_used_mb": max(draft_vram["gpu_used_mb"], crit_vram_now["gpu_used_mb"]),
            }

            groups.append(pid)
            for cfg, cand, lat, toks, vram in (
                ("ollama_draft", draft_text, t_draft, draft_tokens, draft_vram),
                ("ollama_plus_critic", refined_text, t_crit, crit_tokens, crit_vram),
            ):
                ver = verifier.verify_summary(cand, chunks)
                faith = float(ver["faithfulness_score"] or 0.0)
                cand_vec = emb.embed_query(cand)
                r1 = rouge_n(cand, ref_sum, n=1)
                r2 = rouge_n(cand, ref_sum, n=2)
                rl = rouge_l(cand, ref_sum)
                sim = semantic_similarity(cand_vec, ref_vec)
                buckets[cfg]["r1"].append(r1)
                buckets[cfg]["r2"].append(r2)
                buckets[cfg]["rl"].append(rl)
                buckets[cfg]["sim"].append(sim)
                buckets[cfg]["faith"].append(faith)
                buckets[cfg]["lat"].append(lat)
                buckets[cfg]["tokens"].append(toks)
                buckets[cfg]["pt_vram"].append(vram["pytorch_peak_mb"])
                buckets[cfg]["gpu_vram"].append(vram["gpu_used_mb"])
                per_item.append(
                    {
                        "item_id": pid,
                        "paper_id": pid,
                        "config": cfg,
                        "hallucinated_sentences": list(ver.get("hallucinated_sentences") or []),
                        "scores": {
                            "rouge_1": round(r1, 4),
                            "rouge_2": round(r2, 4),
                            "rouge_l": round(rl, 4),
                            "semantic_sim": round(sim, 4),
                            "faithfulness": round(faith, 4),
                            "tokens": toks,
                            "latency_ms": round(lat, 2),
                        },
                    }
                )
    finally:
        ollama_client.chat = orig_chat  # type: ignore[method-assign]
        ollama_client.structured_chat = orig_struct  # type: ignore[method-assign]
        verifier.score_pairs = orig_score_pairs  # type: ignore[assignment]

    aggregates: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    rows = []
    for cfg in configs:
        r1_ci = cluster_bootstrap_ci(buckets[cfg]["r1"], groups, n_resamples=n_resamples, seed=seed)
        r2_ci = cluster_bootstrap_ci(buckets[cfg]["r2"], groups, n_resamples=n_resamples, seed=seed)
        rl_ci = cluster_bootstrap_ci(buckets[cfg]["rl"], groups, n_resamples=n_resamples, seed=seed)
        sim_ci = cluster_bootstrap_ci(
            buckets[cfg]["sim"], groups, n_resamples=n_resamples, seed=seed
        )
        faith_ci = cluster_bootstrap_ci(
            buckets[cfg]["faith"], groups, n_resamples=n_resamples, seed=seed
        )
        agg = {
            "rouge_1": r1_ci["mean"],
            "rouge_2": r2_ci["mean"],
            "rouge_l": rl_ci["mean"],
            "semantic_sim": sim_ci["mean"],
            "faithfulness": faith_ci["mean"],
            "latency_ms": mean(buckets[cfg]["lat"]),
            "tokens": mean(buckets[cfg]["tokens"]),
            "peak_vram_mb": max(buckets[cfg]["pt_vram"], default=0.0),
            "gpu_used_mb": max(buckets[cfg]["gpu_vram"], default=0.0),
        }
        aggregates[cfg] = agg
        cis[cfg] = {
            "rouge_1": r1_ci,
            "rouge_2": r2_ci,
            "rouge_l": rl_ci,
            "semantic_sim": sim_ci,
            "faithfulness": faith_ci,
        }
        rows.append(
            [
                cfg,
                format_ci(r1_ci["mean"], r1_ci["ci_low"], r1_ci["ci_high"]),
                f"{rl_ci['mean']:.3f}",
                f"{sim_ci['mean']:.3f}",
                format_ci(faith_ci["mean"], faith_ci["ci_low"], faith_ci["ci_high"]),
                f"{agg['tokens']:.1f}",
                f"{agg['latency_ms']:.1f}",
                f"{agg['peak_vram_mb']:.0f}/{agg['gpu_used_mb']:.0f}",
            ]
        )

    paired_critic = {
        "rouge_1": paired_bootstrap_delta(
            buckets["ollama_draft"]["r1"],
            buckets["ollama_plus_critic"]["r1"],
            groups=groups,
            n_resamples=n_resamples,
            seed=seed,
        ),
        "faithfulness": paired_bootstrap_delta(
            buckets["ollama_draft"]["faith"],
            buckets["ollama_plus_critic"]["faith"],
            groups=groups,
            n_resamples=n_resamples,
            seed=seed,
        ),
    }

    schema_summary: dict[str, dict[str, float | int]] = {}
    schema_rows = []
    for sname, st in schema_stats.items():
        total = st["total"]
        fp_fail = (total - st["first_pass_ok"]) / total if total else 0.0
        final_fail = st["failed"] / total if total else 0.0
        schema_summary[sname] = {
            **st,
            "first_pass_fail_rate": round(fp_fail, 4),
            "final_fail_rate": round(final_fail, 4),
        }
        schema_rows.append(
            [
                sname,
                str(total),
                str(st["first_pass_ok"]),
                str(st["repaired_ok"]),
                str(st["failed"]),
                f"{fp_fail:.1%}",
                f"{final_fail:.1%}",
            ]
        )

    schema_md = format_markdown_table(
        ["Schema", "Total", "1st-Pass OK", "Repaired OK", "Failed", "1st-Pass Fail", "Final Fail"],
        schema_rows,
    )

    overall_vram = {
        "pytorch_peak_mb": max((aggregates[c]["peak_vram_mb"] for c in configs), default=0.0),
        "gpu_used_mb": max((aggregates[c]["gpu_used_mb"] for c in configs), default=0.0),
    }
    return {
        "metadata": build_provenance_metadata(
            suite="summary",
            mode=mode,
            seed=seed,
            split=split,
            extra={
                "llm_id": model,
                "embedder": embed_label,
                "source": source,
                "exclude_abstract": effective_exclude,
                "paper_count": len(items),
                "critic_model": (settings.CRITIC_MODEL or model).strip(),
                "critic_max_attempts": settings.CRITIC_MAX_ATTEMPTS,
                "bootstrap_resamples": n_resamples,
                "vram_mb": overall_vram,
            },
        ),
        "metrics": aggregates,
        "confidence_intervals": cis,
        "paired_critic_vs_draft": paired_critic,
        "structured_output_metrics": schema_summary,
        "structured_output_markdown": schema_md,
        "per_item": per_item,
        "markdown": format_markdown_table(
            [
                "Config",
                "ROUGE-1 (95% CI)",
                "ROUGE-L",
                "SemSim",
                "Faithfulness (95% CI)",
                "Avg Tokens",
                "Latency (ms)",
                "VRAM PT/GPU (MB)",
            ],
            rows,
        ),
    }
