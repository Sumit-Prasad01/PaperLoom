"""Single-paper and cross-paper gap detection stages."""

from __future__ import annotations

import asyncio
from typing import Any

from src.paperloom.domain.prompts import (
    CROSS_PAPER_GAPS_PROMPT,
    GAP_INTERPRETATION_PROMPT,
    PROMPT_VERSIONS,
    wrap_data,
)
from src.paperloom.domain.schemas import (
    CrossPaperGapLLMOutput,
    GapInterpretationLLMOutput,
)
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.pipeline.stages.gap_helpers import (
    _LIMITATION_CUE_RE,
    _attach_candidate_scores,
    _canon_name,
    _collect_neo4j_edges,
    _format_candidate_line,
    _match_candidate,
    _score_and_rank_candidates,
    extract_author_limitation_snippets,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


async def detect_paper_gaps(
    chat_id: str,
    entities: dict[str, Any],
    *,
    neo4j: Any = None,
    chunks: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    sibling_summaries: list[dict[str, Any]] | None = None,
    alias_lookup: dict[str, dict[str, Any]] | None = None,
    embed_fn: Any = None,
    verifier_fn: Any = None,
    enable_workspace_novelty: bool | None = None,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    from src.paperloom.knowledge_graph.gap_scoring import (
        rank_candidate_edges,
        score_workspace_novelty,
    )
    from src.paperloom.rag.verifier import score_gaps

    llm = client or ollama_client
    models = list(
        dict.fromkeys(
            _canon_name(m, alias_lookup) for m in (entities.get("models") or []) if str(m).strip()
        )
    )
    methods = list(
        dict.fromkeys(
            _canon_name(m, alias_lookup) for m in (entities.get("methods") or []) if str(m).strip()
        )
    )
    datasets = list(
        dict.fromkeys(
            _canon_name(d, alias_lookup) for d in (entities.get("datasets") or []) if str(d).strip()
        )
    )
    tasks = list(
        dict.fromkeys(
            _canon_name(t, alias_lookup) for t in (entities.get("tasks") or []) if str(t).strip()
        )
    )

    graph_edges = _collect_neo4j_edges(chat_id, neo4j)
    existing_eval = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] in ("EVALUATED_ON", "TRAINED_ON")
    }
    existing_task = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] == "APPLIED_TO"
    }

    raw_candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for s in dict.fromkeys(models[:14] + methods[:8]):
        sl = s.lower()
        for d in datasets[:14]:
            key = (sl, "EVALUATED_ON", d.lower())
            if (sl, d.lower()) not in existing_eval and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "EVALUATED_ON", "target": d})
        for t in tasks[:10]:
            key = (sl, "APPLIED_TO", t.lower())
            if (sl, t.lower()) not in existing_task and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "APPLIED_TO", "target": t})

    missing_edges, filtered_incompatible = rank_candidate_edges(
        raw_candidates, graph_edges, limit=15, drop_incompatible=True
    )
    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    missing_edges = await _score_and_rank_candidates(
        missing_edges,
        chunks=chunks,
        references=references,
        sibling_summaries=sibling_summaries,
        embed_fn=embed_fn,
        verifier_fn=verifier_fn,
        run_novelty=run_novelty,
        client=client,
        log_tag="GAPS",
    )

    lim_snippets = extract_author_limitation_snippets(chunks)
    lim_block = (
        "\n".join(
            f"- [p.{sn['page'] if sn.get('page') is not None else '?'} | {sn['section']}] {sn['text']}"
            for sn in lim_snippets
        )
        if lim_snippets
        else "(none detected)"
    )
    block = (
        f"Models: {', '.join(models[:12])}\nMethods: {', '.join(methods[:10])}\n"
        f"Datasets: {', '.join(datasets[:12])}\nTasks: {', '.join(tasks[:10])}\n"
        f"Filtered hard-incompatible candidates: {filtered_incompatible}\n\n"
        f"Author-stated limitation / future-work excerpts:\n{lim_block}\n\n"
        "Ranked candidate missing relations:\n"
        + "\n".join(_format_candidate_line(e) for e in missing_edges)
    )
    parsed, _ = await llm.structured_chat(
        GAP_INTERPRETATION_PROMPT.format(
            data=wrap_data("untrusted_gap_candidates", block, "gap_detection")
        ),
        GapInterpretationLLMOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    raw_items = [g.model_dump() for g in parsed.research_gaps]

    author_idx = [
        i for i, item in enumerate(raw_items) if item.get("gap_source") == "author_stated"
    ]
    if chunks and author_idx:
        scorer = verifier_fn or score_gaps
        try:
            checked_author = await asyncio.to_thread(
                scorer, [raw_items[i] for i in author_idx], chunks
            )
            for idx, crow in zip(author_idx, checked_author, strict=True):
                if crow.get("evidence_score") is not None:
                    raw_items[idx]["evidence_score"] = crow["evidence_score"]
                bp = crow.get("best_page")
                if bp is not None:
                    pages = list(raw_items[idx].get("cited_pages") or [])
                    if int(bp) not in pages:
                        pages.append(int(bp))
                    raw_items[idx]["cited_pages"] = pages[:10]
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[GAPS] author-stated evidence scoring failed: {exc}")

    if run_novelty and author_idx and (references or sibling_summaries):
        an_rows = await score_workspace_novelty(
            [str(raw_items[i].get("gap") or "") for i in author_idx],
            references=references,
            sibling_summaries=sibling_summaries,
            embed_fn=embed_fn,
            client=client,
        )
        for idx, nrow in zip(author_idx, an_rows, strict=True):
            raw_items[idx].update(nrow)

    return {
        "missing_edges": missing_edges,
        "research_gaps": _attach_candidate_scores(raw_items, missing_edges),
        "future_directions": parsed.future_directions,
        "novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
        "prompt_version": PROMPT_VERSIONS["gap_interpretation"],
    }


def find_cross_paper_candidates(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    subject_papers: dict[str, set[str]] = {}
    dataset_papers: dict[str, set[str]] = {}
    task_papers: dict[str, set[str]] = {}
    display: dict[str, str] = {}
    for p in papers:
        pname = str(p.get("filename") or p.get("id") or "paper")
        ents = p.get("entities") or {}
        for skey in ("models", "methods"):
            for s in ents.get(skey) or []:
                k = str(s).strip().lower()
                if k:
                    display.setdefault(k, str(s).strip())
                    subject_papers.setdefault(k, set()).add(pname)
        for d in ents.get("datasets") or []:
            k = str(d).strip().lower()
            if k:
                display.setdefault(k, str(d).strip())
                dataset_papers.setdefault(k, set()).add(pname)
        for t in ents.get("tasks") or []:
            k = str(t).strip().lower()
            if k:
                display.setdefault(k, str(t).strip())
                task_papers.setdefault(k, set()).add(pname)

    candidates: list[dict[str, Any]] = []
    for sk in sorted(subject_papers)[:16]:
        sp = subject_papers[sk]
        for dk in sorted(dataset_papers)[:12]:
            dp = dataset_papers[dk]
            if sp.isdisjoint(dp):
                p1, p2 = sorted(sp)[0], sorted(dp)[0]
                candidates.append(
                    {
                        "source": display[sk],
                        "relation": "EVALUATED_ON",
                        "target": display[dk],
                        "gap": f"{display[sk]} (from {p1}) has not been evaluated on {display[dk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
        for tk in sorted(task_papers)[:10]:
            tp = task_papers[tk]
            if sp.isdisjoint(tp):
                p1, p2 = sorted(sp)[0], sorted(tp)[0]
                candidates.append(
                    {
                        "source": display[sk],
                        "relation": "APPLIED_TO",
                        "target": display[tk],
                        "gap": f"{display[sk]} (from {p1}) has not been applied to {display[tk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
    return candidates[:80]


async def detect_cross_paper_gaps(
    papers: list[dict[str, Any]],
    *,
    chat_id: str | None = None,
    neo4j: Any = None,
    chunks: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    sibling_summaries: list[dict[str, Any]] | None = None,
    embed_fn: Any = None,
    verifier_fn: Any = None,
    enable_workspace_novelty: bool | None = None,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    from src.paperloom.knowledge_graph.gap_scoring import rank_candidate_edges

    if len(papers) < 2:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}
    raw_candidates = find_cross_paper_candidates(papers)
    if not raw_candidates:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}

    graph_edges = _collect_neo4j_edges(chat_id, neo4j) if (chat_id and neo4j is not None) else []
    candidates, filtered_incompatible = rank_candidate_edges(
        raw_candidates, graph_edges, limit=20, drop_incompatible=True
    )
    if not candidates:
        return {
            "cross_paper_gaps": [],
            "field_level_insight": "",
            "overall_novelty_score": 0.0,
            "filtered_incompatible": filtered_incompatible,
        }

    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    candidates = await _score_and_rank_candidates(
        candidates,
        chunks=chunks,
        references=references,
        sibling_summaries=sibling_summaries,
        embed_fn=embed_fn,
        verifier_fn=verifier_fn,
        run_novelty=run_novelty,
        client=client,
        log_tag="CROSS_GAPS",
    )

    llm = client or ollama_client
    block = "\n".join(_format_candidate_line(c) for c in candidates)
    parsed, _ = await llm.structured_chat(
        CROSS_PAPER_GAPS_PROMPT.format(
            data=wrap_data("untrusted_cross_paper_candidates", block, "cross_paper_gaps")
        ),
        CrossPaperGapLLMOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "cross_paper_gaps": _attach_candidate_scores(
            [g.model_dump() for g in parsed.cross_paper_gaps], candidates
        ),
        "field_level_insight": parsed.field_level_insight,
        "overall_novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
        "prompt_version": PROMPT_VERSIONS["cross_paper_gaps"],
    }


__all__ = [
    "_LIMITATION_CUE_RE",
    "_attach_candidate_scores",
    "_canon_name",
    "_collect_neo4j_edges",
    "_format_candidate_line",
    "_match_candidate",
    "_score_and_rank_candidates",
    "detect_cross_paper_gaps",
    "detect_paper_gaps",
    "extract_author_limitation_snippets",
    "find_cross_paper_candidates",
]
