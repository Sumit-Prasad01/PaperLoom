"""Slim workspace analysis orchestrator: per-paper runs, F-01 evolution rebuild, cross-paper synthesis."""

from __future__ import annotations

import functools
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.database.engine import AsyncSessionLocal
from src.paperloom.database.repos.papers import (
    get_chat_analyses,
    get_paper_references,
    save_comparison,
    save_literature_review,
    update_paper_analysis,
)
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.knowledge_graph.graph_evolution_tracker import GraphEvolutionTracker
from src.paperloom.knowledge_graph.store import Neo4jService
from src.paperloom.pipeline.paper_analysis import analyze_single_paper
from src.paperloom.pipeline.stage_helpers import (
    CHAT_STAGES,
    PAPER_STAGES,
    JobCancelledError,
    compute_fingerprint,
    get_completed_stage_keys_for_fps,
    noop_dict,
    noop_int,
    reload_comparison,
    reload_cross_paper_gaps,
    run_stage,
)
from src.paperloom.pipeline.stages import (
    compare_papers,
    detect_cross_paper_gaps,
    generate_literature_review,
)
from src.paperloom.pipeline.stages.common import paper_summary_text
from src.paperloom.services.redis_service import bump_chat_version
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.observability import chat_id_var, paper_id_var
from src.paperloom.utils.text_utils import clean_paper_title

logger = get_logger(__name__)

__all__ = ["JobCancelledError", "compute_fingerprint", "run_full_analysis"]


async def run_full_analysis(
    chat_id: str,
    paper_ids: list[str],
    *,
    llm_id: str | None = None,
    job_id: str | None = None,
    resume: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    model = (llm_id or settings.OLLAMA_MODEL or "qwen3.5:4b").strip()
    chat_tok = chat_id_var.set(str(chat_id))

    per_paper_results: dict[str, dict[str, Any]] = {}
    succeeded_ids: list[str] = []
    errors: dict[str, str] = {}

    try:
        async with AsyncSessionLocal() as db:
            all_chat_papers = await get_chat_analyses(db, chat_id)
        chat_paper_meta = [
            {"id": str(p.id), "filename": p.filename, "title": clean_paper_title(str(p.filename))}
            for p in all_chat_papers
        ]
        file_hashes: dict[str, str | None] = {
            str(p.id): getattr(p, "file_hash", None) for p in all_chat_papers
        }
        input_hashes = {str(pid): file_hashes.get(str(pid)) for pid in paper_ids}
        cross_fps = {
            s: compute_fingerprint(
                paper_ids, model, scope="chat", stage_name=s, input_hashes=input_hashes
            )
            for s in CHAT_STAGES
        }
        completed_by_paper: dict[str, set[tuple[str | None, str]]] = {}
        completed_cross: set[tuple[str | None, str]] = set()
        if resume and not force:
            expected_fps: dict[tuple[str | None, str], str] = {
                (str(pid), s): compute_fingerprint(
                    [pid],
                    model,
                    scope="paper",
                    stage_name=s,
                    file_hash=file_hashes.get(str(pid)),
                )
                for pid in paper_ids
                for s in PAPER_STAGES
            }
            for s in CHAT_STAGES:
                expected_fps[(None, s)] = cross_fps[s]
            async with AsyncSessionLocal() as db:
                matched = await get_completed_stage_keys_for_fps(db, chat_id, expected_fps)
            for m_pid, m_stage in matched:
                if m_pid is None:
                    completed_cross.add((None, m_stage))
                else:
                    completed_by_paper.setdefault(m_pid, set()).add((m_pid, m_stage))

        for pid in paper_ids:
            ptok = paper_id_var.set(str(pid))
            try:
                per_paper_results[pid] = await analyze_single_paper(
                    chat_id=chat_id,
                    paper_id=pid,
                    model=model,
                    job_id=job_id,
                    completed=completed_by_paper.get(pid, set()),
                    force=force,
                    chat_paper_meta=chat_paper_meta,
                )
                succeeded_ids.append(pid)
            except JobCancelledError:
                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(
                        db, pid, chat_id=chat_id, analysis_status="cancelled"
                    )
                raise
            except Exception as exc:
                logger.exception(f"[ANALYSIS] paper_id={pid} failed")
                errors[pid] = str(exc)
                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(
                        db,
                        pid,
                        chat_id=chat_id,
                        analysis_status="failed",
                        error_message=str(exc)[:2000],
                    )
            finally:
                paper_id_var.reset(ptok)

        if not succeeded_ids:
            await bump_chat_version(chat_id)
            return {"status": "failed", "succeeded": [], "errors": errors}

        async with AsyncSessionLocal() as db:
            analyses = [
                p for p in await get_chat_analyses(db, chat_id) if str(p.id) in set(succeeded_ids)
            ]
        analyses_sorted = sorted(
            analyses, key=lambda p: (int(p.paper_year or 9999), str(p.created_at))
        )

        # F-01: cumulative prefix-scoped rebuild with deterministic snapshot_order = 1..N
        ordered_payload = [
            {
                "paper_id": str(p.id),
                "paper_label": clean_paper_title(str(p.filename)),
                "paper_year": int(p.paper_year) if p.paper_year is not None else None,
                "research_gaps": list(p.research_gaps or []),
            }
            for p in analyses_sorted
        ]
        try:
            async with AsyncSessionLocal() as db:
                await GraphEvolutionTracker().rebuild_chat_snapshots(db, chat_id, ordered_payload)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[EVOLUTION] snapshot rebuild skipped for chat={chat_id}: {exc}")

        comp_out = await run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=None,
            stage_name="comparison",
            fingerprint=cross_fps["comparison"],
            completed=completed_cross,
            force=force,
            output_pointer=f"paper_comparisons:{chat_id}",
            fn=lambda: compare_papers(analyses_sorted, model=model),
            on_skip=functools.partial(reload_comparison, chat_id),
            non_fatal=True,
        )
        if comp_out:
            async with AsyncSessionLocal() as db:
                await save_comparison(
                    db,
                    chat_id,
                    comparison_table=comp_out.get("comparison_table") or {},
                    ranking=list(comp_out.get("ranking") or []),
                    evolution_trends=str(comp_out.get("evolution_trends") or ""),
                    positioning=str(comp_out.get("positioning") or ""),
                )

        async with AsyncSessionLocal() as db:
            bib_rows: list[dict[str, Any]] = []
            for a in analyses_sorted:
                bib_rows.extend(await get_paper_references(db, str(a.id), chat_id=chat_id))

        cross_out: dict[str, Any] = {}
        if len(analyses_sorted) >= 2:
            paper_dicts = [
                {
                    "id": str(a.id),
                    "filename": clean_paper_title(str(a.filename)),
                    "entities": a.entities or {},
                }
                for a in analyses_sorted
            ]

            async def _run_cross_gaps() -> dict[str, Any]:
                neo = await run_in_executor(Neo4jService)
                chat_summaries = [
                    {
                        "filename": clean_paper_title(str(a.filename)),
                        "summary": paper_summary_text(a),
                    }
                    for a in analyses_sorted
                    if paper_summary_text(a)
                ]
                return await detect_cross_paper_gaps(
                    paper_dicts,
                    chat_id=chat_id,
                    neo4j=neo,
                    references=bib_rows[:60],
                    sibling_summaries=chat_summaries,
                    enable_workspace_novelty=settings.GAP_WORKSPACE_NOVELTY_ENABLED,
                    model=model,
                )

            cross_out = (
                await run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=None,
                    stage_name="cross_paper_gaps",
                    fingerprint=cross_fps["cross_paper_gaps"],
                    completed=completed_cross,
                    force=force,
                    output_pointer=f"literature_reviews:{chat_id}:cross_gaps",
                    fn=_run_cross_gaps,
                    on_skip=functools.partial(reload_cross_paper_gaps, chat_id),
                    non_fatal=True,
                )
                or {}
            )

        rev_out = await run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=None,
            stage_name="literature_review",
            fingerprint=cross_fps["literature_review"],
            completed=completed_cross,
            force=force,
            output_pointer=f"literature_reviews:{chat_id}",
            fn=lambda: generate_literature_review(
                analyses_sorted, comparison=comp_out, bibliography=bib_rows[:40], model=model
            ),
            on_skip=noop_dict,
            non_fatal=True,
        )
        if rev_out:
            async with AsyncSessionLocal() as db:
                await save_literature_review(
                    db,
                    chat_id,
                    themes=list(rev_out.get("themes") or []),
                    review_text=str(rev_out.get("review_text") or ""),
                    research_gaps_summary=str(rev_out.get("research_gaps_summary") or ""),
                    future_directions=str(rev_out.get("future_directions") or ""),
                    cross_paper_gaps=list(cross_out.get("cross_paper_gaps") or []),
                    cross_paper_novelty=float(cross_out.get("overall_novelty_score") or 0.0),
                    field_insight=str(cross_out.get("field_level_insight") or ""),
                    overall_quality=float(rev_out.get("overall_quality") or 0.0),
                    bibliography=list(rev_out.get("bibliography") or []),
                )

        if settings.ENABLE_GRAPHRAG_COMMUNITIES:
            from src.paperloom.knowledge_graph.graphrag import (
                detect_communities,
                export_chat_triples_for_graphrag,
                summarize_communities,
            )
            from src.paperloom.rag.vector_store import async_upsert_community_summaries

            async def _build_community_summaries() -> int:
                triples = await run_in_executor(export_chat_triples_for_graphrag, chat_id)
                comms = detect_communities(
                    triples, max_communities=int(settings.GRAPHRAG_MAX_COMMUNITIES)
                )
                if not comms:
                    return 0
                pmeta = {
                    str(a.id): {
                        "filename": clean_paper_title(str(a.filename)),
                        "year": int(a.paper_year) if a.paper_year is not None else None,
                    }
                    for a in analyses_sorted
                }
                summarized = await summarize_communities(comms, paper_meta=pmeta, model=model)
                await async_upsert_community_summaries(summarized, chat_id)
                return len(summarized)

            await run_stage(
                job_id=job_id,
                chat_id=chat_id,
                paper_id=None,
                stage_name="community_summaries",
                fingerprint=cross_fps["community_summaries"],
                completed=completed_cross,
                force=force,
                output_pointer=f"qdrant:{chat_id}:communities",
                fn=_build_community_summaries,
                on_skip=noop_int,
                non_fatal=True,
            )

        await bump_chat_version(chat_id)
        return {
            "status": "completed" if not errors else "partial",
            "succeeded": succeeded_ids,
            "errors": errors,
            "papers": per_paper_results,
        }
    finally:
        chat_id_var.reset(chat_tok)
