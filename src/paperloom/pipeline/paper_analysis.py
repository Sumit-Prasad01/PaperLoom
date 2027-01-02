"""Per-paper analysis pipeline (stages 1-7) invoked by analysis_runner."""

from __future__ import annotations

import asyncio
import functools
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.database.engine import AsyncSessionLocal
from src.paperloom.database.repos.papers import (
    get_chat_analyses,
    get_paper_analysis,
    get_paper_references,
    get_paper_tables,
    save_paper_references,
    update_paper_analysis,
)
from src.paperloom.database.repos.triples import (
    get_chat_entity_aliases,
    save_entity_aliases,
    save_triples,
)
from src.paperloom.infra.executors import run_in_executor
from src.paperloom.infra.resources import coordinator
from src.paperloom.knowledge_graph.canonicalize import canonicalize_entities
from src.paperloom.knowledge_graph.store import Neo4jService
from src.paperloom.pipeline.stage_helpers import (
    PAPER_STAGES,
    compute_fingerprint,
    fetch_paper_chunks_sync,
    noop_bool,
    noop_int,
    reload_critic,
    reload_field,
    reload_gaps,
    reload_triples,
    run_stage,
)
from src.paperloom.pipeline.stages import (
    critique_and_refine,
    detect_paper_gaps,
    extract_entities,
    extract_paper_year,
    extract_triples,
    summarize_paper,
)
from src.paperloom.pipeline.stages.common import paper_summary_text
from src.paperloom.rag.vector_store import active_collection_name
from src.paperloom.rag.verifier import filter_triples, score_gaps
from src.paperloom.tools.local_references import link_local_papers
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.text_utils import clean_paper_title

logger = get_logger(__name__)


async def analyze_single_paper(
    *,
    chat_id: str,
    paper_id: str,
    model: str,
    job_id: str | None,
    completed: set[tuple[str | None, str]],
    force: bool,
    chat_paper_meta: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run extraction, summary, critic, triples, KG build, refs, and gap detection for one paper."""
    pid = str(paper_id)
    failed_stages: list[str] = []

    async with AsyncSessionLocal() as db:
        await update_paper_analysis(
            db,
            pid,
            chat_id=chat_id,
            analysis_status="running",
            error_message=None,
            failed_stages=[],
        )
        paper = await get_paper_analysis(db, pid, chat_id=chat_id)
        tables = await get_paper_tables(db, pid, chat_id=chat_id)
        existing_aliases = await get_chat_entity_aliases(db, chat_id)
    if not paper:
        raise RuntimeError(f"PaperAnalysis {pid} not found.")
    file_hash = getattr(paper, "file_hash", None)
    paper_fps = {
        s: compute_fingerprint([pid], model, scope="paper", stage_name=s, file_hash=file_hash)
        for s in PAPER_STAGES
    }

    sections, rich_chunks = await run_in_executor(fetch_paper_chunks_sync, chat_id, pid)
    if not rich_chunks:
        raise RuntimeError(
            f"No chunks found in Qdrant collection '{active_collection_name()}' for paper {pid}."
        )
    if tables:
        sections["tables"] = "\n\n".join(t["markdown"] for t in tables if t.get("markdown"))

    entities = await run_stage(
        job_id=job_id,
        chat_id=chat_id,
        paper_id=pid,
        stage_name="entity_extraction",
        fingerprint=paper_fps["entity_extraction"],
        completed=completed,
        force=force,
        output_pointer=f"paper_analyses:{pid}:entities",
        fn=functools.partial(extract_entities, sections, model=model),
        on_skip=functools.partial(reload_field, pid, "entities", {}),
    )
    seed_canonicals = {
        str(k).strip().lower(): str(row.canonical_name).strip()
        for row in existing_aliases
        if getattr(row, "canonical_name", None)
        for k in (getattr(row, "alias_name", ""), row.canonical_name)
        if str(k).strip()
    }
    entities, alias_records, alias_lookup = canonicalize_entities(
        entities or {}, seed_canonicals=seed_canonicals or None
    )
    year = extract_paper_year(entities, sections.get("abstract", ""))
    async with AsyncSessionLocal() as db:
        await update_paper_analysis(db, pid, chat_id=chat_id, entities=entities, paper_year=year)
        if alias_records:
            await save_entity_aliases(db, chat_id, alias_records)

    summaries = (
        await run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=pid,
            stage_name="summarization",
            fingerprint=paper_fps["summarization"],
            completed=completed,
            force=force,
            output_pointer=f"paper_analyses:{pid}:summaries",
            fn=functools.partial(summarize_paper, sections, entities, model=model),
            on_skip=functools.partial(reload_field, pid, "summaries", {}),
        )
        or {}
    )
    async with AsyncSessionLocal() as db:
        await update_paper_analysis(db, pid, chat_id=chat_id, summaries=summaries)

    crit = await run_stage(
        job_id=job_id,
        chat_id=chat_id,
        paper_id=pid,
        stage_name="critic",
        fingerprint=paper_fps["critic"],
        completed=completed,
        force=force,
        output_pointer=f"paper_analyses:{pid}:refined_summary",
        fn=functools.partial(
            critique_and_refine,
            str(summaries.get("comprehensive") or ""),
            entities,
            rich_chunks,
            model=model,
        ),
        on_skip=functools.partial(reload_critic, pid),
        non_fatal=True,
        failed_stages=failed_stages,
    )
    if crit:
        async with AsyncSessionLocal() as db:
            await update_paper_analysis(
                db,
                pid,
                chat_id=chat_id,
                refined_summary=crit.get("refined_summary"),
                quality_score=crit.get("quality_score"),
                critic_validated=bool(crit.get("critic_validated")),
                missing_entities=crit.get("missing_entities") or [],
                faithfulness_score=crit.get("faithfulness_score"),
                hallucination_score=crit.get("hallucination_score"),
                hallucinated_sentences=crit.get("hallucinated_sentences") or [],
                summary_sentence_support=crit.get("sentence_details") or [],
            )

    async def _extract_and_persist_triples() -> list[dict[str, Any]]:
        extracted = await extract_triples(
            sections, entities, model=model, alias_lookup=alias_lookup
        )
        async with AsyncSessionLocal() as db:
            await save_triples(db, pid, chat_id, [{**t, "is_supported": None} for t in extracted])
        return extracted

    raw_triples = (
        await run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=pid,
            stage_name="triple_extraction",
            fingerprint=paper_fps["triple_extraction"],
            completed=completed,
            force=force,
            output_pointer=f"knowledge_triples:{pid}",
            fn=_extract_and_persist_triples,
            on_skip=functools.partial(reload_triples, pid, supported_only=False),
            non_fatal=True,
            failed_stages=failed_stages,
        )
        or []
    )

    async def _filter_and_persist_triples() -> list[dict[str, Any]]:
        known = [
            str(e)
            for k in ("models", "datasets", "metrics", "methods", "tasks")
            for e in (entities.get(k) or [])
        ]
        checked = await asyncio.to_thread(
            filter_triples, raw_triples, rich_chunks, known_entities=known
        )
        async with AsyncSessionLocal() as db:
            await save_triples(db, pid, chat_id, checked)
        return [t for t in checked if t.get("is_supported") is True]

    if "triple_extraction" in failed_stages:
        logger.warning(
            f"[TRIPLES] skipping triple_filter for paper_id={pid} because triple_extraction failed"
        )
        supported_triples: list[dict[str, Any]] = []
    else:
        supported_triples = (
            await run_stage(
                job_id=job_id,
                chat_id=chat_id,
                paper_id=pid,
                stage_name="triple_filter",
                fingerprint=paper_fps["triple_filter"],
                completed=completed,
                force=force,
                output_pointer=f"knowledge_triples:{pid}:supported",
                fn=_filter_and_persist_triples,
                on_skip=functools.partial(reload_triples, pid, supported_only=True),
                non_fatal=True,
                failed_stages=failed_stages,
            )
            or []
        )

    async def _build_graph() -> bool:
        await Neo4jService().build_paper_graph(
            chat_id=chat_id,
            paper_id=pid,
            filename=clean_paper_title(str(paper.filename)),
            entities=entities,
            triples=supported_triples,
            alias_lookup=alias_lookup,
        )
        return True

    await run_stage(
        job_id=job_id,
        chat_id=chat_id,
        paper_id=pid,
        stage_name="knowledge_graph",
        fingerprint=paper_fps["knowledge_graph"],
        completed=completed,
        force=force,
        output_pointer=f"neo4j:{chat_id}:{pid}",
        fn=_build_graph,
        on_skip=noop_bool,
        non_fatal=True,
        failed_stages=failed_stages,
    )

    async def _link_refs() -> int:
        async with AsyncSessionLocal() as db:
            refs = await get_paper_references(db, pid, chat_id=chat_id)
            if not refs:
                return 0
            linked = link_local_papers(refs, chat_paper_meta, pid)
            await save_paper_references(db, pid, chat_id, linked)
        cites = [
            {
                "title": r["title"],
                "year": r.get("year"),
                "doi": r.get("doi"),
                "linked_paper_id": r.get("linked_paper_id"),
            }
            for r in linked
            if r.get("linked_paper_id")
        ]
        if cites:
            await run_in_executor(Neo4jService().create_citation_edges, chat_id, pid, cites)
        return len(cites)

    await run_stage(
        job_id=job_id,
        chat_id=chat_id,
        paper_id=pid,
        stage_name="local_references",
        fingerprint=paper_fps["local_references"],
        completed=completed,
        force=force,
        output_pointer=f"paper_references:{pid}",
        fn=_link_refs,
        on_skip=noop_int,
        non_fatal=True,
        failed_stages=failed_stages,
    )

    async def _detect_and_score_gaps() -> dict[str, Any]:
        async with AsyncSessionLocal() as db:
            refs = await get_paper_references(db, pid, chat_id=chat_id)
            chat_rows = await get_chat_analyses(db, chat_id)
        sib_summaries = [
            {
                "filename": clean_paper_title(str(r.filename)),
                "summary": paper_summary_text(r),
            }
            for r in chat_rows
            if str(r.id) != pid and paper_summary_text(r)
        ]
        neo = await run_in_executor(Neo4jService)
        gap_res = await detect_paper_gaps(
            chat_id,
            entities,
            neo4j=neo,
            chunks=rich_chunks,
            references=refs,
            sibling_summaries=sib_summaries,
            alias_lookup=alias_lookup,
            enable_workspace_novelty=settings.GAP_WORKSPACE_NOVELTY_ENABLED,
            model=model,
        )
        unscored = [
            g for g in (gap_res.get("research_gaps") or []) if g.get("evidence_score") is None
        ]
        if unscored:
            scored = await asyncio.to_thread(score_gaps, unscored, rich_chunks)
            by_gap = {str(g.get("gap") or ""): g for g in scored}
            merged_gaps = [
                by_gap.get(str(g.get("gap") or ""), g) if g.get("evidence_score") is None else g
                for g in (gap_res.get("research_gaps") or [])
            ]
            gap_res["research_gaps"] = merged_gaps
        else:
            merged_gaps = list(gap_res.get("research_gaps") or [])
        async with AsyncSessionLocal() as db:
            await update_paper_analysis(
                db,
                pid,
                chat_id=chat_id,
                missing_edges=gap_res["missing_edges"],
                research_gaps=merged_gaps,
                future_directions=gap_res["future_directions"],
                novelty_score=gap_res["novelty_score"],
            )
        return gap_res

    gap_out = await run_stage(
        job_id=job_id,
        chat_id=chat_id,
        paper_id=pid,
        stage_name="gap_detection",
        fingerprint=paper_fps["gap_detection"],
        completed=completed,
        force=force,
        output_pointer=f"paper_analyses:{pid}:research_gaps",
        fn=_detect_and_score_gaps,
        on_skip=functools.partial(reload_gaps, pid),
        non_fatal=True,
        failed_stages=failed_stages,
    )
    try:
        coordinator.release("reranker")
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[ANALYSIS] reranker release skipped for paper {pid}: {exc}")

    final_paper_status = "partial" if failed_stages else "completed"
    async with AsyncSessionLocal() as db:
        await update_paper_analysis(
            db,
            pid,
            chat_id=chat_id,
            analysis_status=final_paper_status,
            failed_stages=failed_stages,
        )
    return {
        "entities": entities,
        "summaries": summaries,
        "triples": supported_triples,
        "gaps": gap_out or {},
        "failed_stages": failed_stages,
    }
