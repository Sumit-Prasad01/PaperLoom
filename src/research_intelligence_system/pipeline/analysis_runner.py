"""Clean modular analysis runner replacing the 1,467-LOC orchestrator god module.

Fixes:
- Uses `active_collection_name()` and paginates + sorts Qdrant scroll (C-01, M-01).
- Single durable tracking table (`jobs` + `job_stages` — no `analysis_runs`, H-02).
- Input-fingerprinted resume (`sha256(paper_ids + model + prompt_versions)`, H-13).
- Persists raw triples INSIDE Stage 6 BEFORE marking checkpoint succeeded (H-13).
- Short-lived `AsyncSessionLocal()` per stage write (no poisoned session, M-07).
- Runs `GraphEvolutionTracker` sequentially sorted by `paper_year` AFTER all Neo4j builds (M-01).
- Short-circuits cross-paper stages if 0 papers succeeded (M-01).
- Zero bare `except: pass` blocks.
"""

from __future__ import annotations

import asyncio
import functools
import hashlib
import json
import time
from collections.abc import Callable, Coroutine
from typing import Any, TypeVar

from qdrant_client.models import FieldCondition, Filter, MatchValue

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.database.database import AsyncSessionLocal
from src.research_intelligence_system.database.job_repository import (
    finish_job_stage,
    get_completed_stage_keys,
    is_job_cancelled,
    start_job_stage,
)
from src.research_intelligence_system.database.paper_repository import (
    get_chat_analyses,
    get_paper_analysis,
    get_paper_references,
    get_paper_tables,
    get_paper_triples,
    save_comparison,
    save_entity_aliases,
    save_literature_review,
    save_paper_references,
    save_triples,
    update_paper_analysis,
)
from src.research_intelligence_system.domain.prompts import PROMPT_VERSIONS
from src.research_intelligence_system.knowledge_graph.canonicalize import (
    canonicalize_entities,
    canonicalize_triples,
)
from src.research_intelligence_system.knowledge_graph.graph_builder import GraphBuilder
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.pipeline.stages import (
    compare_papers,
    critique_and_refine,
    detect_cross_paper_gaps,
    detect_paper_gaps,
    extract_entities,
    extract_paper_year,
    extract_triples,
    generate_literature_review,
    summarize_paper,
)
from src.research_intelligence_system.rag.vector_store import _store, active_collection_name
from src.research_intelligence_system.rag.verifier import filter_triples, score_gaps
from src.research_intelligence_system.services.redis_service import bump_chat_version
from src.research_intelligence_system.tools.local_references import link_local_papers
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.observability import (
    begin_stage_usage,
    chat_id_var,
    end_stage_usage,
    paper_id_var,
)
from src.research_intelligence_system.utils.text_utils import clean_paper_title

logger = get_logger(__name__)
T = TypeVar("T")


class JobCancelledError(RuntimeError):
    """Raised cooperatively when cancel is requested between stages."""


def compute_fingerprint(paper_ids: list[str], model: str, scope: str = "paper") -> str:
    payload = {
        "scope": scope,
        "paper_ids": sorted(str(p) for p in paper_ids),
        "model": model,
        "prompts": PROMPT_VERSIONS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:32]


def _fetch_paper_chunks_sync(
    chat_id: str, paper_id: str
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Paginate and sort ALL Qdrant chunks for one `(chat_id, paper_id)` (fixes C-01, M-01)."""
    col = active_collection_name()
    q_filter = Filter(
        must=[
            FieldCondition(key="metadata.chat_id", match=MatchValue(value=str(chat_id))),
            FieldCondition(key="metadata.paper_id", match=MatchValue(value=str(paper_id))),
        ]
    )
    points: list[Any] = []
    offset: Any = None
    while True:
        batch, offset = _store.client.scroll(
            collection_name=col,
            scroll_filter=q_filter,
            limit=256,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        points.extend(batch)
        if offset is None or len(points) >= 5000:
            break

    rich_chunks: list[dict[str, Any]] = []
    for pt in points:
        payload = pt.payload or {}
        text = str(payload.get("page_content") or "").strip()
        meta = dict(payload.get("metadata") or {})
        if not text:
            continue
        rich_chunks.append(
            {
                "text": text,
                "section": str(meta.get("section") or "body").lower(),
                "page": meta.get("page_number") or (int(meta.get("page", 0)) + 1),
                "chunk_id": str(meta.get("chunk_id") or pt.id),
                "start_char": int(meta.get("start_char") or 0),
                "type": str(meta.get("type") or "text"),
            }
        )
    rich_chunks.sort(key=lambda c: (int(c["page"] or 0), c["start_char"], c["chunk_id"]))

    sec_buckets: dict[str, list[str]] = {}
    for ch in rich_chunks:
        sec_buckets.setdefault(ch["section"], []).append(ch["text"])
    sections = {k: "\n".join(v) for k, v in sec_buckets.items()}
    return sections, rich_chunks


async def _check_cancelled(job_id: str | None) -> None:
    if not job_id:
        return
    try:
        async with AsyncSessionLocal() as db:
            if await is_job_cancelled(db, job_id):
                raise JobCancelledError("Analysis cancelled by user.")
    except JobCancelledError:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[ANALYSIS] cancel check failed for job={job_id}: {exc}")


async def _run_stage(
    *,
    job_id: str | None,
    chat_id: str,
    paper_id: str | None,
    stage_name: str,
    fingerprint: str,
    completed: set[tuple[str | None, str]],
    force: bool,
    fn: Callable[[], Coroutine[Any, Any, T]],
    on_skip: Callable[[], Coroutine[Any, Any, T]],
    non_fatal: bool = False,
    output_pointer: str | None = None,
) -> T | None:
    await _check_cancelled(job_id)
    if not force and (paper_id, stage_name) in completed:
        logger.info(f"[STAGE SKIP] {stage_name} paper_id={paper_id}")
        return await on_skip()

    stage_id: str | None = None
    if job_id:
        async with AsyncSessionLocal() as db:
            row = await start_job_stage(
                db,
                job_id,
                chat_id,
                stage_name,
                paper_id=paper_id,
                fingerprint=fingerprint,
            )
            stage_id = str(row.id)

    tok = begin_stage_usage()
    t0 = time.perf_counter()
    try:
        result = await fn()
        dur_ms = int((time.perf_counter() - t0) * 1000)
        usage = end_stage_usage(tok)
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(
                    db,
                    stage_id,
                    "succeeded",
                    duration_ms=dur_ms,
                    output_pointer=output_pointer,
                    model_name=usage.get("model_name"),
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
        return result
    except JobCancelledError:
        end_stage_usage(tok)
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(db, stage_id, "cancelled")
        raise
    except Exception as exc:
        dur_ms = int((time.perf_counter() - t0) * 1000)
        usage = end_stage_usage(tok)
        logger.warning(f"[STAGE FAIL] {stage_name} paper_id={paper_id}: {exc}")
        if stage_id:
            async with AsyncSessionLocal() as db:
                await finish_job_stage(
                    db,
                    stage_id,
                    "failed",
                    duration_ms=dur_ms,
                    error=str(exc),
                    model_name=usage.get("model_name"),
                    input_tokens=usage.get("input_tokens"),
                    output_tokens=usage.get("output_tokens"),
                    total_tokens=usage.get("total_tokens"),
                )
        if non_fatal:
            return None
        raise


async def run_full_analysis(
    chat_id: str,
    paper_ids: list[str],
    *,
    llm_id: str | None = None,
    job_id: str | None = None,
    resume: bool = True,
    force: bool = False,
) -> dict[str, Any]:
    """Run per-paper stages, then year-ordered graph evolution, then cross-paper stages."""
    model = (llm_id or settings.OLLAMA_MODEL or "qwen3.5:4b").strip()
    chat_tok = chat_id_var.set(str(chat_id))
    cross_fp = compute_fingerprint(paper_ids, model, scope="chat")

    completed_by_paper: dict[str, set[tuple[str | None, str]]] = {}
    completed_cross: set[tuple[str | None, str]] = set()
    if resume and not force:
        async with AsyncSessionLocal() as db:
            for pid in paper_ids:
                pfp = compute_fingerprint([pid], model, scope="paper")
                completed_by_paper[pid] = await get_completed_stage_keys(
                    db, chat_id, fingerprint=pfp
                )
            completed_cross = await get_completed_stage_keys(db, chat_id, fingerprint=cross_fp)

    per_paper_results: dict[str, dict[str, Any]] = {}
    succeeded_ids: list[str] = []
    errors: dict[str, str] = {}

    try:
        # Load chat metadata once for offline sibling-paper reference linking
        async with AsyncSessionLocal() as db:
            all_chat_papers = await get_chat_analyses(db, chat_id)
        chat_paper_meta = [
            {"id": str(p.id), "filename": p.filename, "title": clean_paper_title(str(p.filename))}
            for p in all_chat_papers
        ]

        # Run per-paper pipelines sequentially so single-GPU Ollama stays fast & deterministic
        for pid in paper_ids:
            ptok = paper_id_var.set(str(pid))
            pfp = compute_fingerprint([pid], model, scope="paper")
            p_done = completed_by_paper.get(pid, set())
            try:
                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(
                        db, pid, chat_id=chat_id, analysis_status="running", error_message=None
                    )
                    paper = await get_paper_analysis(db, pid, chat_id=chat_id)
                    tables = await get_paper_tables(db, pid, chat_id=chat_id)
                if not paper:
                    raise RuntimeError(f"PaperAnalysis {pid} not found.")

                sections, rich_chunks = await asyncio.to_thread(
                    _fetch_paper_chunks_sync, chat_id, pid
                )
                if not rich_chunks:
                    raise RuntimeError(
                        f"No chunks found in Qdrant collection '{active_collection_name()}' for paper {pid}."
                    )
                if tables:
                    sections["tables"] = "\n\n".join(
                        t["markdown"] for t in tables if t.get("markdown")
                    )

                # 1. Entity extraction
                entities = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="entity_extraction",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"paper_analyses:{pid}:entities",
                    fn=functools.partial(extract_entities, sections, model=model),
                    on_skip=functools.partial(_reload_field, pid, "entities", {}),
                )
                entities, alias_records, alias_lookup = canonicalize_entities(entities or {})
                year = extract_paper_year(entities, sections.get("abstract", ""))
                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(
                        db, pid, chat_id=chat_id, entities=entities, paper_year=year
                    )
                    if alias_records:
                        await save_entity_aliases(db, chat_id, alias_records)

                # 2. Summarization (single-stage Ollama qwen3.5:4b)
                summaries = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="summarization",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"paper_analyses:{pid}:summaries",
                    fn=functools.partial(summarize_paper, sections, entities, model=model),
                    on_skip=functools.partial(_reload_field, pid, "summaries", {}),
                )
                summaries = summaries or {}
                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(db, pid, chat_id=chat_id, summaries=summaries)

                # 3. Critic + single unified faithfulness verification (fixes M-02, H-12)
                crit = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="critic",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"paper_analyses:{pid}:refined_summary",
                    fn=functools.partial(
                        critique_and_refine,
                        str(summaries.get("comprehensive") or ""),
                        entities,
                        rich_chunks,
                        model=model,
                    ),
                    on_skip=functools.partial(_reload_critic, pid),
                    non_fatal=True,
                )
                if crit:
                    async with AsyncSessionLocal() as db:
                        await update_paper_analysis(
                            db,
                            pid,
                            chat_id=chat_id,
                            refined_summary=crit.get("refined_summary"),
                            quality_score=crit.get("quality_score"),
                            critic_validated=crit.get("critic_validated"),
                            missing_entities=crit.get("missing_entities") or [],
                            faithfulness_score=crit.get("faithfulness_score"),
                            hallucination_score=crit.get("hallucination_score"),
                            hallucinated_sentences=crit.get("hallucinated_sentences") or [],
                            summary_sentence_support=crit.get("sentence_details") or [],
                        )

                # 4. Triple extraction — PERSIST RAW TRIPLES BEFORE CHECKPOINT SUCCESS (fixes H-13!)
                async def _extract_and_persist_triples(
                    _pid: str = pid,
                    _sections: dict[str, str] = sections,
                    _entities: dict[str, Any] = entities,
                    _lookup: dict[str, dict[str, Any]] = alias_lookup,
                ) -> list[dict[str, Any]]:
                    extracted = await extract_triples(
                        _sections, _entities, model=model, alias_lookup=_lookup
                    )
                    extracted = canonicalize_triples(extracted, _lookup)
                    async with AsyncSessionLocal() as db:
                        await save_triples(
                            db, _pid, chat_id, [{**t, "is_supported": None} for t in extracted]
                        )
                    return extracted

                raw_triples = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="triple_extraction",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"knowledge_triples:{pid}",
                    fn=_extract_and_persist_triples,
                    on_skip=functools.partial(_reload_triples, pid, supported_only=False),
                    non_fatal=True,
                )
                raw_triples = raw_triples or []

                # 5. Triple faithfulness verification
                async def _filter_and_persist_triples(
                    _pid: str = pid,
                    _entities: dict[str, Any] = entities,
                    _raw: list[dict[str, Any]] = raw_triples,
                    _chunks: list[dict[str, Any]] = rich_chunks,
                ) -> list[dict[str, Any]]:
                    known = [
                        str(e)
                        for k in ("models", "datasets", "metrics", "methods", "tasks")
                        for e in (_entities.get(k) or [])
                    ]
                    checked = await asyncio.to_thread(
                        filter_triples, _raw, _chunks, known_entities=known
                    )
                    async with AsyncSessionLocal() as db:
                        await save_triples(db, _pid, chat_id, checked)
                    return [t for t in checked if t.get("is_supported") is True]

                supported_triples = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="triple_filter",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"knowledge_triples:{pid}:supported",
                    fn=_filter_and_persist_triples,
                    on_skip=functools.partial(_reload_triples, pid, supported_only=True),
                    non_fatal=True,
                )
                supported_triples = supported_triples or []

                # 6. Knowledge graph build + offline sibling-reference cross-linking
                async def _build_graph(
                    _pid: str = pid,
                    _filename: str = str(paper.filename),
                    _entities: dict[str, Any] = entities,
                    _triples: list[dict[str, Any]] = supported_triples,
                    _lookup: dict[str, dict[str, Any]] = alias_lookup,
                ) -> bool:
                    def _sync_build() -> None:
                        neo = Neo4jService()
                        builder = GraphBuilder(neo4j=neo)
                        builder.build_sync(
                            chat_id=chat_id,
                            paper_id=_pid,
                            filename=clean_paper_title(_filename),
                            entities=_entities,
                            triples=_triples,
                            alias_lookup=_lookup,
                        )

                    await asyncio.to_thread(_sync_build)
                    return True

                await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="knowledge_graph",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"neo4j:{chat_id}:{pid}",
                    fn=_build_graph,
                    on_skip=lambda: _noop_bool(),
                    non_fatal=True,
                )

                async def _link_refs(_pid: str = pid) -> int:
                    async with AsyncSessionLocal() as db:
                        refs = await get_paper_references(db, _pid, chat_id=chat_id)
                        if not refs:
                            return 0
                        linked = link_local_papers(refs, chat_paper_meta, _pid)
                        await save_paper_references(db, _pid, chat_id, linked)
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
                        await asyncio.to_thread(
                            lambda: Neo4jService().create_citation_edges(chat_id, _pid, cites)
                        )
                    return len(cites)

                await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="local_references",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"paper_references:{pid}",
                    fn=_link_refs,
                    on_skip=lambda: _noop_int(),
                    non_fatal=True,
                )

                # 7. Single-paper gap detection: author-stated + graph-ranked + chat-scoped novelty
                async def _detect_and_score_gaps(
                    _pid: str = pid,
                    _entities: dict[str, Any] = entities,
                    _chunks: list[dict[str, Any]] = rich_chunks,
                    _lookup: dict[str, dict[str, Any]] = alias_lookup,
                ) -> dict[str, Any]:
                    async with AsyncSessionLocal() as db:
                        refs = await get_paper_references(db, _pid, chat_id=chat_id)
                        chat_rows = await get_chat_analyses(db, chat_id)
                    sib_summaries: list[dict[str, str]] = []
                    for r in chat_rows:
                        if str(r.id) == _pid:
                            continue
                        s_map: dict[str, Any] = r.summaries if isinstance(r.summaries, dict) else {}
                        s_txt = str(r.refined_summary or s_map.get("comprehensive") or "")
                        if s_txt:
                            sib_summaries.append(
                                {
                                    "filename": clean_paper_title(str(r.filename)),
                                    "summary": s_txt,
                                }
                            )
                    neo = await asyncio.to_thread(Neo4jService)
                    gap_res = await detect_paper_gaps(
                        chat_id,
                        _entities,
                        neo4j=neo,
                        chunks=_chunks,
                        references=refs,
                        sibling_summaries=sib_summaries,
                        alias_lookup=_lookup,
                        enable_workspace_novelty=settings.GAP_WORKSPACE_NOVELTY_ENABLED,
                        model=model,
                    )
                    unscored = [
                        g
                        for g in (gap_res.get("research_gaps") or [])
                        if g.get("evidence_score") is None
                    ]
                    if unscored:
                        scored = await asyncio.to_thread(score_gaps, unscored, _chunks)
                        by_gap = {str(g.get("gap") or ""): g for g in scored}
                        merged_gaps = [
                            by_gap.get(str(g.get("gap") or ""), g)
                            if g.get("evidence_score") is None
                            else g
                            for g in (gap_res.get("research_gaps") or [])
                        ]
                        gap_res["research_gaps"] = merged_gaps
                    else:
                        merged_gaps = list(gap_res.get("research_gaps") or [])
                    async with AsyncSessionLocal() as db:
                        await update_paper_analysis(
                            db,
                            _pid,
                            chat_id=chat_id,
                            missing_edges=gap_res["missing_edges"],
                            research_gaps=merged_gaps,
                            future_directions=gap_res["future_directions"],
                            novelty_score=gap_res["novelty_score"],
                        )
                    return gap_res

                gap_out = await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=pid,
                    stage_name="gap_detection",
                    fingerprint=pfp,
                    completed=p_done,
                    force=force,
                    output_pointer=f"paper_analyses:{pid}:research_gaps",
                    fn=_detect_and_score_gaps,
                    on_skip=functools.partial(_reload_gaps, pid),
                    non_fatal=True,
                )

                async with AsyncSessionLocal() as db:
                    await update_paper_analysis(
                        db, pid, chat_id=chat_id, analysis_status="completed"
                    )
                succeeded_ids.append(pid)
                per_paper_results[pid] = {
                    "entities": entities,
                    "summaries": summaries,
                    "triples": supported_triples,
                    "gaps": gap_out or {},
                }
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

        # Short-circuit cross-paper stages if zero papers succeeded (fixes M-01)
        if not succeeded_ids:
            await bump_chat_version(chat_id)
            return {"status": "failed", "succeeded": [], "errors": errors}

        # Sequential year-ordered graph evolution snapshots AFTER all Neo4j builds finish (fixes M-01)
        async with AsyncSessionLocal() as db:
            analyses = [
                p for p in await get_chat_analyses(db, chat_id) if str(p.id) in set(succeeded_ids)
            ]
        analyses_sorted = sorted(
            analyses, key=lambda p: (int(p.paper_year or 9999), str(p.created_at))
        )

        tracker = GraphEvolutionTracker()
        for p in analyses_sorted:
            async with AsyncSessionLocal() as db:
                try:
                    await tracker.record_snapshot(
                        db=db,
                        chat_id=chat_id,
                        paper_id=str(p.id),
                        paper_label=clean_paper_title(str(p.filename)),
                        paper_year=int(p.paper_year) if p.paper_year is not None else None,
                        research_gaps=list(p.research_gaps or []),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(f"[EVOLUTION] snapshot skipped for paper={p.id}: {exc}")

        # Cross-paper stages (only when >=1 succeeded, fingerprinted on sorted paper_ids + model!)
        comp_out = await _run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=None,
            stage_name="comparison",
            fingerprint=cross_fp,
            completed=completed_cross,
            force=force,
            output_pointer=f"paper_comparisons:{chat_id}",
            fn=lambda: compare_papers(analyses_sorted, model=model),
            on_skip=lambda: _noop_dict(),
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

        # Collect local linked bibliography across papers
        async with AsyncSessionLocal() as db:
            bib_rows: list[dict[str, Any]] = []
            for a in analyses_sorted:
                bib_rows.extend(await get_paper_references(db, str(a.id), chat_id=chat_id))

        cross_out: dict[str, Any] = {}
        if len(analyses_sorted) >= 2:
            paper_dicts: list[dict[str, Any]] = [
                {
                    "id": str(a.id),
                    "filename": clean_paper_title(str(a.filename)),
                    "entities": a.entities or {},
                }
                for a in analyses_sorted
            ]

            async def _run_cross_gaps() -> dict[str, Any]:
                neo = await asyncio.to_thread(Neo4jService)
                chat_summaries: list[dict[str, str]] = []
                for a in analyses_sorted:
                    s_map: dict[str, Any] = a.summaries if isinstance(a.summaries, dict) else {}
                    s_txt = str(a.refined_summary or s_map.get("comprehensive") or "")
                    if s_txt:
                        chat_summaries.append(
                            {
                                "filename": clean_paper_title(str(a.filename)),
                                "summary": s_txt,
                            }
                        )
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
                await _run_stage(
                    job_id=job_id,
                    chat_id=chat_id,
                    paper_id=None,
                    stage_name="cross_paper_gaps",
                    fingerprint=cross_fp,
                    completed=completed_cross,
                    force=force,
                    output_pointer=f"literature_reviews:{chat_id}:cross_gaps",
                    fn=_run_cross_gaps,
                    on_skip=lambda: _noop_dict(),
                    non_fatal=True,
                )
                or {}
            )

        rev_out = await _run_stage(
            job_id=job_id,
            chat_id=chat_id,
            paper_id=None,
            stage_name="literature_review",
            fingerprint=cross_fp,
            completed=completed_cross,
            force=force,
            output_pointer=f"literature_reviews:{chat_id}",
            fn=lambda: generate_literature_review(
                analyses_sorted, comparison=comp_out, bibliography=bib_rows[:40], model=model
            ),
            on_skip=lambda: _noop_dict(),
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
            from src.research_intelligence_system.knowledge_graph.graphrag import (
                detect_communities,
                export_chat_triples_for_graphrag,
                summarize_communities,
            )
            from src.research_intelligence_system.rag.vector_store import (
                async_upsert_community_summaries,
            )

            async def _build_community_summaries() -> int:
                triples = await asyncio.to_thread(export_chat_triples_for_graphrag, chat_id)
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

            await _run_stage(
                job_id=job_id,
                chat_id=chat_id,
                paper_id=None,
                stage_name="community_summaries",
                fingerprint=cross_fp,
                completed=completed_cross,
                force=force,
                output_pointer=f"qdrant:{chat_id}:communities",
                fn=_build_community_summaries,
                on_skip=lambda: _noop_int(),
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


async def _reload_field(pid: str, field: str, default: Any) -> Any:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        return getattr(row, field, default) if row else default


async def _reload_critic(pid: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        if not row:
            return {}
        return {
            "refined_summary": row.refined_summary,
            "quality_score": row.quality_score,
            "critic_validated": row.critic_validated,
            "missing_entities": row.missing_entities or [],
            "faithfulness_score": row.faithfulness_score,
            "hallucination_score": row.hallucination_score,
            "hallucinated_sentences": row.hallucinated_sentences or [],
            "sentence_details": row.summary_sentence_support or [],
        }


async def _reload_triples(pid: str, supported_only: bool) -> list[dict[str, Any]]:
    async with AsyncSessionLocal() as db:
        return await get_paper_triples(db, pid, supported_only=supported_only)


async def _reload_gaps(pid: str) -> dict[str, Any]:
    async with AsyncSessionLocal() as db:
        row = await get_paper_analysis(db, pid)
        if not row:
            return {}
        return {
            "missing_edges": row.missing_edges or [],
            "research_gaps": row.research_gaps or [],
            "future_directions": row.future_directions or [],
            "novelty_score": row.novelty_score or 0.0,
        }


async def _noop_bool() -> bool:
    return True


async def _noop_int() -> int:
    return 0


async def _noop_dict() -> dict[str, Any]:
    return {}
