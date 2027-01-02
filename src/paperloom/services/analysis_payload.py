"""Shared workspace analysis payload builder used by paper_router and export_service."""

from __future__ import annotations

from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.config.settings import settings
from src.paperloom.database.repos.papers import (
    get_chat_analyses,
    get_chat_figures_grouped,
    get_chat_references_grouped,
    get_chat_tables_grouped,
    get_comparison,
    get_literature_review,
)
from src.paperloom.database.repos.snapshots import get_chat_snapshots
from src.paperloom.database.repos.triples import get_chat_triples_grouped
from src.paperloom.utils.text_utils import clean_paper_title


async def build_analysis_payload(
    db: AsyncSession,
    chat_id: str,
    include_details: bool = True,
    limit: int | None = None,
    offset: int = 0,
) -> dict[str, Any] | None:
    """Assemble chat analysis using batched repo reads and single-SoT knowledge_triples."""
    cid = str(chat_id)
    analyses = await get_chat_analyses(db, cid)
    if not analyses:
        return None

    total_papers = len(analyses)
    safe_offset = max(0, int(offset))
    sliced = (
        analyses[safe_offset:] if limit is None else analyses[safe_offset : safe_offset + limit]
    )

    comparison = await get_comparison(db, cid)
    lit_review = await get_literature_review(db, cid)
    snapshots = await get_chat_snapshots(db, cid)

    tables_by_paper: dict[str, list[dict[str, Any]]] = {}
    figs_by_paper: dict[str, list[dict[str, Any]]] = {}
    refs_by_paper: dict[str, list[dict[str, Any]]] = {}
    triples_by_paper: dict[str, list[dict[str, Any]]] = {}
    if include_details:
        tables_by_paper = await get_chat_tables_grouped(db, cid)
        figs_by_paper = await get_chat_figures_grouped(db, cid)
        refs_by_paper = await get_chat_references_grouped(db, cid)
        triples_by_paper = await get_chat_triples_grouped(db, cid, supported_only=True)

    paper_list: list[dict[str, Any]] = []
    for a in sliced:
        pid = str(a.id)
        item: dict[str, Any] = {
            "paper_id": pid,
            "filename": clean_paper_title(str(a.filename)),
            "stored_filename": a.filename,
            "file_size_bytes": int(a.file_size_bytes or 0),
            "parser_used": a.parser_used,
            "paper_year": a.paper_year,
            "status": a.analysis_status,
            "failed_stages": list(a.failed_stages or []),
            "error_message": (
                "Analysis failed. Check server logs for details."
                if settings.is_production and a.error_message
                else a.error_message
            ),
            "entities": a.entities or {},
            "summaries": a.summaries or {},
            "refined_summary": a.refined_summary or "",
            "quality_score": a.quality_score,
            "critic_validated": bool(a.critic_validated),
            "missing_entities": a.missing_entities or [],
            "research_gaps": a.research_gaps or [],
            "future_directions": a.future_directions or [],
            "novelty_score": a.novelty_score,
            "hallucination_score": a.hallucination_score,
            "faithfulness_score": a.faithfulness_score,
            "hallucinated_sentences": a.hallucinated_sentences or [],
            "summary_sentence_support": a.summary_sentence_support or [],
        }
        if include_details:
            refs = refs_by_paper.get(pid, [])
            linked_count = sum(1 for r in refs if r.get("linked_paper_id"))
            item["triples"] = triples_by_paper.get(pid, [])
            item["references"] = refs
            item["tables"] = tables_by_paper.get(pid, [])
            item["figures"] = figs_by_paper.get(pid, [])
            item["reference_stats"] = {"total": len(refs), "linked": linked_count}
        paper_list.append(item)

    evolution_curve = [
        {
            "order": s.snapshot_order,
            "paper_id": str(s.paper_id),
            "paper_label": s.paper_label or f"Paper {s.snapshot_order}",
            "year": s.paper_year or 0,
            "nodes": s.node_count or 0,
            "edges": s.edge_count or 0,
            "gaps": s.gap_count or 0,
            "node_delta": s.node_delta or 0,
            "edge_delta": s.edge_delta or 0,
            "gaps_closed": s.gaps_closed or 0,
            "gaps_opened": s.gaps_opened or 0,
            "closure_rate": float(s.closure_rate or 0.0),
            "velocity": float(s.velocity or 0.0),
        }
        for s in snapshots
    ]

    return {
        "papers": paper_list,
        "total_papers": total_papers,
        "limit": limit,
        "offset": safe_offset,
        "evolution": {"curve": evolution_curve},
        "comparison": (
            {
                "comparison_table": comparison.comparison_table or {},
                "ranking": comparison.ranking or [],
                "evolution_trends": comparison.evolution_trends or "",
                "positioning": comparison.positioning or "",
            }
            if comparison
            else {}
        ),
        "literature_review": (
            {
                "themes": lit_review.themes or [],
                "review_text": lit_review.review_text or "",
                "research_gaps_summary": lit_review.research_gaps_summary or "",
                "future_directions": lit_review.future_directions or "",
                "overall_quality": lit_review.overall_quality or 0.0,
                "bibliography": lit_review.bibliography or [],
            }
            if lit_review
            else {}
        ),
        "cross_paper_gaps": (
            {
                "gaps": lit_review.cross_paper_gaps or [],
                "field_insight": lit_review.field_insight or "",
                "novelty_score": lit_review.cross_paper_novelty or 0.0,
            }
            if lit_review
            else {}
        ),
    }
