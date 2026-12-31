"""Repository for PaperAnalysis, tables, figures, references, comparisons, and lit reviews."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import (
    LiteratureReview,
    PaperAnalysis,
    PaperComparison,
    PaperFigure,
    PaperReference,
    PaperTable,
)

_ALLOWED_PAPER_FIELDS: frozenset[str] = frozenset(
    {
        "filename",
        "file_hash",
        "file_size_bytes",
        "parser_used",
        "paper_year",
        "analysis_status",
        "failed_stages",
        "error_message",
        "entities",
        "summaries",
        "refined_summary",
        "quality_score",
        "critic_validated",
        "missing_entities",
        "faithfulness_score",
        "hallucination_score",
        "hallucinated_sentences",
        "summary_sentence_support",
        "missing_edges",
        "research_gaps",
        "future_directions",
        "novelty_score",
    }
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


async def get_paper_analysis(
    db: AsyncSession,
    paper_id: str,
    chat_id: str | None = None,
) -> PaperAnalysis | None:
    conds: list[Any] = [PaperAnalysis.id == uuid.UUID(str(paper_id))]
    if chat_id is not None:
        conds.append(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
    return (await db.execute(select(PaperAnalysis).where(*conds))).scalar_one_or_none()


async def get_paper_by_hash(
    db: AsyncSession,
    chat_id: str,
    file_hash: str,
) -> PaperAnalysis | None:
    stmt = select(PaperAnalysis).where(
        PaperAnalysis.chat_id == uuid.UUID(str(chat_id)),
        PaperAnalysis.file_hash == file_hash,
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def get_chat_analyses(db: AsyncSession, chat_id: str) -> list[PaperAnalysis]:
    stmt = (
        select(PaperAnalysis)
        .where(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
        .order_by(PaperAnalysis.created_at.asc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def count_chat_papers(db: AsyncSession, chat_id: str) -> int:
    stmt = select(func.count(PaperAnalysis.id)).where(
        PaperAnalysis.chat_id == uuid.UUID(str(chat_id))
    )
    return int((await db.execute(stmt)).scalar() or 0)


async def update_paper_analysis(
    db: AsyncSession,
    paper_id: str,
    *,
    chat_id: str | None = None,
    **kwargs: Any,
) -> None:
    invalid = set(kwargs) - _ALLOWED_PAPER_FIELDS
    if invalid:
        raise ValueError(f"Disallowed PaperAnalysis fields: {sorted(invalid)}")
    values = {**kwargs, "updated_at": _utcnow()}
    conds: list[Any] = [PaperAnalysis.id == uuid.UUID(str(paper_id))]
    if chat_id is not None:
        conds.append(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
    await db.execute(update(PaperAnalysis).where(*conds).values(**values))
    await db.commit()


async def delete_paper_analysis(db: AsyncSession, paper_id: str, chat_id: str) -> bool:
    paper = await get_paper_analysis(db, paper_id, chat_id=chat_id)
    if not paper:
        return False
    await db.delete(paper)
    await db.commit()
    return True


async def save_paper_tables(
    db: AsyncSession, paper_id: str, chat_id: str, tables: list[Any]
) -> None:
    pid = uuid.UUID(str(paper_id))
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(PaperTable).where(PaperTable.paper_id == pid))
    for tbl in tables:
        db.add(
            PaperTable(
                paper_id=pid,
                chat_id=cid,
                page=int(getattr(tbl, "page", 0)),
                caption=str(getattr(tbl, "caption", "") or ""),
                rows=list(getattr(tbl, "rows", None) or []),
                markdown=str(getattr(tbl, "markdown", "") or ""),
            )
        )
    await db.commit()


async def save_paper_figures(
    db: AsyncSession, paper_id: str, chat_id: str, figures: list[Any]
) -> None:
    pid = uuid.UUID(str(paper_id))
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(PaperFigure).where(PaperFigure.paper_id == pid))
    for fig in figures:
        db.add(
            PaperFigure(
                paper_id=pid,
                chat_id=cid,
                page=int(getattr(fig, "page", 0)),
                caption=str(getattr(fig, "caption", "") or ""),
                image_path=str(getattr(fig, "image_path", "") or ""),
                width=int(getattr(fig, "width", 0)),
                height=int(getattr(fig, "height", 0)),
                ocr_text=str(getattr(fig, "ocr_text", "") or ""),
            )
        )
    await db.commit()


async def save_paper_references(
    db: AsyncSession, paper_id: str, chat_id: str, refs: list[dict[str, Any]]
) -> None:
    pid = uuid.UUID(str(paper_id))
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(PaperReference).where(PaperReference.paper_id == pid))
    for ref in refs:
        linked = ref.get("linked_paper_id")
        db.add(
            PaperReference(
                paper_id=pid,
                chat_id=cid,
                raw_text=str(ref.get("raw_text") or ""),
                title=str(ref.get("title") or ""),
                authors=list(ref.get("authors") or []),
                year=ref.get("year"),
                doi=ref.get("doi"),
                arxiv_id=ref.get("arxiv_id"),
                linked_paper_id=uuid.UUID(str(linked)) if linked else None,
            )
        )
    await db.commit()


async def get_chat_tables_grouped(
    db: AsyncSession, chat_id: str
) -> dict[str, list[dict[str, Any]]]:
    rows = (
        (
            await db.execute(
                select(PaperTable)
                .where(PaperTable.chat_id == uuid.UUID(str(chat_id)))
                .order_by(PaperTable.page.asc())
            )
        )
        .scalars()
        .all()
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.paper_id), []).append(
            {
                "id": str(r.id),
                "page": r.page + 1,
                "caption": r.caption,
                "rows": r.rows,
                "markdown": r.markdown,
            }
        )
    return grouped


async def get_chat_figures_grouped(
    db: AsyncSession, chat_id: str
) -> dict[str, list[dict[str, Any]]]:
    rows = (
        (
            await db.execute(
                select(PaperFigure)
                .where(PaperFigure.chat_id == uuid.UUID(str(chat_id)))
                .order_by(PaperFigure.page.asc())
            )
        )
        .scalars()
        .all()
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.paper_id), []).append(
            {
                "id": str(r.id),
                "page": r.page + 1,
                "caption": r.caption,
                "width": r.width,
                "height": r.height,
                "ocr_text": r.ocr_text,
                "has_image": bool(r.image_path),
            }
        )
    return grouped


async def get_chat_references_grouped(
    db: AsyncSession, chat_id: str
) -> dict[str, list[dict[str, Any]]]:
    rows = (
        (
            await db.execute(
                select(PaperReference).where(PaperReference.chat_id == uuid.UUID(str(chat_id)))
            )
        )
        .scalars()
        .all()
    )
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.paper_id), []).append(
            {
                "id": str(r.id),
                "raw_text": r.raw_text,
                "title": r.title,
                "authors": r.authors or [],
                "year": r.year,
                "doi": r.doi,
                "arxiv_id": r.arxiv_id,
                "linked_paper_id": str(r.linked_paper_id) if r.linked_paper_id else None,
            }
        )
    return grouped


async def get_paper_figure_by_id(
    db: AsyncSession, chat_id: str, paper_id: str, figure_id: str
) -> PaperFigure | None:
    stmt = select(PaperFigure).where(
        PaperFigure.id == uuid.UUID(str(figure_id)),
        PaperFigure.paper_id == uuid.UUID(str(paper_id)),
        PaperFigure.chat_id == uuid.UUID(str(chat_id)),
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def get_paper_tables(
    db: AsyncSession, paper_id: str, chat_id: str | None = None
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperTable.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperTable.chat_id == uuid.UUID(str(chat_id)))
    rows = (
        (await db.execute(select(PaperTable).where(*conds).order_by(PaperTable.page.asc())))
        .scalars()
        .all()
    )
    return [
        {
            "id": str(r.id),
            "page": r.page + 1,
            "caption": r.caption,
            "rows": r.rows,
            "markdown": r.markdown,
        }
        for r in rows
    ]


async def get_paper_figures(
    db: AsyncSession, paper_id: str, chat_id: str | None = None
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperFigure.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperFigure.chat_id == uuid.UUID(str(chat_id)))
    rows = (
        (await db.execute(select(PaperFigure).where(*conds).order_by(PaperFigure.page.asc())))
        .scalars()
        .all()
    )
    return [
        {
            "id": str(r.id),
            "page": r.page + 1,
            "caption": r.caption,
            "image_path": r.image_path,
            "width": r.width,
            "height": r.height,
            "ocr_text": r.ocr_text,
        }
        for r in rows
    ]


async def get_paper_references(
    db: AsyncSession, paper_id: str, chat_id: str | None = None
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperReference.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperReference.chat_id == uuid.UUID(str(chat_id)))
    rows = (await db.execute(select(PaperReference).where(*conds))).scalars().all()
    return [
        {
            "id": str(r.id),
            "raw_text": r.raw_text,
            "title": r.title,
            "authors": r.authors or [],
            "year": r.year,
            "doi": r.doi,
            "arxiv_id": r.arxiv_id,
            "linked_paper_id": str(r.linked_paper_id) if r.linked_paper_id else None,
        }
        for r in rows
    ]


async def save_comparison(
    db: AsyncSession,
    chat_id: str,
    comparison_table: dict[str, Any],
    ranking: list[str],
    evolution_trends: str,
    positioning: str,
) -> PaperComparison:
    cid = uuid.UUID(str(chat_id))
    existing = (
        await db.execute(select(PaperComparison).where(PaperComparison.chat_id == cid))
    ).scalar_one_or_none()
    if existing:
        existing.comparison_table = comparison_table
        existing.ranking = list(ranking or [])
        existing.evolution_trends = evolution_trends
        existing.positioning = positioning
        existing.updated_at = _utcnow()
        await db.commit()
        await db.refresh(existing)
        return existing
    row = PaperComparison(
        chat_id=cid,
        comparison_table=comparison_table,
        ranking=list(ranking or []),
        evolution_trends=evolution_trends,
        positioning=positioning,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row


async def get_comparison(db: AsyncSession, chat_id: str) -> PaperComparison | None:
    return (
        await db.execute(
            select(PaperComparison).where(PaperComparison.chat_id == uuid.UUID(str(chat_id)))
        )
    ).scalar_one_or_none()


async def save_literature_review(
    db: AsyncSession,
    chat_id: str,
    *,
    themes: list[str],
    review_text: str,
    research_gaps_summary: str,
    future_directions: str,
    cross_paper_gaps: list[dict[str, Any]],
    cross_paper_novelty: float,
    field_insight: str,
    overall_quality: float,
    bibliography: list[dict[str, Any]] | None = None,
) -> LiteratureReview:
    cid = uuid.UUID(str(chat_id))
    existing = (
        await db.execute(select(LiteratureReview).where(LiteratureReview.chat_id == cid))
    ).scalar_one_or_none()
    if existing:
        existing.themes = list(themes or [])
        existing.review_text = review_text
        existing.research_gaps_summary = research_gaps_summary
        existing.future_directions = future_directions
        existing.cross_paper_gaps = list(cross_paper_gaps or [])
        existing.cross_paper_novelty = float(cross_paper_novelty)
        existing.field_insight = field_insight
        existing.overall_quality = float(overall_quality)
        existing.bibliography = list(bibliography or [])
        existing.updated_at = _utcnow()
        await db.commit()
        await db.refresh(existing)
        return existing
    row = LiteratureReview(
        chat_id=cid,
        themes=list(themes or []),
        review_text=review_text,
        research_gaps_summary=research_gaps_summary,
        future_directions=future_directions,
        cross_paper_gaps=list(cross_paper_gaps or []),
        cross_paper_novelty=float(cross_paper_novelty),
        field_insight=field_insight,
        overall_quality=float(overall_quality),
        bibliography=list(bibliography or []),
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return row


async def get_literature_review(db: AsyncSession, chat_id: str) -> LiteratureReview | None:
    return (
        await db.execute(
            select(LiteratureReview).where(LiteratureReview.chat_id == uuid.UUID(str(chat_id)))
        )
    ).scalar_one_or_none()
