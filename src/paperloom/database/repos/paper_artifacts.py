"""Repository for paper tables, figures, references, comparisons, and literature reviews."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import (
    LiteratureReview,
    PaperComparison,
    PaperFigure,
    PaperReference,
    PaperTable,
)


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _paginate(stmt: Any, limit: int | None, offset: int) -> Any:
    if offset > 0:
        stmt = stmt.offset(offset)
    return stmt.limit(limit) if limit is not None else stmt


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
    has_image_expr = PaperFigure.image_path.is_not(None) & (PaperFigure.image_path != "")
    stmt = (
        select(
            PaperFigure.id,
            PaperFigure.paper_id,
            PaperFigure.page,
            PaperFigure.caption,
            PaperFigure.ocr_text,
            PaperFigure.width,
            PaperFigure.height,
            has_image_expr.label("has_image"),
        )
        .where(PaperFigure.chat_id == uuid.UUID(str(chat_id)))
        .order_by(PaperFigure.page.asc())
    )
    rows = (await db.execute(stmt)).all()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for fid, pid, page, caption, ocr_text, width, height, has_image in rows:
        grouped.setdefault(str(pid), []).append(
            {
                "id": str(fid),
                "page": page + 1,
                "caption": caption or "",
                "ocr_text": ocr_text or "",
                "width": width,
                "height": height,
                "has_image": bool(has_image),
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


async def get_paper_figure_image_path(
    db: AsyncSession, chat_id: str, paper_id: str, figure_id: str
) -> str | None:
    stmt = select(PaperFigure.image_path).where(
        PaperFigure.id == uuid.UUID(str(figure_id)),
        PaperFigure.paper_id == uuid.UUID(str(paper_id)),
        PaperFigure.chat_id == uuid.UUID(str(chat_id)),
    )
    val = (await db.execute(stmt)).scalar_one_or_none()
    return str(val) if val else None


async def get_paper_tables(
    db: AsyncSession,
    paper_id: str,
    chat_id: str | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperTable.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperTable.chat_id == uuid.UUID(str(chat_id)))
    stmt = select(PaperTable).where(*conds).order_by(PaperTable.page.asc(), PaperTable.id.asc())
    rows = (await db.execute(_paginate(stmt, limit, offset))).scalars().all()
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
    db: AsyncSession,
    paper_id: str,
    chat_id: str | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperFigure.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperFigure.chat_id == uuid.UUID(str(chat_id)))
    stmt = select(PaperFigure).where(*conds).order_by(PaperFigure.page.asc(), PaperFigure.id.asc())
    rows = (await db.execute(_paginate(stmt, limit, offset))).scalars().all()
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
    db: AsyncSession,
    paper_id: str,
    chat_id: str | None = None,
    *,
    limit: int | None = None,
    offset: int = 0,
) -> list[dict[str, Any]]:
    conds: list[Any] = [PaperReference.paper_id == uuid.UUID(str(paper_id))]
    if chat_id:
        conds.append(PaperReference.chat_id == uuid.UUID(str(chat_id)))
    stmt = select(PaperReference).where(*conds).order_by(PaperReference.id.asc())
    rows = (await db.execute(_paginate(stmt, limit, offset))).scalars().all()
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
