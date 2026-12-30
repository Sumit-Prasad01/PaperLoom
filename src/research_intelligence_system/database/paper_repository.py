"""Scoped, batched async repository for paper analyses, tables, figures, refs, triples, graphs."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.database.models import (
    GraphSnapshot,
    KnowledgeTriple,
    LiteratureReview,
    PaperAnalysis,
    PaperComparison,
    PaperFigure,
    PaperReference,
    PaperTable,
)

# Explicit allowlist prevents arbitrary column overwrites via **kwargs (M-14)
_ALLOWED_PAPER_FIELDS: frozenset[str] = frozenset(
    {
        "filename",
        "file_hash",
        "paper_year",
        "analysis_status",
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
        "triples",
        "missing_edges",
        "research_gaps",
        "future_directions",
        "novelty_score",
        "references_raw",
    }
)


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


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


async def save_triples(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    triples: list[dict[str, Any]],
) -> None:
    """Replace paper triples atomically; keep PaperAnalysis.triples aligned to supported rows."""
    pid = uuid.UUID(str(paper_id))
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(KnowledgeTriple).where(KnowledgeTriple.paper_id == pid))

    supported: list[dict[str, Any]] = []
    for t in triples:
        is_sup = t.get("is_supported")
        row = KnowledgeTriple(
            paper_id=pid,
            chat_id=cid,
            subject=str(t.get("subject", ""))[:255],
            relation=str(t.get("relation", ""))[:100],
            object=str(t.get("object", ""))[:255],
            confidence=float(t.get("confidence", 1.0)),
            faithfulness_score=t.get("faithfulness_score"),
            is_supported=is_sup,
            rejected_reason=t.get("rejected_reason"),
        )
        db.add(row)
        if is_sup is True:
            supported.append(t)

    await db.execute(
        update(PaperAnalysis)
        .where(PaperAnalysis.id == pid, PaperAnalysis.chat_id == cid)
        .values(triples=supported, updated_at=_utcnow())
    )
    await db.commit()


async def get_paper_triples(
    db: AsyncSession,
    paper_id: str,
    supported_only: bool = True,
) -> list[dict[str, Any]]:
    conds: list[Any] = [KnowledgeTriple.paper_id == uuid.UUID(str(paper_id))]
    if supported_only:
        conds.append(KnowledgeTriple.is_supported.is_(True))
    rows = (await db.execute(select(KnowledgeTriple).where(*conds))).scalars().all()
    return [
        {
            "subject": r.subject,
            "relation": r.relation,
            "object": r.object,
            "confidence": r.confidence,
            "faithfulness_score": r.faithfulness_score,
            "is_supported": r.is_supported,
            "rejected_reason": r.rejected_reason,
        }
        for r in rows
    ]


async def save_references_raw(db: AsyncSession, paper_id: str, references_raw: str) -> None:
    await update_paper_analysis(db, paper_id, references_raw=references_raw)


async def save_paper_tables(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    tables: list[Any],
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
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    figures: list[Any],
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
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    refs: list[dict[str, Any]],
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


# ── Batched chat-level reads (eliminates N+1 in GET /analysis, fixes M-06) ────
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
    db: AsyncSession,
    chat_id: str,
    paper_id: str,
    figure_id: str,
) -> PaperFigure | None:
    """Direct single-row figure lookup (fixes L-05)."""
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


# ── Upsert comparison & literature review (no duplicate rows on re-analysis) ──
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
        existing.comparison_table = comparison_table  # type: ignore[assignment]
        existing.ranking = list(ranking or [])  # type: ignore[assignment]
        existing.evolution_trends = evolution_trends  # type: ignore[assignment]
        existing.positioning = positioning  # type: ignore[assignment]
        existing.updated_at = _utcnow()  # type: ignore[assignment]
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
        existing.themes = list(themes or [])  # type: ignore[assignment]
        existing.review_text = review_text  # type: ignore[assignment]
        existing.research_gaps_summary = research_gaps_summary  # type: ignore[assignment]
        existing.future_directions = future_directions  # type: ignore[assignment]
        existing.cross_paper_gaps = list(cross_paper_gaps or [])  # type: ignore[assignment]
        existing.cross_paper_novelty = float(cross_paper_novelty)  # type: ignore[assignment]
        existing.field_insight = field_insight  # type: ignore[assignment]
        existing.overall_quality = float(overall_quality)  # type: ignore[assignment]
        existing.bibliography = list(bibliography or [])  # type: ignore[assignment]
        existing.updated_at = _utcnow()  # type: ignore[assignment]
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


# ── Graph snapshots (upsert by (chat_id, paper_id)) ───────────────────────────
async def save_snapshot(
    db: AsyncSession,
    chat_id: str,
    paper_id: str,
    *,
    paper_year: int | None,
    paper_label: str,
    snapshot_order: int,
    node_count: int,
    edge_count: int,
    gap_count: int,
    node_delta: int,
    edge_delta: int,
    gap_delta: int,
    gaps_closed: int,
    gaps_opened: int,
    closure_rate: float,
    velocity: float,
    gap_keys: list[str],
    gaps_detail: list[dict[str, Any]],
) -> GraphSnapshot:
    cid = uuid.UUID(str(chat_id))
    pid = uuid.UUID(str(paper_id))
    existing = (
        await db.execute(
            select(GraphSnapshot).where(GraphSnapshot.chat_id == cid, GraphSnapshot.paper_id == pid)
        )
    ).scalar_one_or_none()
    if existing:
        existing.paper_year = paper_year  # type: ignore[assignment]
        existing.paper_label = paper_label[:255]  # type: ignore[assignment]
        existing.snapshot_order = int(snapshot_order)  # type: ignore[assignment]
        existing.node_count = int(node_count)  # type: ignore[assignment]
        existing.edge_count = int(edge_count)  # type: ignore[assignment]
        existing.gap_count = int(gap_count)  # type: ignore[assignment]
        existing.node_delta = int(node_delta)  # type: ignore[assignment]
        existing.edge_delta = int(edge_delta)  # type: ignore[assignment]
        existing.gap_delta = int(gap_delta)  # type: ignore[assignment]
        existing.gaps_closed = int(gaps_closed)  # type: ignore[assignment]
        existing.gaps_opened = int(gaps_opened)  # type: ignore[assignment]
        existing.closure_rate = float(closure_rate)  # type: ignore[assignment]
        existing.velocity = float(velocity)  # type: ignore[assignment]
        existing.gap_keys = list(gap_keys)  # type: ignore[assignment]
        existing.gaps_detail = list(gaps_detail)  # type: ignore[assignment]
        await db.commit()
        await db.refresh(existing)
        return existing

    snap = GraphSnapshot(
        chat_id=cid,
        paper_id=pid,
        paper_year=paper_year,
        paper_label=paper_label[:255],
        snapshot_order=int(snapshot_order),
        node_count=int(node_count),
        edge_count=int(edge_count),
        gap_count=int(gap_count),
        node_delta=int(node_delta),
        edge_delta=int(edge_delta),
        gap_delta=int(gap_delta),
        gaps_closed=int(gaps_closed),
        gaps_opened=int(gaps_opened),
        closure_rate=float(closure_rate),
        velocity=float(velocity),
        gap_keys=list(gap_keys),
        gaps_detail=list(gaps_detail),
    )
    db.add(snap)
    await db.commit()
    await db.refresh(snap)
    return snap


async def get_chat_snapshots(db: AsyncSession, chat_id: str) -> list[GraphSnapshot]:
    stmt = (
        select(GraphSnapshot)
        .where(GraphSnapshot.chat_id == uuid.UUID(str(chat_id)))
        .order_by(GraphSnapshot.snapshot_order.asc())
    )
    return list((await db.execute(stmt)).scalars().all())


async def save_entity_aliases(
    db: AsyncSession,
    chat_id: str,
    aliases: list[dict[str, Any]],
) -> int:
    """Upsert entity canonicalization alias records for a chat (Phase 18)."""
    if not aliases:
        return 0
    from src.research_intelligence_system.database.models import EntityAlias

    cid = uuid.UUID(str(chat_id))
    saved = 0
    for row in aliases:
        etype = str(row.get("entity_type") or "Entity")[:40]
        aname = str(row.get("alias_name") or "").strip()[:255]
        cname = str(row.get("canonical_name") or "").strip()[:255]
        if not aname or not cname or aname == cname:
            continue
        existing = (
            await db.execute(
                select(EntityAlias).where(
                    EntityAlias.chat_id == cid,
                    EntityAlias.entity_type == etype,
                    EntityAlias.alias_name == aname,
                )
            )
        ).scalar_one_or_none()
        if existing:
            existing.canonical_name = cname  # type: ignore[assignment]
            existing.confidence = float(row.get("confidence", 1.0))  # type: ignore[assignment]
            existing.method = str(row.get("method") or "exact_norm")[:40]  # type: ignore[assignment]
        else:
            db.add(
                EntityAlias(
                    chat_id=cid,
                    entity_type=etype,
                    alias_name=aname,
                    canonical_name=cname,
                    confidence=float(row.get("confidence", 1.0)),
                    method=str(row.get("method") or "exact_norm")[:40],
                )
            )
        saved += 1
    if saved:
        await db.commit()
    return saved


async def get_chat_entity_aliases(db: AsyncSession, chat_id: str) -> list[Any]:
    from src.research_intelligence_system.database.models import EntityAlias

    stmt = (
        select(EntityAlias)
        .where(EntityAlias.chat_id == uuid.UUID(str(chat_id)))
        .order_by(EntityAlias.entity_type.asc(), EntityAlias.canonical_name.asc())
    )
    return list((await db.execute(stmt)).scalars().all())
