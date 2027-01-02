"""Repository for PaperAnalysis CRUD (re-exports paper artifact/synthesis helpers)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import PaperAnalysis
from src.paperloom.database.repos.paper_artifacts import (
    get_chat_figures_grouped as get_chat_figures_grouped,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_chat_references_grouped as get_chat_references_grouped,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_chat_tables_grouped as get_chat_tables_grouped,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_comparison as get_comparison,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_literature_review as get_literature_review,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_paper_figure_by_id as get_paper_figure_by_id,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_paper_figure_image_path as get_paper_figure_image_path,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_paper_figures as get_paper_figures,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_paper_references as get_paper_references,
)
from src.paperloom.database.repos.paper_artifacts import (
    get_paper_tables as get_paper_tables,
)
from src.paperloom.database.repos.paper_artifacts import (
    save_comparison as save_comparison,
)
from src.paperloom.database.repos.paper_artifacts import (
    save_literature_review as save_literature_review,
)
from src.paperloom.database.repos.paper_artifacts import (
    save_paper_figures as save_paper_figures,
)
from src.paperloom.database.repos.paper_artifacts import (
    save_paper_references as save_paper_references,
)
from src.paperloom.database.repos.paper_artifacts import (
    save_paper_tables as save_paper_tables,
)

__all__ = [
    "count_chat_papers",
    "delete_paper_analysis",
    "get_chat_analyses",
    "get_chat_figures_grouped",
    "get_chat_paper_filenames",
    "get_chat_paper_ids",
    "get_chat_references_grouped",
    "get_chat_tables_grouped",
    "get_comparison",
    "get_literature_review",
    "get_paper_analysis",
    "get_paper_by_hash",
    "get_paper_figure_by_id",
    "get_paper_figure_image_path",
    "get_paper_filename",
    "get_paper_figures",
    "get_paper_references",
    "get_paper_tables",
    "paper_exists",
    "save_comparison",
    "save_literature_review",
    "save_paper_figures",
    "save_paper_references",
    "save_paper_tables",
    "update_paper_analysis",
]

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


async def get_chat_paper_ids(db: AsyncSession, chat_id: str) -> list[str]:
    stmt = (
        select(PaperAnalysis.id)
        .where(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
        .order_by(PaperAnalysis.created_at.asc())
    )
    return [str(pid) for pid in (await db.execute(stmt)).scalars().all()]


async def get_chat_paper_filenames(db: AsyncSession, chat_id: str) -> dict[str, str]:
    stmt = select(PaperAnalysis.id, PaperAnalysis.filename).where(
        PaperAnalysis.chat_id == uuid.UUID(str(chat_id))
    )
    return {str(pid): str(fname) for pid, fname in (await db.execute(stmt)).all() if fname}


async def get_paper_filename(
    db: AsyncSession, paper_id: str, chat_id: str | None = None
) -> str | None:
    conds: list[Any] = [PaperAnalysis.id == uuid.UUID(str(paper_id))]
    if chat_id is not None:
        conds.append(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
    val = (await db.execute(select(PaperAnalysis.filename).where(*conds))).scalar_one_or_none()
    return str(val) if val else None


async def paper_exists(db: AsyncSession, paper_id: str, chat_id: str | None = None) -> bool:
    conds: list[Any] = [PaperAnalysis.id == uuid.UUID(str(paper_id))]
    if chat_id is not None:
        conds.append(PaperAnalysis.chat_id == uuid.UUID(str(chat_id)))
    return (
        await db.execute(select(PaperAnalysis.id).where(*conds))
    ).scalar_one_or_none() is not None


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
