"""Repository for KnowledgeTriple (single source of truth) and EntityAlias (UPSERT)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import EntityAlias, KnowledgeTriple


async def save_triples(
    db: AsyncSession,
    paper_id: str,
    chat_id: str,
    triples: list[dict[str, Any]],
) -> None:
    """Replace all triples for a paper atomically inside knowledge_triples."""
    pid = uuid.UUID(str(paper_id))
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(KnowledgeTriple).where(KnowledgeTriple.paper_id == pid))
    for t in triples:
        db.add(
            KnowledgeTriple(
                paper_id=pid,
                chat_id=cid,
                subject=str(t.get("subject", ""))[:255],
                relation=str(t.get("relation", ""))[:100],
                object=str(t.get("object", ""))[:255],
                confidence=float(t.get("confidence", 1.0)),
                faithfulness_score=t.get("faithfulness_score"),
                is_supported=t.get("is_supported"),
                verified_override=t.get("verified_override"),
                rejected_reason=t.get("rejected_reason"),
            )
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
            "id": str(r.id),
            "subject": r.subject,
            "relation": r.relation,
            "object": r.object,
            "confidence": r.confidence,
            "faithfulness_score": r.faithfulness_score,
            "is_supported": r.is_supported,
            "verified_override": r.verified_override,
            "rejected_reason": r.rejected_reason,
        }
        for r in rows
    ]


async def get_chat_triples_grouped(
    db: AsyncSession,
    chat_id: str,
    supported_only: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    conds: list[Any] = [KnowledgeTriple.chat_id == uuid.UUID(str(chat_id))]
    if supported_only:
        conds.append(KnowledgeTriple.is_supported.is_(True))
    rows = (await db.execute(select(KnowledgeTriple).where(*conds))).scalars().all()
    grouped: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault(str(r.paper_id), []).append(
            {
                "id": str(r.id),
                "subject": r.subject,
                "relation": r.relation,
                "object": r.object,
                "confidence": r.confidence,
                "faithfulness_score": r.faithfulness_score,
                "is_supported": r.is_supported,
                "verified_override": r.verified_override,
                "rejected_reason": r.rejected_reason,
            }
        )
    return grouped


async def save_entity_aliases(
    db: AsyncSession,
    chat_id: str,
    aliases: list[dict[str, Any]],
) -> int:
    """Upsert entity canonicalization alias records in one batched ON CONFLICT statement."""
    if not aliases:
        return 0
    cid = uuid.UUID(str(chat_id))
    payloads: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for row in aliases:
        etype = str(row.get("entity_type") or "Entity")[:40]
        aname = str(row.get("alias_name") or "").strip()[:255]
        cname = str(row.get("canonical_name") or "").strip()[:255]
        if not aname or not cname or aname == cname:
            continue
        key = (etype, aname)
        if key in seen:
            continue
        seen.add(key)
        payloads.append(
            {
                "chat_id": cid,
                "entity_type": etype,
                "alias_name": aname,
                "canonical_name": cname,
                "confidence": float(row.get("confidence", 1.0)),
                "method": str(row.get("method") or "exact_norm")[:40],
            }
        )
    if not payloads:
        return 0

    stmt = pg_insert(EntityAlias).values(payloads)
    stmt = stmt.on_conflict_do_update(
        constraint="uq_entity_alias_chat_type_alias",
        set_={
            "canonical_name": stmt.excluded.canonical_name,
            "confidence": stmt.excluded.confidence,
            "method": stmt.excluded.method,
        },
    )
    await db.execute(stmt)
    await db.commit()
    return len(payloads)


async def get_chat_entity_aliases(db: AsyncSession, chat_id: str) -> list[EntityAlias]:
    stmt = (
        select(EntityAlias)
        .where(EntityAlias.chat_id == uuid.UUID(str(chat_id)))
        .order_by(EntityAlias.entity_type.asc(), EntityAlias.canonical_name.asc())
    )
    return list((await db.execute(stmt)).scalars().all())
