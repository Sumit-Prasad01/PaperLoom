"""Repository for GraphSnapshot rows (deterministic upsert + full-chat rebuild)."""

from __future__ import annotations

import uuid
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.database.models import GraphSnapshot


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
        existing.paper_year = paper_year
        existing.paper_label = paper_label[:255]
        existing.snapshot_order = int(snapshot_order)
        existing.node_count = int(node_count)
        existing.edge_count = int(edge_count)
        existing.gap_count = int(gap_count)
        existing.node_delta = int(node_delta)
        existing.edge_delta = int(edge_delta)
        existing.gap_delta = int(gap_delta)
        existing.gaps_closed = int(gaps_closed)
        existing.gaps_opened = int(gaps_opened)
        existing.closure_rate = float(closure_rate)
        existing.velocity = float(velocity)
        existing.gap_keys = list(gap_keys)
        existing.gaps_detail = list(gaps_detail)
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


async def replace_chat_snapshots(
    db: AsyncSession,
    chat_id: str,
    rows: list[dict[str, Any]],
) -> list[GraphSnapshot]:
    """Atomically replace all evolution snapshots for a chat with deterministic order."""
    cid = uuid.UUID(str(chat_id))
    await db.execute(delete(GraphSnapshot).where(GraphSnapshot.chat_id == cid))
    created: list[GraphSnapshot] = []
    for item in rows:
        snap = GraphSnapshot(
            chat_id=cid,
            paper_id=uuid.UUID(str(item["paper_id"])),
            paper_year=item.get("paper_year"),
            paper_label=str(item.get("paper_label") or "")[:255],
            snapshot_order=int(item["snapshot_order"]),
            node_count=int(item["node_count"]),
            edge_count=int(item["edge_count"]),
            gap_count=int(item["gap_count"]),
            node_delta=int(item["node_delta"]),
            edge_delta=int(item["edge_delta"]),
            gap_delta=int(item["gap_delta"]),
            gaps_closed=int(item["gaps_closed"]),
            gaps_opened=int(item["gaps_opened"]),
            closure_rate=float(item["closure_rate"]),
            velocity=float(item["velocity"]),
            gap_keys=list(item.get("gap_keys") or []),
            gaps_detail=list(item.get("gaps_detail") or []),
        )
        db.add(snap)
        created.append(snap)
    await db.commit()
    return created


async def get_chat_snapshots(db: AsyncSession, chat_id: str) -> list[GraphSnapshot]:
    stmt = (
        select(GraphSnapshot)
        .where(GraphSnapshot.chat_id == uuid.UUID(str(chat_id)))
        .order_by(GraphSnapshot.snapshot_order.asc())
    )
    return list((await db.execute(stmt)).scalars().all())
