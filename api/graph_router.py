"""Knowledge graph & evolution API endpoints."""

from __future__ import annotations

import asyncio
import uuid
from typing import Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from neo4j.exceptions import ServiceUnavailable
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import get_current_user, get_owned_chat
from api.schemas import (
    EvolutionPoint,
    GraphEvolutionResponse,
    GraphResponse,
    PersistentGapItem,
    PersistentGapsResponse,
    VelocityStats,
)
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.database.paper_repository import (
    get_chat_analyses,
    get_chat_snapshots,
)
from src.research_intelligence_system.knowledge_graph.graph_evolution_tracker import (
    GraphEvolutionTracker,
)
from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import clean_paper_title

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["graph"])


async def _paper_name_map(db: AsyncSession, chat_id: str) -> Dict[str, str]:
    analyses = await get_chat_analyses(db, chat_id)
    return {str(a.id): clean_paper_title(str(a.filename)) for a in analyses if a.filename}


def _fetch_graph_sync(
    chat_id: str,
    paper_id: Optional[str],
    min_confidence: Optional[float],
    limit: int,
    include_citations: bool = True,
) -> Dict:
    return Neo4jService().get_chat_graph(
        chat_id=chat_id,
        paper_id=paper_id,
        min_confidence=min_confidence,
        limit=limit,
        include_citations=include_citations,
    )


@router.get("/{chat_id}/graph", response_model=GraphResponse)
async def get_graph(
    chat_id: uuid.UUID,
    paper_id: Optional[uuid.UUID] = Query(default=None),
    min_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    limit: int = Query(default=300, ge=1, le=1000),
    include_citations: bool = Query(default=True),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    try:
        data = await asyncio.to_thread(
            _fetch_graph_sync,
            str(chat_id),
            str(paper_id) if paper_id else None,
            min_confidence,
            limit,
            include_citations,
        )
    except ServiceUnavailable as exc:
        logger.warning(f"[GRAPH API] Neo4j unavailable: {exc}")
        raise HTTPException(503, "Graph database is temporarily unavailable.")
    except Exception as exc:
        logger.error(f"[GRAPH API] failed for chat_id={chat_id}: {exc}")
        raise HTTPException(500, "Failed to query knowledge graph.")
    return GraphResponse(**data)


@router.get("/{chat_id}/graph/evolution", response_model=GraphEvolutionResponse)
async def get_graph_evolution(
    chat_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    snapshots = await get_chat_snapshots(db, cid)
    paper_names = await _paper_name_map(db, cid)
    curve = GraphEvolutionTracker.get_evolution_curve(snapshots, paper_names=paper_names)
    velocity_stats = GraphEvolutionTracker.get_velocity_stats(snapshots)
    return GraphEvolutionResponse(
        curve=[EvolutionPoint(**pt) for pt in curve],
        velocity_stats=VelocityStats(**velocity_stats),
        snapshot_count=len(snapshots),
    )


@router.get("/{chat_id}/graph/persistent-gaps", response_model=PersistentGapsResponse)
async def get_persistent_gaps(
    chat_id: uuid.UUID,
    min_appearances: int = Query(default=2, ge=1, le=100),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    snapshots = await get_chat_snapshots(db, cid)
    paper_names = await _paper_name_map(db, cid)
    gaps = GraphEvolutionTracker.get_persistent_gaps(
        snapshots,
        min_appearances=min_appearances,
        paper_names=paper_names,
    )
    return PersistentGapsResponse(
        gaps=[PersistentGapItem(**g) for g in gaps],
        snapshot_count=len(snapshots),
        min_appearances=min_appearances,
    )
