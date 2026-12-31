"""Server-side export and bibliography import endpoints (zero client-side src imports)."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Path, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import get_current_user, get_owned_chat
from src.paperloom.database.engine import get_db
from src.paperloom.services.analysis_payload import build_analysis_payload
from src.paperloom.services.export_service import (
    build_export_artifact,
    parse_bibliography_import,
)

router = APIRouter(prefix="/chats", tags=["export"])

_ALLOWED_FORMATS = frozenset(
    {"zip", "bibtex", "ris", "markdown", "docx", "latex", "graphml", "json"}
)


class BibliographyImportRequest(BaseModel):
    filename: str = Field(default="references.bib", max_length=255)
    content: str = Field(..., min_length=1, max_length=2_000_000)


@router.get("/{chat_id}/export/{fmt}")
async def export_workspace(
    chat_id: uuid.UUID,
    fmt: str = Path(..., description="Export format"),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    fmt_l = fmt.strip().lower()
    if fmt_l not in _ALLOWED_FORMATS:
        raise HTTPException(400, f"Unsupported export format. Allowed: {sorted(_ALLOWED_FORMATS)}")
    await get_owned_chat(db, chat_id, user)
    analysis = await build_analysis_payload(db, str(chat_id))
    if not analysis:
        raise HTTPException(404, "No analysis found. Run analysis first.")
    data, media_type, fname = await asyncio.to_thread(build_export_artifact, analysis, fmt_l)
    return Response(
        content=data,
        media_type=media_type,
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.post("/{chat_id}/bibliography/import")
async def import_bibliography(
    chat_id: uuid.UUID,
    req: BibliographyImportRequest,
    limit: int = Query(default=200, ge=1, le=500),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    items = await asyncio.to_thread(parse_bibliography_import, req.filename, req.content)
    return {"count": len(items), "items": items[:limit]}
