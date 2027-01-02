"""Thin API router for PDF upload, analysis jobs, analysis retrieval, and figure/page serving."""

from __future__ import annotations

import asyncio
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.datastructures import UploadFile as StarletteUploadFile
from starlette.formparsers import MultiPartException

from api.deps import enforce_rate_limit, get_current_user, get_owned_chat
from src.paperloom.constants import MAX_MB
from src.paperloom.database.engine import get_db
from src.paperloom.database.repos.jobs import (
    create_job,
    get_active_job,
    get_job_stages,
    get_latest_job,
    list_chat_jobs,
    request_job_cancel,
)
from src.paperloom.database.repos.papers import (
    get_chat_paper_ids,
    get_paper_figures,
    get_paper_filename,
    get_paper_references,
    get_paper_tables,
    paper_exists,
)
from src.paperloom.pipeline.job_runner import signal_job_cancel
from src.paperloom.services.analysis_payload import build_analysis_payload
from src.paperloom.services.paper_service import (
    ANALYSIS_STATUS_MAP,
    PaperServiceError,
    _render_pdf_page_png,
    _resolve_paper_pdf_path,
    delete_paper_and_assets,
    read_paper_figure,
    redact_job_error,
    upload_paper_pdf,
)

router = APIRouter(prefix="/chats", tags=["papers"])


def _raise_http(exc: PaperServiceError) -> HTTPException:
    return HTTPException(status_code=exc.status_code, detail=exc.detail)


@router.post("/{chat_id}/upload")
async def upload_pdf(
    chat_id: uuid.UUID,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_upload", limit=15, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    cl_header = request.headers.get("content-length")
    if cl_header:
        try:
            content_length = int(cl_header)
        except ValueError:
            content_length = 0
        if content_length > (MAX_MB + 2) * 1024 * 1024:
            raise HTTPException(413, f"File exceeds {MAX_MB} MB.")
    try:
        form = await request.form(max_files=1, max_fields=1)
    except MultiPartException as exc:
        raise HTTPException(400, str(exc)) from exc
    try:
        upload = form.get("file")
        if not isinstance(upload, StarletteUploadFile):
            raise HTTPException(400, "Missing PDF file upload field 'file'.")
        return await upload_paper_pdf(db, chat_id, uid, upload)
    except PaperServiceError as exc:
        if exc.content is not None:
            return JSONResponse(status_code=exc.status_code, content=exc.content)
        raise _raise_http(exc) from exc
    finally:
        await form.close()


@router.get("/{chat_id}/status")
async def ingest_status(
    chat_id: uuid.UUID,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    jobs = await list_chat_jobs(db, cid, job_type="ingest", limit=20)
    paper_ids = await get_chat_paper_ids(db, cid)
    latest = jobs[0] if jobs else None

    if any(j.status in ("queued", "running") for j in jobs):
        mapped = "processing"
    elif latest and latest.status in ("failed", "cancelled"):
        mapped = "failed"
    elif paper_ids or (latest and latest.status == "succeeded"):
        mapped = "ready"
    else:
        mapped = "unknown"

    return {
        "status": mapped,
        "paper_ids": paper_ids,
        "error": redact_job_error(latest.error) if latest else None,
        "job_id": str(latest.id) if latest else None,
    }


@router.post("/{chat_id}/analyze")
async def trigger_analysis(
    chat_id: uuid.UUID,
    request: Request,
    resume: bool = Query(default=True),
    force: bool = Query(default=False),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_analyze", limit=10, window_seconds=60, subject=uid)
    chat = await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)

    if await get_active_job(db, cid, "ingest") is not None:
        raise HTTPException(400, "PDF still processing — please wait.")

    paper_ids = await get_chat_paper_ids(db, cid)
    if not paper_ids:
        raise HTTPException(400, "No papers found. Upload a PDF first.")

    if await get_active_job(db, cid, "analyze") is not None:
        raise HTTPException(409, "An analysis job is already running for this chat.")

    effective_resume = False if force else resume
    try:
        job = await create_job(
            db,
            chat_id=cid,
            job_type="analyze",
            payload={
                "paper_ids": paper_ids,
                "llm_id": chat.llm_id,
                "resume": effective_resume,
                "force": force,
            },
        )
    except IntegrityError as exc:
        await db.rollback()
        raise HTTPException(409, "An analysis job is already running for this chat.") from exc

    return {
        "status": "running",
        "paper_count": len(paper_ids),
        "job_id": str(job.id),
        "resume": effective_resume,
        "force": force,
    }


@router.post("/{chat_id}/analysis/cancel")
async def cancel_analysis(
    chat_id: uuid.UUID,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_cancel", limit=20, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    active = await get_active_job(db, str(chat_id), "analyze")
    if not active:
        raise HTTPException(404, "No active analysis job to cancel.")
    await request_job_cancel(db, str(active.id))
    await signal_job_cancel(str(active.id))
    return {
        "status": "cancelling" if active.status == "running" else active.status,
        "job_id": str(active.id),
    }


@router.get("/{chat_id}/analysis-status")
async def analysis_status(
    chat_id: uuid.UUID,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    latest_job = await get_latest_job(db, str(chat_id), "analyze")
    if latest_job is None:
        return {"status": "not_started", "error": None, "stages": []}
    stages = await get_job_stages(db, str(latest_job.id))
    job_status = str(latest_job.status)
    return {
        "status": ANALYSIS_STATUS_MAP.get(job_status, job_status),
        "job_status": job_status,
        "job_id": str(latest_job.id),
        "duration_ms": latest_job.duration_ms,
        "error": redact_job_error(latest_job.error),
        "stages": stages,
    }


@router.get("/{chat_id}/analysis")
async def get_analysis(
    chat_id: uuid.UUID,
    include_details: bool = Query(default=True),
    limit: int | None = Query(default=None, ge=1, le=50),
    offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    payload = await build_analysis_payload(
        db, str(chat_id), include_details=include_details, limit=limit, offset=offset
    )
    if payload is None:
        raise HTTPException(404, "No analysis found. Run analysis first.")
    return payload


@router.get("/{chat_id}/papers/{paper_id}/references")
async def get_paper_refs(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    limit: int | None = Query(default=None, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid, pid = str(chat_id), str(paper_id)
    if not await paper_exists(db, pid, chat_id=cid):
        raise HTTPException(404, "Paper not found.")
    refs = await get_paper_references(db, pid, chat_id=cid, limit=limit, offset=offset)
    linked = sum(1 for r in refs if r.get("linked_paper_id"))
    return {
        "paper_id": pid,
        "total": len(refs),
        "linked": linked,
        "limit": limit,
        "offset": offset,
        "references": refs,
    }


@router.get("/{chat_id}/papers/{paper_id}/tables")
async def get_paper_tables_route(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_tables", limit=60, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    cid, pid = str(chat_id), str(paper_id)
    if not await paper_exists(db, pid, chat_id=cid):
        raise HTTPException(404, "Paper not found.")
    tables = await get_paper_tables(db, pid, chat_id=cid, limit=limit, offset=offset)
    return {"paper_id": pid, "limit": limit, "offset": offset, "tables": tables}


@router.get("/{chat_id}/papers/{paper_id}/figures")
async def get_paper_figures_route(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_figures", limit=60, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    cid, pid = str(chat_id), str(paper_id)
    if not await paper_exists(db, pid, chat_id=cid):
        raise HTTPException(404, "Paper not found.")
    figs = await get_paper_figures(db, pid, chat_id=cid, limit=limit, offset=offset)
    public_figs = [
        {k: f[k] for k in ("id", "page", "caption", "width", "height", "ocr_text")}
        | {"has_image": bool(f.get("has_image"))}
        for f in figs
    ]
    return {"paper_id": pid, "limit": limit, "offset": offset, "figures": public_figs}


@router.delete("/{chat_id}/papers/{paper_id}")
async def remove_paper(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_delete", limit=20, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    try:
        return await delete_paper_and_assets(db, str(chat_id), str(paper_id))
    except PaperServiceError as exc:
        raise _raise_http(exc) from exc


@router.get("/{chat_id}/papers/{paper_id}/page/{page_number}.png")
async def get_paper_page_image(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    page_number: int,
    request: Request,
    highlight: str | None = Query(default=None, max_length=500),
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_page", limit=60, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    if page_number < 1:
        raise HTTPException(400, "Page number must be >= 1.")

    cid, pid = str(chat_id), str(paper_id)
    filename = await get_paper_filename(db, pid, chat_id=cid)
    if not filename:
        raise HTTPException(404, "Paper not found.")

    pdf_path = await asyncio.to_thread(_resolve_paper_pdf_path, cid, filename)
    if not pdf_path:
        raise HTTPException(404, "PDF file not found on disk.")

    try:
        png_bytes = await asyncio.to_thread(_render_pdf_page_png, pdf_path, page_number, highlight)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/{chat_id}/papers/{paper_id}/figures/{figure_id}.png")
async def get_paper_figure_image(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    figure_id: uuid.UUID,
    request: Request,
    user: dict[str, Any] = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    uid = str(user.get("sub") or "")
    await enforce_rate_limit(request, "paper_figure", limit=60, window_seconds=60, subject=uid)
    await get_owned_chat(db, chat_id, user)
    try:
        raw_bytes, media_type = await read_paper_figure(
            db, str(chat_id), str(paper_id), str(figure_id)
        )
    except PaperServiceError as exc:
        raise _raise_http(exc) from exc
    return Response(
        content=raw_bytes,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )
