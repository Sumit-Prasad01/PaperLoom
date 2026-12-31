"""PDF upload, analysis job lifecycle, batched analysis retrieval, and figure/page serving."""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import os
import re
import shutil
import uuid
from typing import Any

import aiofiles
from fastapi import APIRouter, Depends, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from api.deps import enforce_rate_limit, get_current_user, get_owned_chat
from src.research_intelligence_system.constants import (
    BASE_DIR,
    MAX_FILES_PER_CHAT,
    MAX_MB,
    MAX_USER_STORAGE_MB,
)
from src.research_intelligence_system.database.chat_repository import (
    get_chat,
    get_user_chats,
    update_chat_title,
)
from src.research_intelligence_system.database.database import get_db
from src.research_intelligence_system.database.job_repository import (
    create_job,
    finish_job,
    get_active_job,
    get_job_stages,
    get_latest_job,
    list_chat_jobs,
    request_job_cancel,
)
from src.research_intelligence_system.database.models import PaperAnalysis
from src.research_intelligence_system.database.paper_repository import (
    delete_paper_analysis,
    get_chat_analyses,
    get_chat_figures_grouped,
    get_chat_references_grouped,
    get_chat_snapshots,
    get_chat_tables_grouped,
    get_comparison,
    get_literature_review,
    get_paper_analysis,
    get_paper_figure_by_id,
    get_paper_references,
)
from src.research_intelligence_system.rag.retriever import invalidate_retriever_cache
from src.research_intelligence_system.rag.vector_store import (
    async_delete_by_paper,
    async_delete_communities,
    invalidate_search_cache,
)
from src.research_intelligence_system.services.redis_service import bump_chat_version
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import clean_paper_title
from src.research_intelligence_system.worker import enqueue_job, signal_job_cancel

logger = get_logger(__name__)
router = APIRouter(prefix="/chats", tags=["papers"])

_ANALYSIS_STATUS_MAP = {
    "queued": "running",
    "running": "running",
    "succeeded": "complete",
    "failed": "failed",
    "cancelled": "failed",
}


def _sanitize_filename(raw_name: str) -> str:
    base = os.path.basename((raw_name or "").replace("\\", "/"))
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    return cleaned[:180] or "document.pdf"


def _scan_dirs_bytes(base_dir: str, chat_ids: list[str]) -> int:
    total = 0
    for cid in chat_ids:
        chat_dir = os.path.join(base_dir, cid)
        if not os.path.isdir(chat_dir):
            continue
        for root, _dirs, files in os.walk(chat_dir):
            for name in files:
                try:
                    total += os.path.getsize(os.path.join(root, name))
                except OSError:
                    continue
    return total


async def _user_storage_bytes(db: AsyncSession, user_id: str) -> int:
    chats = await get_user_chats(db, user_id)
    chat_ids = [str(c.id) for c in chats]
    if not chat_ids:
        return 0
    return await asyncio.to_thread(_scan_dirs_bytes, BASE_DIR, chat_ids)


def _remove_file_sync(file_path: str) -> None:
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError as exc:
            logger.debug(f"[PAPER] failed removing {file_path}: {exc}")


def _remove_dir_sync(dir_path: str) -> None:
    if dir_path and os.path.isdir(dir_path):
        try:
            shutil.rmtree(dir_path)
        except OSError as exc:
            logger.warning(f"[PAPER] failed removing dir {dir_path}: {exc}")


def _resolve_paper_pdf_path(chat_id: str, filename: str) -> str | None:
    if not filename or "\x00" in filename:
        return None
    base_name = os.path.basename(filename.replace("\\", "/"))
    if not base_name or base_name in {".", ".."} or base_name != filename:
        return None
    base_real = os.path.realpath(BASE_DIR)
    chat_dir = os.path.realpath(os.path.join(base_real, str(chat_id)))
    if (
        os.path.commonpath([base_real, chat_dir]) != base_real
        or chat_dir == base_real
        or not os.path.isdir(chat_dir)
    ):
        return None
    candidate = os.path.realpath(os.path.join(chat_dir, base_name))
    if (
        os.path.commonpath([chat_dir, candidate]) == chat_dir
        and candidate != chat_dir
        and os.path.isfile(candidate)
    ):
        return candidate
    return None


def _render_pdf_page_png(pdf_path: str, page_number: int, highlight: str | None = None) -> bytes:
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        if page_number < 1 or page_number > len(doc):
            raise ValueError(f"Page {page_number} out of range (1..{len(doc)}).")
        page = doc[page_number - 1]
        if highlight:
            cleaned = " ".join(highlight.split())
            candidates = [cleaned[:180], cleaned[:80], cleaned[:45]]
            words = cleaned.split()
            if len(words) >= 6:
                candidates.append(" ".join(words[:6]))
            rects = []
            for frag in candidates:
                if len(frag) < 4:
                    continue
                rects = page.search_for(frag)
                if rects:
                    break
            for rect in rects[:8]:
                page.add_highlight_annot(rect)
        pix = page.get_pixmap(matrix=pymupdf.Matrix(1.5, 1.5), alpha=False)
        return pix.tobytes("png")


@router.post("/{chat_id}/upload")
async def upload_pdf(
    chat_id: uuid.UUID,
    request: Request,
    file: UploadFile = File(...),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await enforce_rate_limit(
        request, "chat_upload", limit=10, window_seconds=60, subject=str(user.get("sub") or "")
    )
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)

    orig_name = _sanitize_filename(file.filename or "document.pdf")
    if not orig_name.lower().endswith(".pdf"):
        raise HTTPException(400, "Only PDF files accepted.")

    existing_analyses = await get_chat_analyses(db, cid)
    if len(existing_analyses) >= MAX_FILES_PER_CHAT:
        raise HTTPException(400, f"Maximum PDFs per chat ({MAX_FILES_PER_CHAT}) reached.")
    used_bytes = await _user_storage_bytes(db, str(user["sub"]))
    quota_bytes = MAX_USER_STORAGE_MB * 1024 * 1024
    if used_bytes >= quota_bytes:
        raise HTTPException(413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded.")
    remaining_user_quota = quota_bytes - used_bytes

    max_bytes = MAX_MB * 1024 * 1024
    chat_dir = os.path.join(BASE_DIR, cid)
    await asyncio.to_thread(os.makedirs, chat_dir, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}_{orig_name}"
    file_path = os.path.join(chat_dir, safe_name)

    hasher = hashlib.sha256()
    total_bytes = 0
    header_checked = False
    try:
        async with aiofiles.open(file_path, "wb") as out_f:
            while True:
                chunk = await file.read(65536)
                if not chunk:
                    break
                if not header_checked:
                    if not chunk.startswith(b"%PDF-"):
                        raise HTTPException(400, "Invalid PDF file (missing %PDF- magic bytes).")
                    header_checked = True
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(413, f"File exceeds {MAX_MB} MB.")
                if total_bytes > remaining_user_quota:
                    raise HTTPException(
                        413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded."
                    )
                hasher.update(chunk)
                await out_f.write(chunk)

        if not header_checked:
            raise HTTPException(400, "Invalid PDF file (empty upload).")

        file_hash = hasher.hexdigest()
    except Exception:
        await asyncio.to_thread(_remove_file_sync, file_path)
        raise

    # Reserve PaperAnalysis atomically to prevent TOCTOU duplicate uploads (M-08)
    paper = PaperAnalysis(
        id=uuid.uuid4(),
        chat_id=chat_id,
        filename=safe_name,
        file_hash=file_hash,
        analysis_status="pending",
    )
    db.add(paper)
    try:
        await db.commit()
    except IntegrityError:
        await db.rollback()
        await asyncio.to_thread(_remove_file_sync, file_path)
        return JSONResponse(
            status_code=409,
            content={
                "detail": "This PDF has already been uploaded to this chat.",
                "duplicate": True,
            },
        )
    await db.refresh(paper)
    pid = str(paper.id)

    # Set chat title on first uploaded PDF only
    if not existing_analyses:
        chat_row = await get_chat(db, cid)
        if chat_row and (chat_row.title or "").strip() in ("", "New Chat"):
            await update_chat_title(db, cid, clean_paper_title(orig_name)[:100])

    job = await create_job(
        db,
        chat_id=cid,
        job_type="ingest",
        paper_id=pid,
        payload={
            "file_path": file_path,
            "source_filename": orig_name,
            "paper_id": pid,
            "file_hash": file_hash,
        },
    )
    try:
        await enqueue_job(str(job.id), "ingest")
    except Exception as exc:
        logger.error(f"[UPLOAD] Redis enqueue failed for job={job.id}: {exc}")
        await finish_job(db, str(job.id), "failed", error=f"Queue unavailable: {exc}")
        await delete_paper_analysis(db, pid, cid)
        await asyncio.to_thread(_remove_file_sync, file_path)
        raise HTTPException(503, "Job queue is temporarily unavailable.") from exc

    return {
        "status": "processing",
        "filename": clean_paper_title(orig_name),
        "stored_filename": safe_name,
        "paper_id": pid,
        "job_id": str(job.id),
    }


@router.get("/{chat_id}/status")
async def ingest_status(
    chat_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    jobs = await list_chat_jobs(db, cid, job_type="ingest", limit=20)
    analyses = await get_chat_analyses(db, cid)
    paper_ids = [str(a.id) for a in analyses]
    latest = jobs[0] if jobs else None

    if any(j.status in ("queued", "running") for j in jobs):
        mapped = "processing"
    elif latest and latest.status in ("failed", "cancelled"):
        # Surface latest failed upload explicitly (fixes M-11)
        mapped = "failed"
    elif paper_ids or (latest and latest.status == "succeeded"):
        mapped = "ready"
    else:
        mapped = "unknown"

    return {
        "status": mapped,
        "paper_ids": paper_ids,
        "error": (latest.error or None) if latest else None,
        "job_id": str(latest.id) if latest else None,
    }


@router.post("/{chat_id}/analyze")
async def trigger_analysis(
    chat_id: uuid.UUID,
    resume: bool = Query(default=True),
    force: bool = Query(default=False),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    chat = await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)

    if await get_active_job(db, cid, "ingest") is not None:
        raise HTTPException(400, "PDF still processing — please wait.")

    analyses = await get_chat_analyses(db, cid)
    paper_ids = [str(a.id) for a in analyses]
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

    try:
        await enqueue_job(str(job.id), "analyze")
    except Exception as exc:
        logger.error(f"[ANALYZE] Redis enqueue failed for job={job.id}: {exc}")
        await finish_job(db, str(job.id), "failed", error=f"Queue unavailable: {exc}")
        raise HTTPException(503, "Job queue is temporarily unavailable.") from exc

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
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    active = await get_active_job(db, cid, "analyze")
    if not active:
        raise HTTPException(404, "No active analysis job to cancel.")

    await request_job_cancel(db, str(active.id))
    try:
        await signal_job_cancel(str(active.id))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[CANCEL] Redis cancel flag failed (DB flag recorded): {exc}")
    return {
        "status": "cancelling" if active.status == "running" else active.status,
        "job_id": str(active.id),
    }


@router.get("/{chat_id}/analysis-status")
async def analysis_status(
    chat_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Read exclusively from consolidated `jobs` + `job_stages` (fixes H-02)."""
    await get_owned_chat(db, chat_id, user)
    latest_job = await get_latest_job(db, str(chat_id), "analyze")
    if latest_job is None:
        return {"status": "not_started", "error": None, "stages": []}

    stages = await get_job_stages(db, str(latest_job.id))
    job_status = str(latest_job.status)
    return {
        "status": _ANALYSIS_STATUS_MAP.get(job_status, job_status),
        "job_status": job_status,
        "job_id": str(latest_job.id),
        "duration_ms": latest_job.duration_ms,
        "error": latest_job.error or None,
        "stages": stages,
    }


@router.get("/{chat_id}/analysis")
async def get_analysis(
    chat_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Return full analysis using batched chat-scoped queries (3 queries vs 3N+4, M-06)."""
    await get_owned_chat(db, chat_id, user)
    cid = str(chat_id)
    analyses = await get_chat_analyses(db, cid)
    if not analyses:
        raise HTTPException(404, "No analysis found. Run analysis first.")

    comparison = await get_comparison(db, cid)
    lit_review = await get_literature_review(db, cid)
    tables_by_paper = await get_chat_tables_grouped(db, cid)
    figs_by_paper = await get_chat_figures_grouped(db, cid)
    refs_by_paper = await get_chat_references_grouped(db, cid)
    snapshots = await get_chat_snapshots(db, cid)

    paper_list: list[dict[str, Any]] = []
    for a in analyses:
        pid = str(a.id)
        refs = refs_by_paper.get(pid, [])
        linked_count = sum(1 for r in refs if r.get("linked_paper_id"))
        paper_list.append(
            {
                "paper_id": pid,
                "filename": clean_paper_title(str(a.filename)),
                "stored_filename": a.filename,
                "paper_year": a.paper_year,
                "status": a.analysis_status,
                "error_message": a.error_message,
                "entities": a.entities or {},
                "summaries": a.summaries or {},
                "refined_summary": a.refined_summary or "",
                "quality_score": a.quality_score,
                "critic_validated": bool(a.critic_validated),
                "missing_entities": a.missing_entities or [],
                "research_gaps": a.research_gaps or [],
                "future_directions": a.future_directions or [],
                "novelty_score": a.novelty_score,
                "triples": a.triples or [],
                "hallucination_score": a.hallucination_score,
                "faithfulness_score": a.faithfulness_score,
                "hallucinated_sentences": a.hallucinated_sentences or [],
                "summary_sentence_support": a.summary_sentence_support or [],
                "references": refs,
                "tables": tables_by_paper.get(pid, []),
                "figures": figs_by_paper.get(pid, []),
                "reference_stats": {
                    "total": len(refs),
                    "linked": linked_count,
                },
            }
        )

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


@router.get("/{chat_id}/papers/{paper_id}/references")
async def get_paper_refs(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid, pid = str(chat_id), str(paper_id)
    paper = await get_paper_analysis(db, pid, chat_id=cid)
    if not paper:
        raise HTTPException(404, "Paper not found.")
    refs = await get_paper_references(db, pid, chat_id=cid)
    linked = sum(1 for r in refs if r.get("linked_paper_id"))
    return {
        "paper_id": pid,
        "total": len(refs),
        "linked": linked,
        "references": refs,
    }


@router.delete("/{chat_id}/papers/{paper_id}")
async def remove_paper(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid, pid = str(chat_id), str(paper_id)

    if await get_active_job(db, cid, "ingest") or await get_active_job(db, cid, "analyze"):
        raise HTTPException(409, "Cannot delete a paper while an ingest or analysis job is active.")

    paper = await get_paper_analysis(db, pid, chat_id=cid)
    if not paper:
        raise HTTPException(404, "Paper not found.")

    pdf_path = await asyncio.to_thread(_resolve_paper_pdf_path, cid, str(paper.filename))
    figures_dir = os.path.join(BASE_DIR, cid, "figures", pid)

    ok = await delete_paper_analysis(db, pid, cid)
    if not ok:
        raise HTTPException(404, "Paper not found.")

    try:
        await async_delete_by_paper(pid, chat_id=cid)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] Qdrant cleanup failed for {pid}: {exc}")

    try:
        await async_delete_communities(cid)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] community cache cleanup failed for {cid}: {exc}")

    try:
        from src.research_intelligence_system.knowledge_graph.neo4j_service import Neo4jService

        await asyncio.to_thread(lambda: Neo4jService().delete_paper_graph(pid, chat_id=cid))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] Neo4j cleanup failed for {pid}: {exc}")

    invalidate_retriever_cache(cid)
    invalidate_search_cache(cid)
    await bump_chat_version(cid)

    if pdf_path:
        await asyncio.to_thread(_remove_file_sync, pdf_path)
    await asyncio.to_thread(_remove_dir_sync, figures_dir)
    return {"deleted": True, "paper_id": pid, "chat_id": cid}


@router.get("/{chat_id}/papers/{paper_id}/page/{page_number}.png")
async def get_paper_page_image(
    chat_id: uuid.UUID,
    paper_id: uuid.UUID,
    page_number: int,
    highlight: str | None = Query(default=None, max_length=500),
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    if page_number < 1:
        raise HTTPException(400, "Page number must be >= 1.")

    cid, pid = str(chat_id), str(paper_id)
    paper = await get_paper_analysis(db, pid, chat_id=cid)
    if not paper:
        raise HTTPException(404, "Paper not found.")

    pdf_path = await asyncio.to_thread(_resolve_paper_pdf_path, cid, str(paper.filename))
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
    user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    await get_owned_chat(db, chat_id, user)
    cid, pid, fid = str(chat_id), str(paper_id), str(figure_id)

    target = await get_paper_figure_by_id(db, cid, pid, fid)
    if not target or not target.image_path:
        raise HTTPException(404, "Figure image not found.")

    def _read_figure() -> tuple[bytes, str] | None:
        allowed_root = os.path.realpath(os.path.join(BASE_DIR, cid))
        resolved = os.path.realpath(str(target.image_path))
        if not resolved.startswith(allowed_root + os.sep) or not os.path.isfile(resolved):
            return None
        with open(resolved, "rb") as fh:
            data = fh.read()
        media_type, _ = mimetypes.guess_type(resolved)
        return data, media_type or "image/png"

    result = await asyncio.to_thread(_read_figure)
    if result is None:
        raise HTTPException(404, "Figure file not found on disk.")
    raw_bytes, media_type = result
    return Response(
        content=raw_bytes,
        media_type=media_type,
        headers={"Cache-Control": "private, max-age=3600"},
    )
