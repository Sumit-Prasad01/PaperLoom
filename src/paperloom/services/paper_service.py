"""Paper upload, quota locking, path resolution, rendering, and asset deletion service."""

from __future__ import annotations

import asyncio
import hashlib
import mimetypes
import os
import re
import shutil
import uuid
from typing import Any, Protocol

from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.paperloom.config.settings import settings
from src.paperloom.constants import BASE_DIR, MAX_FILES_PER_CHAT, MAX_MB, MAX_USER_STORAGE_MB
from src.paperloom.database.models import Chat, PaperAnalysis
from src.paperloom.database.repos.jobs import create_job, get_active_job
from src.paperloom.database.repos.papers import (
    count_chat_papers,
    delete_paper_analysis,
    get_paper_figure_image_path,
    get_paper_filename,
)
from src.paperloom.database.repos.workspaces import get_chat, update_chat_title
from src.paperloom.rag.retriever import invalidate_retriever_cache
from src.paperloom.rag.vector_store import (
    async_delete_by_paper,
    async_delete_communities,
    invalidate_search_cache,
)
from src.paperloom.services.redis_service import bump_chat_version
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.text_utils import clean_paper_title

logger = get_logger(__name__)

ANALYSIS_STATUS_MAP = {
    "queued": "running",
    "running": "running",
    "succeeded": "complete",
    "partial": "partial",
    "failed": "failed",
    "cancelled": "failed",
}
_ALLOWED_IMAGE_MEDIA_TYPES: frozenset[str] = frozenset({"image/png", "image/jpeg", "image/webp"})


class AsyncReadableFile(Protocol):
    filename: str | None

    async def read(self, size: int = -1) -> bytes: ...


class PaperServiceError(Exception):
    """Domain error carrying HTTP status code and optional structured body."""

    def __init__(
        self, status_code: int, detail: str, content: dict[str, Any] | None = None
    ) -> None:
        super().__init__(detail)
        self.status_code, self.detail, self.content = status_code, detail, content


def redact_job_error(error: str | None) -> str | None:
    if not error:
        return None
    return "Job failed. Check server logs for details." if settings.is_production else error


def _sanitize_filename(raw_name: str) -> str:
    base = os.path.basename((raw_name or "").replace("\\", "/"))
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    return cleaned[:180] or "document.pdf"


def _is_postgres_session(db: AsyncSession) -> bool:
    get_bind = getattr(db, "get_bind", None)
    if not callable(get_bind):
        return False
    try:
        bind = get_bind()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[PAPER] dialect probe skipped: {exc}")
        return False
    dialect = getattr(bind, "dialect", None)
    return getattr(dialect, "name", None) == "postgresql"


async def _acquire_user_upload_lock(db: AsyncSession, user_id: str) -> None:
    if not _is_postgres_session(db):
        return
    key = int.from_bytes(
        hashlib.sha256(f"paper_upload:{user_id}".encode()).digest()[:8],
        byteorder="big",
        signed=True,
    )
    try:
        await db.execute(text("SELECT pg_advisory_xact_lock(:k)"), {"k": key})
    except Exception as exc:
        logger.error(f"[PAPER] advisory lock failed for user_id={user_id}: {exc}")
        raise


async def _user_storage_bytes(db: AsyncSession, user_id: str) -> int:
    stmt = (
        select(func.coalesce(func.sum(PaperAnalysis.file_size_bytes), 0))
        .join(Chat, PaperAnalysis.chat_id == Chat.id)
        .where(Chat.user_id == uuid.UUID(str(user_id)))
    )
    return int((await db.execute(stmt)).scalar() or 0)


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


def _anchored_path(root: str, *parts: str) -> str | None:
    if any(not p or "\x00" in p for p in parts):
        return None
    root_real = os.path.realpath(root)
    candidate = os.path.realpath(os.path.join(root_real, *parts))
    try:
        inside = os.path.commonpath([root_real, candidate]) == root_real
    except ValueError:
        return None
    if not inside or candidate == root_real:
        return None
    return candidate


def _resolve_paper_pdf_path(chat_id: str, filename: str) -> str | None:
    if not filename or "\x00" in filename:
        return None
    base_name = os.path.basename(filename.replace("\\", "/"))
    if not base_name or base_name in {".", ".."} or base_name != filename:
        return None
    chat_dir = _anchored_path(BASE_DIR, str(chat_id))
    if not chat_dir or not os.path.isdir(chat_dir):
        return None
    candidate = _anchored_path(chat_dir, base_name)
    return candidate if candidate and os.path.isfile(candidate) else None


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


async def upload_paper_pdf(
    db: AsyncSession, chat_id: uuid.UUID, user_id: str, file: AsyncReadableFile
) -> dict[str, Any]:
    cid = str(chat_id)
    orig_name = _sanitize_filename(file.filename or "document.pdf")
    if not orig_name.lower().endswith(".pdf"):
        raise PaperServiceError(400, "Only PDF files are accepted.")
    chat_dir = _anchored_path(BASE_DIR, cid)
    if not chat_dir:
        raise PaperServiceError(400, "Invalid chat storage path.")
    # Cheap unlocked fast-fail before streaming to disk (re-checked atomically under lock below).
    if await count_chat_papers(db, cid) >= MAX_FILES_PER_CHAT:
        raise PaperServiceError(400, f"Maximum {MAX_FILES_PER_CHAT} PDFs per chat.")
    if await _user_storage_bytes(db, user_id) >= MAX_USER_STORAGE_MB * 1024 * 1024:
        raise PaperServiceError(413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded.")
    await asyncio.to_thread(os.makedirs, chat_dir, exist_ok=True)
    safe_name = f"{uuid.uuid4().hex}_{orig_name}"
    file_path = os.path.join(chat_dir, safe_name)
    max_bytes = MAX_MB * 1024 * 1024
    hasher = hashlib.sha256()
    total_bytes = 0
    header_checked = False
    out_f = await asyncio.to_thread(open, file_path, "wb")
    try:
        while chunk := await file.read(65536):
            if not header_checked:
                if not chunk.startswith(b"%PDF-"):
                    raise PaperServiceError(400, "Invalid PDF file (missing %PDF- magic bytes).")
                header_checked = True
            total_bytes += len(chunk)
            if total_bytes > max_bytes:
                raise PaperServiceError(413, f"File exceeds {MAX_MB} MB.")
            hasher.update(chunk)
            await asyncio.to_thread(out_f.write, chunk)
        if not header_checked:
            raise PaperServiceError(400, "Invalid PDF file (empty upload).")
        file_hash = hasher.hexdigest()
    except BaseException:
        await asyncio.to_thread(out_f.close)
        await asyncio.to_thread(_remove_file_sync, file_path)
        raise
    else:
        await asyncio.to_thread(out_f.close)

    # Acquire per-user advisory lock only after streaming finishes so slow uploads never pin a txn.
    paper = PaperAnalysis(
        id=uuid.uuid4(),
        chat_id=chat_id,
        filename=safe_name,
        file_hash=file_hash,
        file_size_bytes=total_bytes,
        analysis_status="pending",
    )
    try:
        await _acquire_user_upload_lock(db, user_id)
        paper_count = await count_chat_papers(db, cid)
        if paper_count >= MAX_FILES_PER_CHAT:
            raise PaperServiceError(400, f"Maximum {MAX_FILES_PER_CHAT} PDFs per chat.")
        used_bytes = await _user_storage_bytes(db, user_id)
        remaining_quota = max(0, MAX_USER_STORAGE_MB * 1024 * 1024 - used_bytes)
        if total_bytes > remaining_quota:
            raise PaperServiceError(413, f"User storage quota ({MAX_USER_STORAGE_MB} MB) exceeded.")
        db.add(paper)
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        await asyncio.to_thread(_remove_file_sync, file_path)
        dup_msg = "This PDF has already been uploaded to this chat."
        raise PaperServiceError(409, dup_msg, {"detail": dup_msg, "duplicate": True}) from exc
    except BaseException:
        await db.rollback()
        await asyncio.to_thread(_remove_file_sync, file_path)
        raise
    await db.refresh(paper)
    pid = str(paper.id)
    try:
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
    except Exception:
        await db.rollback()
        try:
            await delete_paper_analysis(db, pid, cid)
        except Exception as cleanup_exc:  # noqa: BLE001
            logger.warning(f"[PAPER] rollback delete failed for paper_id={pid}: {cleanup_exc}")
        await asyncio.to_thread(_remove_file_sync, file_path)
        raise
    if paper_count == 0:
        chat_row = await get_chat(db, cid)
        if chat_row and (chat_row.title or "").strip() in ("", "New Chat"):
            await update_chat_title(db, cid, clean_paper_title(orig_name)[:100])
    return {
        "status": "processing",
        "filename": clean_paper_title(orig_name),
        "stored_filename": safe_name,
        "paper_id": pid,
        "job_id": str(job.id),
    }


async def delete_paper_and_assets(db: AsyncSession, chat_id: str, paper_id: str) -> dict[str, Any]:
    if await get_active_job(db, chat_id, "ingest") or await get_active_job(db, chat_id, "analyze"):
        raise PaperServiceError(
            409, "Cannot delete a paper while an ingest or analysis job is active."
        )

    filename = await get_paper_filename(db, paper_id, chat_id=chat_id)
    if not filename:
        raise PaperServiceError(404, "Paper not found.")

    pdf_path = await asyncio.to_thread(_resolve_paper_pdf_path, chat_id, filename)
    figures_dir = _anchored_path(BASE_DIR, chat_id, "figures", paper_id)

    ok = await delete_paper_analysis(db, paper_id, chat_id)
    if not ok:
        raise PaperServiceError(404, "Paper not found.")

    try:
        await async_delete_by_paper(paper_id, chat_id=chat_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] Qdrant cleanup failed for {paper_id}: {exc}")
    try:
        await async_delete_communities(chat_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] community cache cleanup failed for {chat_id}: {exc}")
    try:
        from src.paperloom.knowledge_graph.store import Neo4jService

        await asyncio.to_thread(
            lambda: Neo4jService().delete_paper_graph(paper_id, chat_id=chat_id)
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[PAPER DELETE] Neo4j cleanup failed for {paper_id}: {exc}")

    invalidate_retriever_cache(chat_id)
    invalidate_search_cache(chat_id)
    await bump_chat_version(chat_id)
    if pdf_path:
        await asyncio.to_thread(_remove_file_sync, pdf_path)
    if figures_dir:
        await asyncio.to_thread(_remove_dir_sync, figures_dir)
    return {"deleted": True, "paper_id": paper_id, "chat_id": chat_id}


async def read_paper_figure(
    db: AsyncSession, chat_id: str, paper_id: str, figure_id: str
) -> tuple[bytes, str]:
    image_path = await get_paper_figure_image_path(db, chat_id, paper_id, figure_id)
    if not image_path:
        raise PaperServiceError(404, "Figure image not found.")

    def _read() -> tuple[bytes, str] | None:
        allowed_root = _anchored_path(BASE_DIR, chat_id, "figures", paper_id)
        if not allowed_root:
            return None
        resolved = os.path.realpath(image_path)
        try:
            in_root = os.path.commonpath([allowed_root, resolved]) == allowed_root
        except ValueError:
            return None
        if not in_root or resolved == allowed_root or not os.path.isfile(resolved):
            return None
        media_type, _ = mimetypes.guess_type(resolved)
        if media_type not in _ALLOWED_IMAGE_MEDIA_TYPES:
            return None
        with open(resolved, "rb") as fh:
            return fh.read(), media_type

    result = await asyncio.to_thread(_read)
    if result is None:
        raise PaperServiceError(404, "Figure file not found on disk.")
    return result
