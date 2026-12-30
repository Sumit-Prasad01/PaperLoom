"""Clean PDF ingestion pipeline (sequential GPU embedding & VLM, SHA-256, full rollback cleanup)."""

from __future__ import annotations

import asyncio
import hashlib
import os
import shutil
import uuid as uuid_lib

from sqlalchemy import delete
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from src.research_intelligence_system.constants import BASE_DIR
from src.research_intelligence_system.database.chat_repository import get_chat, update_chat_title
from src.research_intelligence_system.database.models import PaperAnalysis
from src.research_intelligence_system.database.paper_repository import (
    count_chat_papers,
    save_paper_figures,
    save_paper_references,
    save_paper_tables,
    save_references_raw,
)
from src.research_intelligence_system.infra.ollama_client import ollama_client
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_document
from src.research_intelligence_system.rag.retriever import invalidate_retriever_cache
from src.research_intelligence_system.rag.vector_store import (
    async_add_documents,
    async_delete_by_paper,
    invalidate_search_cache,
)
from src.research_intelligence_system.services.redis_service import bump_chat_version
from src.research_intelligence_system.tools.local_references import parse_references_raw
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import clean_paper_title

logger = get_logger(__name__)

EMBED_BATCH_SIZE = 32


def compute_file_hash(pdf_path: str) -> str:
    """Compute SHA-256 digest of a PDF file (replaces MD5)."""
    h = hashlib.sha256()
    with open(pdf_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


async def _create_pending_paper(
    db: AsyncSession,
    chat_id: str,
    pdf_path: str,
    file_hash: str | None = None,
) -> str:
    digest = file_hash or await asyncio.to_thread(compute_file_hash, pdf_path)
    filename = os.path.basename(pdf_path)
    paper = PaperAnalysis(
        id=uuid_lib.uuid4(),
        chat_id=uuid_lib.UUID(str(chat_id)),
        filename=filename,
        file_hash=digest,
        analysis_status="pending",
    )
    db.add(paper)
    try:
        await db.commit()
    except IntegrityError as exc:
        await db.rollback()
        raise CustomException("Duplicate PDF already uploaded to this chat.", exc) from exc
    await db.refresh(paper)

    # Set chat title only on the FIRST uploaded paper (fixes M-08)
    count = await count_chat_papers(db, chat_id)
    chat = await get_chat(db, chat_id)
    if count == 1 and chat and (chat.title or "").strip() in ("", "New Chat"):
        nice = clean_paper_title(filename, default="Research Paper")
        await update_chat_title(db, chat_id, nice[:100])
    return str(paper.id)


async def _cleanup_failed_paper(
    db: AsyncSession,
    chat_id: str,
    paper_id: str,
    pdf_path: str,
    figures_dir: str,
) -> None:
    """Rollback aborted txn, delete partial Qdrant points, DB row, and disk files (fixes M-08)."""
    try:
        await db.rollback()
    except Exception as exc:  # noqa: BLE001
        logger.debug(f"[INGEST] rollback warning: {exc}")
    try:
        await async_delete_by_paper(paper_id, chat_id=chat_id)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[INGEST] vector cleanup failed for {paper_id}: {exc}")
    try:
        await db.execute(delete(PaperAnalysis).where(PaperAnalysis.id == uuid_lib.UUID(paper_id)))
        await db.commit()
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[INGEST] DB cleanup failed for {paper_id}: {exc}")
        await db.rollback()
    for target, is_dir in ((pdf_path, False), (figures_dir, True)):
        if not target:
            continue
        exists: bool = await asyncio.to_thread(os.path.exists, target)
        if exists:
            try:
                await asyncio.to_thread(shutil.rmtree if is_dir else os.remove, target)
            except OSError as exc:
                logger.warning(f"[INGEST] disk cleanup failed for {target}: {exc}")


async def ingest_pdf(
    chat_id: str,
    pdf_path: str,
    db: AsyncSession | None = None,
    paper_id: str | None = None,
    source_filename: str | None = None,
    file_hash: str | None = None,
) -> str:
    """Parse PDF, describe high-value figures sequentially, persist PG rows, embed sequentially into Qdrant."""
    created_in_db = False
    figures_dir = ""
    try:
        if paper_id is None:
            if db is not None:
                paper_id = await _create_pending_paper(db, chat_id, pdf_path, file_hash=file_hash)
                created_in_db = True
            else:
                paper_id = str(uuid_lib.uuid4())

        display_name = source_filename or clean_paper_title(os.path.basename(pdf_path))
        figures_dir = os.path.join(BASE_DIR, str(chat_id), "figures", str(paper_id))

        chunks, parsed_doc = await parse_pdf_document(
            pdf_path,
            chat_id=chat_id,
            paper_id=paper_id,
            source_filename=display_name,
            figures_dir=figures_dir,
        )
        if not chunks:
            raise CustomException("No chunks produced from PDF.")

        # Sequential VLM (concurrency=1 for 4 GB VRAM), matched by figure index (fixes M-08!)
        if parsed_doc.figures:
            await ollama_client.describe_figures_sequential(parsed_doc.figures)
            for ch in chunks:
                if ch.metadata.get("type") == "figure":
                    fig_idx = ch.metadata.get("figure_index")
                    if isinstance(fig_idx, int) and 0 <= fig_idx < len(parsed_doc.figures):
                        desc = parsed_doc.figures[fig_idx].ocr_text
                        if desc and desc not in ch.page_content:
                            ch.page_content = f"{ch.page_content}\n{desc}".strip()

        if db is not None:
            if parsed_doc.references_raw:
                await save_references_raw(db, paper_id, parsed_doc.references_raw)
                local_refs = parse_references_raw(parsed_doc.references_raw)
                if local_refs:
                    await save_paper_references(db, paper_id, chat_id, local_refs)
            if parsed_doc.tables:
                await save_paper_tables(db, paper_id, chat_id, parsed_doc.tables)
            if parsed_doc.figures:
                await save_paper_figures(db, paper_id, chat_id, parsed_doc.figures)

        # Sequential embedding batches (NO 4x concurrent storm against local Ollama — fixes H-15!)
        for start in range(0, len(chunks), EMBED_BATCH_SIZE):
            batch = chunks[start : start + EMBED_BATCH_SIZE]
            await async_add_documents(batch, chat_id, paper_id=paper_id)

        invalidate_retriever_cache(chat_id)
        invalidate_search_cache(chat_id)
        await bump_chat_version(chat_id)
        logger.info(
            f"[INGEST] done chat_id={chat_id} paper_id={paper_id} "
            f"chunks={len(chunks)} tables={len(parsed_doc.tables)} figs={len(parsed_doc.figures)}"
        )
        return paper_id

    except Exception as exc:
        if created_in_db and db is not None and paper_id:
            await _cleanup_failed_paper(db, chat_id, paper_id, pdf_path, figures_dir)
        logger.exception("[INGEST] failed")
        raise CustomException("PDF ingestion failed.", exc) from exc
