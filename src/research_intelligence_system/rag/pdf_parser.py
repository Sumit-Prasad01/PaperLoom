"""PDF chunking and structured parsing orchestration (Docling + PyMuPDF fallback)."""

from __future__ import annotations

import asyncio
import os
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.research_intelligence_system.constants import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_PDF_PAGES,
    MIN_CHARS,
    MIN_CHUNK_CHARS,
    MIN_PAGE_CHARS,
)
from src.research_intelligence_system.domain.schemas import classify_section
from src.research_intelligence_system.rag.pdf_backends import (
    ParsedDocument,
    ParsedFigure,
    ParsedTable,
    PyMuPDFParser,
    check_pdf_page_limit,
    get_pdf_parser,
)
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.prompt_guard import sanitize_untrusted_text

logger = get_logger(__name__)

_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="pdf")
_SEPARATORS = ["\n\n\n", "\n\n", "\n", ". ", "! ", "? "]
_INLINE_WS_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _clean_preserve_breaks(text: str) -> str:
    """Sanitize untrusted text while preserving paragraph breaks (`\\n\\n`) for splitting."""
    if not text:
        return ""
    cleaned = sanitize_untrusted_text(text, source="pdf_chunk")
    lines = [_INLINE_WS_RE.sub(" ", ln).strip() for ln in cleaned.replace("\r\n", "\n").split("\n")]
    joined = "\n".join(lines)
    return _MULTI_NL_RE.sub("\n\n", joined).strip()


def _persist_figure_images(figures: List[ParsedFigure], figures_dir: Optional[str]) -> None:
    if not figures_dir:
        return
    os.makedirs(figures_dir, exist_ok=True)
    for idx, fig in enumerate(figures):
        if not fig.image_bytes:
            continue
        ext = str(getattr(fig, "image_ext", "png") or "png").lower().lstrip(".")
        if ext not in ("png", "jpg", "jpeg", "webp"):
            ext = "png"
        out_path = os.path.join(figures_dir, f"p{fig.page + 1}_fig{idx}.{ext}")
        with open(out_path, "wb") as fh:
            fh.write(fig.image_bytes)
        fig.image_path = out_path


def _chunk_documents_sync(
    documents: List[Document],
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> List[Document]:
    valid_docs = [
        d for d in documents if d.page_content and len(d.page_content.strip()) >= MIN_CHARS
    ]
    if not valid_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=_SEPARATORS,
        add_start_index=True,
    )
    raw_chunks = splitter.split_documents(valid_docs)

    chunks: List[Document] = []
    page_counts: Dict[int, int] = {}
    pid_prefix = str(paper_id) if paper_id else "paper"

    for c in raw_chunks:
        text = c.page_content.strip()
        if len(text) < MIN_CHUNK_CHARS:
            continue
        existing_section = str((c.metadata or {}).get("section") or "").strip().lower()
        section = (
            existing_section
            if existing_section and existing_section != "body"
            else classify_section(text)
        )
        meta: Dict[str, Any] = {
            **dict(c.metadata or {}),
            "section": section,
            "char_count": len(text),
        }
        start_idx = c.metadata.get("start_index")
        if isinstance(start_idx, int) and start_idx >= 0:
            meta["start_char"] = start_idx
            meta["end_char"] = start_idx + len(text)
        if c.metadata.get("page") is not None:
            page_idx = int(c.metadata["page"])
            page_num = page_idx + 1
            meta["page"] = page_idx
            meta["page_number"] = page_num
        else:
            page_num = 1
            meta["page"] = 0
            meta["page_number"] = 1
        seq = page_counts.get(page_num, 0)
        page_counts[page_num] = seq + 1
        meta["chunk_id"] = f"{pid_prefix}:p{page_num}:c{seq}"
        if chat_id:
            meta["chat_id"] = str(chat_id)
        if paper_id:
            meta["paper_id"] = str(paper_id)
        if source_filename:
            meta["source_filename"] = source_filename
        chunks.append(Document(page_content=text, metadata=meta))
    return chunks


async def create_text_chunks(
    documents: List[Document],
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> List[Document]:
    if not documents:
        raise CustomException("No documents provided for chunking.")
    loop = asyncio.get_running_loop()
    chunks = await loop.run_in_executor(
        _POOL, _chunk_documents_sync, documents, chat_id, paper_id, source_filename
    )
    logger.info(f"[CHUNKING] {len(chunks)} chunks generated")
    return chunks


async def parse_pdf_document(
    pdf_path: str,
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
    backend: Optional[str] = None,
    figures_dir: Optional[str] = None,
) -> Tuple[List[Document], ParsedDocument]:
    """Parse PDF into chunks (text + table + figure captions) and full ParsedDocument."""
    if not os.path.exists(pdf_path):
        raise CustomException(f"File not found: {pdf_path}")

    loop = asyncio.get_running_loop()
    await loop.run_in_executor(_POOL, check_pdf_page_limit, pdf_path, MAX_PDF_PAGES)

    parser = get_pdf_parser(backend)
    try:
        parsed_doc: ParsedDocument = await loop.run_in_executor(_POOL, parser.parse, pdf_path)
    except Exception as exc:
        if getattr(parser, "name", "") == "docling":
            logger.warning(
                f"[PDF PARSER] Docling failed ({exc}); falling back to PyMuPDF for {pdf_path}"
            )
            parsed_doc = await loop.run_in_executor(_POOL, PyMuPDFParser().parse, pdf_path)
        else:
            raise

    if not parsed_doc.pages:
        raise CustomException("No content extracted from PDF.")

    if figures_dir and parsed_doc.figures:
        await loop.run_in_executor(_POOL, _persist_figure_images, parsed_doc.figures, figures_dir)

    text_docs: List[Document] = []
    table_chunks: List[Document] = []
    figure_chunks: List[Document] = []
    pid_prefix = str(paper_id) if paper_id else "paper"

    for p in parsed_doc.pages:
        section_buffers: Dict[str, List[str]] = {}
        section_raw_buffers: Dict[str, List[str]] = {}
        for blk in p.blocks:
            if blk.block_type == "reference":
                continue
            if blk.block_type == "table":
                table_idx = len(table_chunks)
                page_num = int(p.page) + 1
                meta: Dict[str, Any] = {
                    "type": "table",
                    "section": blk.section or "results",
                    "caption": blk.caption,
                    "page": int(p.page),
                    "page_number": page_num,
                    "chunk_id": f"{pid_prefix}:p{page_num}:t{table_idx}",
                    "char_count": len(blk.text),
                    "parser": parsed_doc.parser_name,
                }
                if chat_id:
                    meta["chat_id"] = str(chat_id)
                if paper_id:
                    meta["paper_id"] = str(paper_id)
                if source_filename:
                    meta["source_filename"] = source_filename
                table_chunks.append(
                    Document(
                        page_content=sanitize_untrusted_text(blk.text, source="pdf_table"),
                        metadata=meta,
                    )
                )
                continue

            cleaned = _clean_preserve_breaks(blk.text)
            if not cleaned:
                continue
            sec = blk.section or "body"
            section_buffers.setdefault(sec, []).append(cleaned)
            section_raw_buffers.setdefault(sec, []).append(blk.raw_text or blk.text)

        for sec, parts in section_buffers.items():
            combined = "\n\n".join(parts).strip()
            if len(combined) < MIN_PAGE_CHARS:
                continue
            text_docs.append(
                Document(
                    page_content=combined,
                    metadata={
                        "page": int(p.page),
                        "section": sec,
                        "type": "text",
                        "parser": parsed_doc.parser_name,
                        "raw_text": "\n\n".join(section_raw_buffers[sec])[:1000],
                    },
                )
            )

    for f_idx, fig in enumerate(parsed_doc.figures):
        fig_text = " ".join(x for x in (fig.caption, fig.ocr_text) if x).strip()
        if not fig_text:
            continue
        page_num = int(fig.page) + 1
        fmeta: Dict[str, Any] = {
            "type": "figure",
            "figure_index": f_idx,
            "section": "body",
            "caption": fig.caption,
            "page": int(fig.page),
            "page_number": page_num,
            "chunk_id": f"{pid_prefix}:p{page_num}:f{f_idx}",
            "char_count": len(fig_text),
            "image_path": fig.image_path,
            "parser": parsed_doc.parser_name,
        }
        if chat_id:
            fmeta["chat_id"] = str(chat_id)
        if paper_id:
            fmeta["paper_id"] = str(paper_id)
        if source_filename:
            fmeta["source_filename"] = source_filename
        figure_chunks.append(
            Document(
                page_content=sanitize_untrusted_text(fig_text, source="pdf_figure"),
                metadata=fmeta,
            )
        )

    text_chunks = (
        await create_text_chunks(
            text_docs,
            chat_id=chat_id,
            paper_id=paper_id,
            source_filename=source_filename,
        )
        if text_docs
        else []
    )
    all_chunks = text_chunks + table_chunks + figure_chunks
    logger.info(
        f"[PDF STRUCTURED] parser={parsed_doc.parser_name} "
        f"text_chunks={len(text_chunks)} table_chunks={len(table_chunks)} "
        f"figure_chunks={len(figure_chunks)} refs_chars={len(parsed_doc.references_raw)}"
    )
    return all_chunks, parsed_doc


async def parse_pdf_structured(
    pdf_path: str,
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
    backend: Optional[str] = None,
) -> Tuple[List[Document], List[ParsedTable], str]:
    """Convenience wrapper returning `(chunks, tables, references_raw)`."""
    chunks, parsed_doc = await parse_pdf_document(
        pdf_path,
        chat_id=chat_id,
        paper_id=paper_id,
        source_filename=source_filename,
        backend=backend,
    )
    return chunks, parsed_doc.tables, parsed_doc.references_raw


async def parse_pdf(
    pdf_path: str,
    chat_id: Optional[str] = None,
    paper_id: Optional[str] = None,
    source_filename: Optional[str] = None,
) -> List[Document]:
    chunks, _ = await parse_pdf_document(
        pdf_path,
        chat_id=chat_id,
        paper_id=paper_id,
        source_filename=source_filename,
    )
    return chunks
