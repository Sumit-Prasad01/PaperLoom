"""Pluggable structured PDF parsing backends (PyMuPDF & Docling)."""

from __future__ import annotations

from src.paperloom.config.settings import settings
from src.paperloom.rag.pdf.docling_backend import DoclingParser, release_docling
from src.paperloom.rag.pdf.protocol import (
    ParsedBlock,
    ParsedDocument,
    ParsedFigure,
    ParsedPage,
    ParsedTable,
    PdfParser,
    check_pdf_page_limit,
    table_to_markdown,
)
from src.paperloom.rag.pdf.pymupdf_backend import PyMuPDFParser, extract_figures_from_pdf
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


def get_pdf_parser(backend: str | None = None) -> PdfParser:
    """Instantiate configured PDF parser backend (`docling` or `pymupdf`)."""
    choice = (backend or getattr(settings, "PDF_PARSER", "docling") or "docling").strip().lower()
    if choice == "pymupdf":
        return PyMuPDFParser()
    if choice == "docling":
        try:
            import docling  # noqa: F401

            return DoclingParser()
        except ImportError:
            logger.warning("[PDF PARSER] 'docling' not installed; falling back to 'pymupdf'.")
            return PyMuPDFParser()
    logger.warning(f"[PDF PARSER] Unknown backend {choice!r}; falling back to 'pymupdf'.")
    return PyMuPDFParser()


__all__ = [
    "DoclingParser",
    "ParsedBlock",
    "ParsedDocument",
    "ParsedFigure",
    "ParsedPage",
    "ParsedTable",
    "PdfParser",
    "PyMuPDFParser",
    "check_pdf_page_limit",
    "extract_figures_from_pdf",
    "get_pdf_parser",
    "release_docling",
    "table_to_markdown",
]
