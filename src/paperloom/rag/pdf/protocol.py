"""Shared structured PDF parser protocol, dataclasses, and formatting helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.paperloom.constants import MAX_PDF_PAGES
from src.paperloom.domain.schemas import classify_section
from src.paperloom.utils.custom_exception import CustomException

REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)
REF_INLINE_SPLIT_RE = re.compile(
    r"\n?\s*(?:\d+\.?\s+)?(References|Bibliography|Works Cited)\s*\n(.*)",
    re.IGNORECASE | re.DOTALL,
)
CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?|table)\s+\d+[:.\-]?\s*", re.IGNORECASE)
FIGURE_CAPTION_RE = re.compile(r"^\s*fig(?:ure)?\.?\s+\d+[:.\-]?\s*", re.IGNORECASE)
TABLE_CAPTION_RE = re.compile(r"^\s*table\s+\d+[:.\-]?\s*", re.IGNORECASE)
MIN_FIGURE_DIM = 120
_MATH_SYMBOL_RE = re.compile(r"[=∑∫∏√±×÷≤≥≠≈∈∉∀∃λμσθαβγδ∇∂]|\\[a-zA-Z]+")
_MULTI_WS_RE = re.compile(r"[ \t]+")


@dataclass
class ParsedBlock:
    block_type: str  # heading | paragraph | table | figure_caption | equation | reference
    text: str
    page: int  # 0-based page index
    section: str = "body"
    caption: str = ""
    rows: list[list[str]] | None = None
    raw_text: str = ""


@dataclass
class ParsedTable:
    page: int  # 0-based page index
    caption: str
    rows: list[list[str]]
    markdown: str


@dataclass
class ParsedPage:
    page: int  # 0-based page index
    blocks: list[ParsedBlock] = field(default_factory=list)
    raw_text: str = ""


@dataclass
class ParsedFigure:
    page: int  # 0-based page index
    caption: str = ""
    width: int = 0
    height: int = 0
    image_bytes: bytes | None = None
    image_ext: str = "png"
    image_path: str = ""
    ocr_text: str = ""


@dataclass
class ParsedDocument:
    pages: list[ParsedPage] = field(default_factory=list)
    tables: list[ParsedTable] = field(default_factory=list)
    figures: list[ParsedFigure] = field(default_factory=list)
    references_raw: str = ""
    parser_name: str = "docling"


class PdfParser(Protocol):
    """Protocol implemented by pluggable PDF parsing backends."""

    name: str

    def parse(self, pdf_path: str) -> ParsedDocument: ...


def check_pdf_page_limit(pdf_path: str, max_pages: int = MAX_PDF_PAGES) -> int:
    """Validate page count cheaply with PyMuPDF before running heavy layout analysis."""
    import pymupdf

    with pymupdf.open(pdf_path) as doc:
        page_count = int(doc.page_count)
    if page_count <= 0:
        raise CustomException("PDF contains no pages.")
    if page_count > max_pages:
        raise CustomException(f"PDF has {page_count} pages, exceeding limit of {max_pages}.")
    return page_count


def _escape_md_cell(cell: Any) -> str:
    txt = _MULTI_WS_RE.sub(" ", str(cell or "").replace("\n", " ")).strip()
    return txt.replace("|", r"\|")


def table_to_markdown(rows: list[list[str]]) -> str:
    """Convert structured table rows into clean Markdown table text with escaped pipes."""
    cleaned_rows = [[_escape_md_cell(c) for c in r] for r in rows]
    cleaned_rows = [r for r in cleaned_rows if any(cell for cell in r)]
    if not cleaned_rows:
        return ""
    width = max(len(r) for r in cleaned_rows)
    padded = [r + [""] * (width - len(r)) for r in cleaned_rows]
    header = "| " + " | ".join(padded[0]) + " |"
    sep = "| " + " | ".join("---" for _ in range(width)) + " |"
    body = ["| " + " | ".join(r) + " |" for r in padded[1:]]
    return "\n".join([header, sep, *body])


def detect_section_label(text: str, current: str) -> str:
    detected = classify_section(text[:200])
    return detected if detected != "body" else current


def is_equation_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 4:
        return False
    hits = len(_MATH_SYMBOL_RE.findall(stripped))
    alpha = sum(1 for c in stripped if c.isalpha())
    return hits >= 2 and (alpha == 0 or hits / max(len(stripped.split()), 1) >= 0.35)
