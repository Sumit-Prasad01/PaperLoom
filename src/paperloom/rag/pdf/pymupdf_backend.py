"""CPU-only PyMuPDF structured PDF backend (two-column ordering, tables, figures)."""

from __future__ import annotations

import statistics
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.rag.pdf.protocol import (
    CAPTION_RE,
    MIN_FIGURE_DIM,
    REF_HEADING_RE,
    REF_INLINE_SPLIT_RE,
    TABLE_CAPTION_RE,
    ParsedBlock,
    ParsedDocument,
    ParsedFigure,
    ParsedPage,
    ParsedTable,
    detect_section_label,
    is_equation_text,
    table_to_markdown,
)
from src.paperloom.rag.pdf.pymupdf_layout import (
    _match_nearest_caption,
    _match_nearest_figure_caption,
    _order_two_column_blocks,
    _rect_overlaps,
)
from src.paperloom.rag.pdf.pymupdf_layout import (
    extract_figures_from_pdf as _extract_figures_impl,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


def extract_figures_from_pdf(
    pdf_path: str,
    min_dim: int = MIN_FIGURE_DIM,
    *,
    doc: Any | None = None,
) -> list[ParsedFigure]:
    """Extract embedded raster figures (>= min_dim px) and pair with nearest captions."""
    return _extract_figures_impl(
        pdf_path,
        min_dim=min_dim,
        caption_fn=_match_nearest_figure_caption,
        doc=doc,
    )


class PyMuPDFParser:
    """CPU-only structured parser using PyMuPDF layout blocks and native table detection."""

    name = "pymupdf"

    def parse(self, pdf_path: str) -> ParsedDocument:
        import pymupdf

        pages: list[ParsedPage] = []
        tables: list[ParsedTable] = []
        ref_parts: list[str] = []
        current_section = "body"
        in_refs = False

        with pymupdf.open(pdf_path) as doc:
            for page_idx, page in enumerate(doc):
                page_width = float(page.rect.width or 612.0)
                page_raw = page.get_text("text") or ""

                table_items: list[dict[str, Any]] = []
                table_bboxes: list[tuple[float, float, float, float]] = []
                try:
                    found = page.find_tables()
                    for tbl in getattr(found, "tables", []):
                        rows = tbl.extract() or []
                        md = table_to_markdown(rows)
                        if not md:
                            continue
                        bx0, by0, bx1, by1 = (float(v) for v in tbl.bbox[:4])
                        bbox: tuple[float, float, float, float] = (bx0, by0, bx1, by1)
                        table_bboxes.append(bbox)
                        table_items.append({"kind": "table", "bbox": bbox, "rows": rows, "md": md})
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[PYMUPDF] table detection skipped p={page_idx}: {exc}")

                text_dict = page.get_text("dict")
                raw_text_blocks: list[dict[str, Any]] = []
                font_sizes: list[float] = []

                for blk in text_dict.get("blocks", []):
                    if blk.get("type") != 0:
                        continue
                    rb = blk.get("bbox", (0, 0, 0, 0))
                    bbox = (float(rb[0]), float(rb[1]), float(rb[2]), float(rb[3]))
                    if any(_rect_overlaps(bbox, tb) for tb in table_bboxes):
                        continue
                    lines_text: list[str] = []
                    blk_sizes: list[float] = []
                    is_bold = False
                    for line in blk.get("lines", []):
                        spans_text: list[str] = []
                        for span in line.get("spans", []):
                            stxt = str(span.get("text") or "")
                            if stxt.strip():
                                spans_text.append(stxt)
                                sz = float(span.get("size") or 0.0)
                                if sz > 0:
                                    blk_sizes.append(sz)
                                    font_sizes.append(sz)
                                if int(span.get("flags") or 0) & 16:
                                    is_bold = True
                        if spans_text:
                            lines_text.append("".join(spans_text).strip())
                    txt = "\n".join(lines_text).strip()
                    if not txt:
                        continue
                    raw_text_blocks.append(
                        {
                            "kind": "text",
                            "bbox": bbox,
                            "text": txt,
                            "max_size": max(blk_sizes) if blk_sizes else 0.0,
                            "is_bold": is_bold,
                        }
                    )

                body_font = statistics.median(font_sizes) if font_sizes else 10.0
                ordered = _order_two_column_blocks(raw_text_blocks + table_items, page_width)
                page_blocks: list[ParsedBlock] = []

                for item in ordered:
                    if item["kind"] == "table":
                        caption = _match_nearest_caption(
                            raw_text_blocks,
                            item["bbox"],
                            TABLE_CAPTION_RE,
                            fallback=f"Table on page {page_idx + 1}",
                        )
                        tables.append(
                            ParsedTable(
                                page=page_idx,
                                caption=caption,
                                rows=item["rows"],
                                markdown=item["md"],
                            )
                        )
                        if not in_refs:
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="table",
                                    text=f"{caption}\n{item['md']}",
                                    page=page_idx,
                                    section=current_section
                                    if current_section != "body"
                                    else "results",
                                    caption=caption,
                                    rows=item["rows"],
                                    raw_text=item["md"],
                                )
                            )
                        continue

                    txt = item["text"]
                    first_line = txt.splitlines()[0].strip()

                    if REF_HEADING_RE.match(first_line):
                        in_refs = True
                        current_section = "references"
                        rest = "\n".join(txt.splitlines()[1:]).strip()
                        if rest:
                            ref_parts.append(rest)
                        continue

                    if in_refs:
                        ref_parts.append(txt)
                        page_blocks.append(
                            ParsedBlock(
                                block_type="reference",
                                text=txt,
                                page=page_idx,
                                section="references",
                                raw_text=txt,
                            )
                        )
                        continue

                    ref_match = REF_INLINE_SPLIT_RE.search(txt)
                    if ref_match:
                        body = txt[: ref_match.start()].strip()
                        tail = ref_match.group(2).strip()
                        if body:
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="paragraph",
                                    text=body,
                                    page=page_idx,
                                    section=current_section,
                                    raw_text=body,
                                )
                            )
                        if tail:
                            ref_parts.append(tail)
                            page_blocks.append(
                                ParsedBlock(
                                    block_type="reference",
                                    text=tail,
                                    page=page_idx,
                                    section="references",
                                    raw_text=tail,
                                )
                            )
                        in_refs = True
                        current_section = "references"
                        continue

                    if CAPTION_RE.match(first_line):
                        page_blocks.append(
                            ParsedBlock(
                                block_type="figure_caption",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                caption=first_line,
                                raw_text=txt,
                            )
                        )
                        continue

                    is_heading = len(txt) <= 120 and (
                        item["max_size"] >= body_font * 1.15
                        or (
                            item["is_bold"] and len(txt.splitlines()) <= 2 and not txt.endswith(".")
                        )
                    )
                    if is_heading:
                        current_section = detect_section_label(txt, current_section)
                        page_blocks.append(
                            ParsedBlock(
                                block_type="heading",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                raw_text=txt,
                            )
                        )
                        continue

                    if is_equation_text(txt):
                        page_blocks.append(
                            ParsedBlock(
                                block_type="equation",
                                text=txt,
                                page=page_idx,
                                section=current_section,
                                raw_text=txt,
                            )
                        )
                        continue

                    page_blocks.append(
                        ParsedBlock(
                            block_type="paragraph",
                            text=txt,
                            page=page_idx,
                            section=current_section,
                            raw_text=txt,
                        )
                    )

                pages.append(ParsedPage(page=page_idx, blocks=page_blocks, raw_text=page_raw))

            figures = (
                extract_figures_from_pdf(pdf_path, doc=doc) if settings.EXTRACT_FIGURES else []
            )
        return ParsedDocument(
            pages=pages,
            tables=tables,
            figures=figures,
            references_raw="\n\n".join(p for p in ref_parts if p),
            parser_name=self.name,
        )


__all__ = [
    "PyMuPDFParser",
    "_match_nearest_caption",
    "_match_nearest_figure_caption",
    "_order_two_column_blocks",
    "_rect_overlaps",
    "extract_figures_from_pdf",
]
