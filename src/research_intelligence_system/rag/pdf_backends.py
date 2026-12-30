"""Structured PDF parser protocol and backends (Docling and PyMuPDF).

Design choice:
- `docling` (default) provides layout analysis, two-column reading order,
  borderless/complex table extraction (`TableFormer`), opt-in RapidOCR (ONNX),
  and figure cropping. Defaults to CPU (`DOCLING_DEVICE=cpu`, 0 MB VRAM) with
  `DOCLING_ENABLE_OCR=False` for born-digital research PDFs.
- `pymupdf` provides a fast zero-model CPU fallback with table + image extraction.
"""

from __future__ import annotations

import io
import re
import statistics
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.constants import MAX_PDF_PAGES
from src.research_intelligence_system.domain.schemas import classify_section
from src.research_intelligence_system.utils.custom_exception import CustomException
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_REF_HEADING_RE = re.compile(
    r"^\s*(?:\d+\.?\s+)?(references|bibliography|works\s+cited)\s*$",
    re.IGNORECASE,
)
_REF_INLINE_SPLIT_RE = re.compile(
    r"\n?\s*(?:\d+\.?\s+)?(References|Bibliography|Works Cited)\s*\n(.*)",
    re.IGNORECASE | re.DOTALL,
)
_CAPTION_RE = re.compile(r"^\s*(fig(?:ure)?\.?|table)\s+\d+[:.\-]?\s*", re.IGNORECASE)
_FIGURE_CAPTION_RE = re.compile(r"^\s*fig(?:ure)?\.?\s+\d+[:.\-]?\s*", re.IGNORECASE)
_TABLE_CAPTION_RE = re.compile(r"^\s*table\s+\d+[:.\-]?\s*", re.IGNORECASE)
_MIN_FIGURE_DIM = 120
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
    """Validate page count cheaply with PyMuPDF before running heavy Docling layout analysis."""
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


def _detect_section_label(text: str, current: str) -> str:
    detected = classify_section(text[:200])
    return detected if detected != "body" else current


def _is_equation_text(text: str) -> bool:
    stripped = text.strip()
    if len(stripped) < 4:
        return False
    hits = len(_MATH_SYMBOL_RE.findall(stripped))
    alpha = sum(1 for c in stripped if c.isalpha())
    return hits >= 2 and (alpha == 0 or hits / max(len(stripped.split()), 1) >= 0.35)


def _rect_overlaps(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    ix0, iy0 = max(ax0, bx0), max(ay0, by0)
    ix1, iy1 = min(ax1, bx1), min(ay1, by1)
    if ix1 <= ix0 or iy1 <= iy0:
        return False
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max((ax1 - ax0) * (ay1 - ay0), 1.0)
    return inter / area_a >= 0.5


def _match_nearest_caption(
    blocks: list[dict[str, Any]],
    target_bbox: tuple[float, float, float, float],
    caption_re: re.Pattern[str],
    fallback: str,
) -> str:
    """Find the closest caption block (above or below) to a figure or table bbox."""
    best_dist = float("inf")
    best_text = ""
    tx0, ty0, tx1, ty1 = target_bbox
    tcx = (tx0 + tx1) / 2.0
    for blk in blocks:
        txt = " ".join(str(blk.get("text") or "").split()).strip()
        if not caption_re.match(txt):
            continue
        bx0, by0, bx1, by1 = blk["bbox"]
        vert_gap = abs(by0 - ty1) if by0 >= ty0 else abs(ty0 - by1)
        horiz_gap = abs(((bx0 + bx1) / 2.0) - tcx)
        dist = vert_gap + 0.35 * horiz_gap
        if dist < best_dist:
            best_dist = dist
            best_text = txt[:400]
    return best_text or fallback


def _match_nearest_figure_caption(
    page: Any,
    img_bbox: tuple[float, float, float, float],
    fallback: str,
) -> str:
    raw_blocks = [
        {"bbox": (float(b[0]), float(b[1]), float(b[2]), float(b[3])), "text": str(b[4] or "")}
        for b in page.get_text("blocks")
        if len(b) >= 5
    ]
    return _match_nearest_caption(raw_blocks, img_bbox, _FIGURE_CAPTION_RE, fallback)


def extract_figures_from_pdf(
    pdf_path: str,
    min_dim: int = _MIN_FIGURE_DIM,
) -> list[ParsedFigure]:
    """Extract embedded raster figures (>= min_dim px) and pair them with nearest captions."""
    import pymupdf

    figures: list[ParsedFigure] = []
    seen_xrefs: set[int] = set()
    with pymupdf.open(pdf_path) as doc:
        for page_idx, page in enumerate(doc):
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                try:
                    extracted = doc.extract_image(xref)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[PYMUPDF] extract_image failed p={page_idx} xref={xref}: {exc}")
                    continue
                if not extracted or not extracted.get("image"):
                    continue
                w = int(extracted.get("width") or 0)
                h = int(extracted.get("height") or 0)
                if w < min_dim or h < min_dim:
                    continue
                seen_xrefs.add(xref)
                raw_bytes = extracted["image"]
                ext = str(extracted.get("ext") or "png").lower()
                out_ext = "png"
                if ext != "png":
                    try:
                        pix = pymupdf.Pixmap(raw_bytes)
                        if pix.n - pix.alpha > 3:
                            pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                        raw_bytes = pix.tobytes("png")
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(
                            f"[PYMUPDF] PNG conversion failed p={page_idx} ext={ext}: {exc}"
                        )
                        out_ext = ext if ext in ("jpeg", "jpg", "webp") else "bin"
                rects = page.get_image_rects(xref)
                bbox = (
                    (rects[0].x0, rects[0].y0, rects[0].x1, rects[0].y1)
                    if rects
                    else (0.0, 0.0, 0.0, 0.0)
                )
                caption = _match_nearest_figure_caption(
                    page, bbox, fallback=f"Figure on page {page_idx + 1}"
                )
                figures.append(
                    ParsedFigure(
                        page=page_idx,
                        caption=caption,
                        width=w,
                        height=h,
                        image_bytes=raw_bytes,
                        image_ext=out_ext,
                    )
                )
    return figures


def _order_two_column_blocks(
    items: list[dict[str, Any]],
    page_width: float,
) -> list[dict[str, Any]]:
    """Order blocks top-to-bottom within mutually exclusive left/right columns."""
    if len(items) < 2 or page_width <= 0:
        return sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    ref_blocks = [
        b
        for b in items
        if b.get("kind") == "text"
        and _REF_HEADING_RE.match((b.get("text") or "").splitlines()[0].strip())
    ]
    trailing: list[dict[str, Any]] = []
    main_items = items
    if ref_blocks:
        ref_y = min(b["bbox"][1] for b in ref_blocks)
        mid = page_width / 2.0
        has_above_right = any(
            b["bbox"][1] < ref_y and ((b["bbox"][0] + b["bbox"][2]) / 2.0) >= mid for b in items
        )
        if has_above_right:
            trailing = sorted(
                [b for b in items if b["bbox"][1] >= ref_y - 2.0],
                key=lambda b: (b["bbox"][1], b["bbox"][0]),
            )
            main_items = [b for b in items if b["bbox"][1] < ref_y - 2.0]

    if len(main_items) < 2:
        return sorted(main_items, key=lambda b: (b["bbox"][1], b["bbox"][0])) + trailing

    mid = page_width / 2.0
    margin = page_width * 0.06
    left: list[dict[str, Any]] = []
    right: list[dict[str, Any]] = []
    wide: list[dict[str, Any]] = []

    # Mutually exclusive assignment using block center + span width (fixes H-18 duplicate blocks)
    for b in main_items:
        x0, _y0, x1, _y1 = b["bbox"]
        spans_center = x0 < (mid - margin) and x1 > (mid + margin)
        if spans_center:
            wide.append(b)
        elif (x0 + x1) / 2.0 < mid:
            left.append(b)
        else:
            right.append(b)

    if len(left) >= 2 and len(right) >= 2:
        min_col_y = min(x["bbox"][1] for x in left + right)
        top_wide = sorted([b for b in wide if b["bbox"][1] < min_col_y], key=lambda b: b["bbox"][1])
        other_wide = sorted(
            [b for b in wide if b["bbox"][1] >= min_col_y], key=lambda b: b["bbox"][1]
        )
        left_sorted = sorted(left, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        right_sorted = sorted(right, key=lambda b: (b["bbox"][1], b["bbox"][0]))
        return top_wide + left_sorted + right_sorted + other_wide + trailing

    return sorted(main_items, key=lambda b: (b["bbox"][1], b["bbox"][0])) + trailing


class PyMuPDFParser:
    """CPU-only structured parser using PyMuPDF layout blocks and native table detection."""

    name = "pymupdf"

    def parse(self, pdf_path: str) -> ParsedDocument:
        import pymupdf

        check_pdf_page_limit(pdf_path)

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
                            _TABLE_CAPTION_RE,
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

                    if _REF_HEADING_RE.match(first_line):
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

                    ref_match = _REF_INLINE_SPLIT_RE.search(txt)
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

                    if _CAPTION_RE.match(first_line):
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
                        current_section = _detect_section_label(txt, current_section)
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

                    if _is_equation_text(txt):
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

        figures = extract_figures_from_pdf(pdf_path) if settings.EXTRACT_FIGURES else []
        return ParsedDocument(
            pages=pages,
            tables=tables,
            figures=figures,
            references_raw="\n\n".join(p for p in ref_parts if p),
            parser_name=self.name,
        )


_DOCLING_LOCK = threading.Lock()
_DOCLING_CONVERTER: Any = None


def _build_docling_pipeline_options(
    enable_ocr: bool | None = None,
    device: str | None = None,
    extract_figures: bool | None = None,
) -> Any:
    """Build CPU-friendly Docling PdfPipelineOptions with opt-in RapidOCR (onnxruntime)."""
    from docling.datamodel.accelerator_options import AcceleratorDevice, AcceleratorOptions
    from docling.datamodel.pipeline_options import (
        PdfPipelineOptions,
        RapidOcrOptions,
        TableFormerMode,
    )

    device_cfg = (
        str(device if device is not None else (getattr(settings, "DOCLING_DEVICE", "cpu") or "cpu"))
        .strip()
        .lower()
    )
    accel_device = AcceleratorDevice.CUDA if device_cfg == "cuda" else AcceleratorDevice.CPU
    do_ocr = bool(
        enable_ocr if enable_ocr is not None else getattr(settings, "DOCLING_ENABLE_OCR", False)
    )
    gen_figs = bool(
        extract_figures
        if extract_figures is not None
        else getattr(settings, "EXTRACT_FIGURES", True)
    )

    pipeline_opts = PdfPipelineOptions(
        do_ocr=do_ocr,
        do_table_structure=True,
        generate_picture_images=gen_figs,
        do_picture_description=False,
    )
    if do_ocr:
        pipeline_opts.ocr_options = RapidOcrOptions(backend="onnxruntime")
    tbl_opts: Any = pipeline_opts.table_structure_options
    tbl_opts.mode = TableFormerMode.ACCURATE
    pipeline_opts.accelerator_options = AcceleratorOptions(device=accel_device)
    return pipeline_opts


def _get_docling_converter() -> Any:
    """Build a singleton CPU-friendly Docling DocumentConverter lazily."""
    global _DOCLING_CONVERTER
    if _DOCLING_CONVERTER is not None:
        return _DOCLING_CONVERTER
    with _DOCLING_LOCK:
        if _DOCLING_CONVERTER is not None:
            return _DOCLING_CONVERTER
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_opts = _build_docling_pipeline_options()
        _DOCLING_CONVERTER = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
        )
        return _DOCLING_CONVERTER


class DoclingParser:
    """High-accuracy layout, table, opt-in OCR, and figure parser backed by Docling."""

    name = "docling"

    def parse(self, pdf_path: str) -> ParsedDocument:
        from docling_core.types.doc import (
            FormulaItem,
            PictureItem,
            SectionHeaderItem,
            TableItem,
            TitleItem,
        )

        check_pdf_page_limit(pdf_path)

        converter = _get_docling_converter()
        result = converter.convert(pdf_path)
        dl_doc = result.document

        pages_map: dict[int, list[ParsedBlock]] = {}
        page_raw_parts: dict[int, list[str]] = {}
        tables: list[ParsedTable] = []
        figures: list[ParsedFigure] = []
        ref_parts: list[str] = []
        current_section = "body"
        in_refs = False
        extract_figs = bool(getattr(settings, "EXTRACT_FIGURES", True))

        for item, _level in dl_doc.iterate_items():
            prov_list = getattr(item, "prov", None) or []
            page_idx = max(0, int(prov_list[0].page_no) - 1) if prov_list else 0

            if isinstance(item, (TitleItem, SectionHeaderItem)):
                txt = str(getattr(item, "text", "") or "").strip()
                if not txt:
                    continue
                if _REF_HEADING_RE.match(txt):
                    in_refs = True
                    current_section = "references"
                    continue
                if not in_refs:
                    current_section = _detect_section_label(txt, current_section)
                    pages_map.setdefault(page_idx, []).append(
                        ParsedBlock(
                            block_type="heading",
                            text=txt,
                            page=page_idx,
                            section=current_section,
                            raw_text=txt,
                        )
                    )
                    page_raw_parts.setdefault(page_idx, []).append(txt)
                continue

            if isinstance(item, TableItem):
                rows: list[list[str]] = []
                md = ""
                try:
                    df = item.export_to_dataframe(doc=dl_doc)
                    rows = [list(map(str, df.columns))] + [
                        [str(v) for v in row] for row in df.values.tolist()
                    ]
                    md = table_to_markdown(rows)
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[DOCLING] dataframe export failed p={page_idx}: {exc}")
                    try:
                        md = str(item.export_to_markdown(doc=dl_doc) or "").strip()
                    except Exception as exc2:  # noqa: BLE001
                        logger.warning(f"[DOCLING] table export failed p={page_idx}: {exc2}")
                        md = ""
                if not md:
                    continue
                caption = ""
                try:
                    caption = str(item.caption_text(doc=dl_doc) or "").strip()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[DOCLING] table caption skipped p={page_idx}: {exc}")
                caption = caption or f"Table on page {page_idx + 1}"
                tables.append(ParsedTable(page=page_idx, caption=caption, rows=rows, markdown=md))
                if not in_refs:
                    pages_map.setdefault(page_idx, []).append(
                        ParsedBlock(
                            block_type="table",
                            text=f"{caption}\n{md}",
                            page=page_idx,
                            section=current_section if current_section != "body" else "results",
                            caption=caption,
                            rows=rows,
                            raw_text=md,
                        )
                    )
                    page_raw_parts.setdefault(page_idx, []).append(f"{caption}\n{md}")
                continue

            if isinstance(item, PictureItem):
                caption = ""
                try:
                    caption = str(item.caption_text(doc=dl_doc) or "").strip()
                except Exception as exc:  # noqa: BLE001
                    logger.debug(f"[DOCLING] picture caption skipped p={page_idx}: {exc}")
                caption = caption or f"Figure on page {page_idx + 1}"
                img_bytes: bytes | None = None
                w, h = 0, 0
                if extract_figs:
                    try:
                        pil_img = item.get_image(dl_doc)
                        if pil_img is not None:
                            w, h = pil_img.size
                            if w >= _MIN_FIGURE_DIM and h >= _MIN_FIGURE_DIM:
                                if pil_img.mode not in ("RGB", "RGBA"):
                                    pil_img = pil_img.convert("RGB")
                                buf = io.BytesIO()
                                pil_img.save(buf, format="PNG")
                                img_bytes = buf.getvalue()
                    except Exception as exc:  # noqa: BLE001
                        logger.debug(f"[DOCLING] figure crop skipped p={page_idx}: {exc}")
                if img_bytes is not None or (caption and not caption.startswith("Figure on page ")):
                    figures.append(
                        ParsedFigure(
                            page=page_idx,
                            caption=caption,
                            width=w,
                            height=h,
                            image_bytes=img_bytes,
                            image_ext="png",
                        )
                    )
                if not in_refs and caption:
                    pages_map.setdefault(page_idx, []).append(
                        ParsedBlock(
                            block_type="figure_caption",
                            text=caption,
                            page=page_idx,
                            section=current_section,
                            caption=caption,
                            raw_text=caption,
                        )
                    )
                    page_raw_parts.setdefault(page_idx, []).append(caption)
                continue

            if isinstance(item, FormulaItem):
                txt = str(getattr(item, "text", "") or "").strip()
                if txt and not in_refs:
                    pages_map.setdefault(page_idx, []).append(
                        ParsedBlock(
                            block_type="equation",
                            text=txt,
                            page=page_idx,
                            section=current_section,
                            raw_text=txt,
                        )
                    )
                    page_raw_parts.setdefault(page_idx, []).append(txt)
                continue

            txt = str(getattr(item, "text", "") or "").strip()
            if not txt:
                continue
            if in_refs:
                ref_parts.append(txt)
                pages_map.setdefault(page_idx, []).append(
                    ParsedBlock(
                        block_type="reference",
                        text=txt,
                        page=page_idx,
                        section="references",
                        raw_text=txt,
                    )
                )
            else:
                pages_map.setdefault(page_idx, []).append(
                    ParsedBlock(
                        block_type="paragraph",
                        text=txt,
                        page=page_idx,
                        section=current_section,
                        raw_text=txt,
                    )
                )
                page_raw_parts.setdefault(page_idx, []).append(txt)

        if extract_figs and not any(f.image_bytes for f in figures):
            try:
                fallback_figs = extract_figures_from_pdf(pdf_path)
                if fallback_figs:
                    figures = fallback_figs
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[DOCLING] fallback figure extraction failed: {exc}")

        pages = [
            ParsedPage(
                page=idx,
                blocks=pages_map[idx],
                raw_text="\n".join(page_raw_parts.get(idx, [])),
            )
            for idx in sorted(pages_map.keys())
        ]
        return ParsedDocument(
            pages=pages,
            tables=tables,
            figures=figures,
            references_raw="\n\n".join(p for p in ref_parts if p),
            parser_name=self.name,
        )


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
