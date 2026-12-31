"""Docling structured PDF backend with locked converter.convert() and release hook (F-19)."""

from __future__ import annotations

import gc
import io
import threading
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.rag.pdf.protocol import (
    MIN_FIGURE_DIM,
    REF_HEADING_RE,
    ParsedBlock,
    ParsedDocument,
    ParsedFigure,
    ParsedPage,
    ParsedTable,
    detect_section_label,
    table_to_markdown,
)
from src.paperloom.rag.pdf.pymupdf_backend import extract_figures_from_pdf
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_DOCLING_LOCK = threading.Lock()
_DOCLING_CONVERTER: Any = None


def _build_docling_pipeline_options(
    enable_ocr: bool | None = None,
    device: str | None = None,
    extract_figures: bool | None = None,
) -> Any:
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
    global _DOCLING_CONVERTER
    if _DOCLING_CONVERTER is None:
        from docling.datamodel.base_models import InputFormat
        from docling.document_converter import DocumentConverter, PdfFormatOption

        pipeline_opts = _build_docling_pipeline_options()
        _DOCLING_CONVERTER = DocumentConverter(
            format_options={
                InputFormat.PDF: PdfFormatOption(pipeline_options=pipeline_opts),
            }
        )
    return _DOCLING_CONVERTER


def release_docling() -> None:
    """Release the cached Docling converter singleton to reclaim CPU RAM."""
    global _DOCLING_CONVERTER
    with _DOCLING_LOCK:
        _DOCLING_CONVERTER = None
    gc.collect()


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

        # Serialize BOTH initialization and convert() — Docling converters are not thread-safe (F-19).
        with _DOCLING_LOCK:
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
                if REF_HEADING_RE.match(txt):
                    in_refs = True
                    current_section = "references"
                    continue
                if not in_refs:
                    current_section = detect_section_label(txt, current_section)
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
                            if w >= MIN_FIGURE_DIM and h >= MIN_FIGURE_DIM:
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
