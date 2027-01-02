"""PyMuPDF geometry, caption matching, figure extraction, and two-column block ordering."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from src.paperloom.rag.pdf.protocol import (
    FIGURE_CAPTION_RE,
    MIN_FIGURE_DIM,
    REF_HEADING_RE,
    ParsedFigure,
)
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)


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
    return _match_nearest_caption(raw_blocks, img_bbox, FIGURE_CAPTION_RE, fallback)


def extract_figures_from_pdf(
    pdf_path: str,
    min_dim: int = MIN_FIGURE_DIM,
    *,
    caption_fn: Callable[[Any, tuple[float, float, float, float], str], str] | None = None,
    doc: Any | None = None,
) -> list[ParsedFigure]:
    """Extract embedded raster figures (>= min_dim px) and pair with nearest captions."""
    import pymupdf

    matcher = caption_fn or _match_nearest_figure_caption
    figures: list[ParsedFigure] = []
    seen_xrefs: set[int] = set()
    opened: Any = None if doc is not None else pymupdf.open(pdf_path)
    pdf_doc: Any = doc if doc is not None else opened
    try:
        for page_idx, page in enumerate(pdf_doc):
            for img_info in page.get_images(full=True):
                xref = int(img_info[0])
                if xref in seen_xrefs:
                    continue
                try:
                    extracted = pdf_doc.extract_image(xref)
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
                caption = matcher(page, bbox, f"Figure on page {page_idx + 1}")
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
    finally:
        if opened is not None:
            opened.close()
    return figures


def _order_two_column_blocks(
    items: list[dict[str, Any]], page_width: float
) -> list[dict[str, Any]]:
    if len(items) < 2 or page_width <= 0:
        return sorted(items, key=lambda b: (b["bbox"][1], b["bbox"][0]))

    ref_blocks = [
        b
        for b in items
        if b.get("kind") == "text"
        and REF_HEADING_RE.match((b.get("text") or "").splitlines()[0].strip())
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
