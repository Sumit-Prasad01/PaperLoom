"""Markdown, DOCX, and LaTeX exporters (re-exports BibTeX/RIS/CSV helpers)."""

from __future__ import annotations

import io
import re
from datetime import UTC, datetime
from typing import Any

from src.paperloom.utils.bib_exporters import (
    _clean_ris as _clean_ris,
)
from src.paperloom.utils.bib_exporters import (
    _escape_bib as _escape_bib,
)
from src.paperloom.utils.bib_exporters import (
    _iter_bibtex_entries as _iter_bibtex_entries,
)
from src.paperloom.utils.bib_exporters import (
    _make_citekey as _make_citekey,
)
from src.paperloom.utils.bib_exporters import (
    _parse_bibtex_fields as _parse_bibtex_fields,
)
from src.paperloom.utils.bib_exporters import (
    build_bibtex as build_bibtex,
)
from src.paperloom.utils.bib_exporters import (
    build_ris as build_ris,
)
from src.paperloom.utils.bib_exporters import (
    collect_bibliographic_entries as collect_bibliographic_entries,
)
from src.paperloom.utils.bib_exporters import (
    parse_zotero_bibtex as parse_zotero_bibtex,
)
from src.paperloom.utils.bib_exporters import (
    parse_zotero_csv as parse_zotero_csv,
)

__all__ = [
    "build_bibtex",
    "build_lit_review_docx",
    "build_lit_review_latex",
    "build_lit_review_markdown",
    "build_ris",
    "collect_bibliographic_entries",
    "escape_latex",
    "normalize_review_text",
    "parse_zotero_bibtex",
    "parse_zotero_csv",
    "strip_xml_control_chars",
]

_LATEX_SPECIAL_MAP = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_SPECIAL_RE = re.compile(r"[\\&%$#_{}~^]")
_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def strip_xml_control_chars(text: Any) -> str:
    """Remove characters forbidden in XML 1.0 (safe for DOCX and GraphML)."""
    return _XML_CTRL_RE.sub("", str(text or ""))


def escape_latex(text: str) -> str:
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_MAP[m.group(0)], str(text or ""))


def normalize_review_text(text: str) -> str:
    """Replace any legacy [PARA] markers with standard blank-line paragraph breaks in O(n) time."""
    raw = str(text or "")
    if "[PARA]" in raw:
        parts = raw.split("[PARA]")
        last_idx = len(parts) - 1
        trimmed = [
            part.rstrip(" \t")
            if idx == 0
            else part.lstrip(" \t")
            if idx == last_idx
            else part.strip(" \t")
            for idx, part in enumerate(parts)
        ]
        raw = "\n\n".join(trimmed)
    return re.sub(r"\n{3,}", "\n\n", raw).strip()


def build_lit_review_markdown(lit: dict[str, Any]) -> str:
    """Render literature review + bibliography as clean Markdown."""
    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    lines = [
        "# Literature Review",
        "",
        f"**Overall Quality:** {float(lit.get('overall_quality') or 0.0):.1f}/10",
        f"**Exported (UTC):** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        "",
    ]
    if themes:
        lines.append("## Themes")
        for t in themes:
            lines.append(f"- {t}")
        lines.append("")
    if lit.get("review_text"):
        lines.extend(["## Synthesis", "", normalize_review_text(str(lit["review_text"])), ""])
    if lit.get("research_gaps_summary"):
        lines.extend(
            ["## Research Gaps Summary", "", str(lit["research_gaps_summary"]).strip(), ""]
        )
    if lit.get("future_directions"):
        lines.extend(["## Future Directions", "", str(lit["future_directions"]).strip(), ""])
    bib = lit.get("bibliography") or []
    if bib:
        lines.extend(["## Bibliography", ""])
        for b in bib:
            lines.append(f"- {b.get('formatted') or b.get('title', '')}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def build_lit_review_docx(lit: dict[str, Any]) -> bytes:
    """Render literature review + bibliography as a DOCX binary using python-docx."""
    from docx import Document

    doc = Document()
    doc.add_heading("Literature Review", level=0)
    doc.add_paragraph(f"Overall Quality: {float(lit.get('overall_quality') or 0.0):.1f}/10")
    doc.add_paragraph(f"Exported (UTC): {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}")

    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    if themes:
        doc.add_heading("Themes", level=1)
        for t in themes:
            doc.add_paragraph(strip_xml_control_chars(t), style="List Bullet")

    if lit.get("review_text"):
        doc.add_heading("Synthesis", level=1)
        for para in normalize_review_text(str(lit["review_text"])).split("\n\n"):
            cleaned = strip_xml_control_chars(para.strip())
            if cleaned:
                doc.add_paragraph(cleaned)

    if lit.get("research_gaps_summary"):
        doc.add_heading("Research Gaps Summary", level=1)
        doc.add_paragraph(strip_xml_control_chars(str(lit["research_gaps_summary"]).strip()))

    if lit.get("future_directions"):
        doc.add_heading("Future Directions", level=1)
        doc.add_paragraph(strip_xml_control_chars(str(lit["future_directions"]).strip()))

    bib = lit.get("bibliography") or []
    if bib:
        doc.add_heading("Bibliography", level=1)
        for b in bib:
            doc.add_paragraph(strip_xml_control_chars(b.get("formatted") or b.get("title", "")))

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


def build_lit_review_latex(lit: dict[str, Any], bib_stem: str = "references") -> str:
    """Render literature review as a self-contained LaTeX document paired with a .bib file."""
    themes = [t if isinstance(t, str) else t.get("gap", str(t)) for t in (lit.get("themes") or [])]
    utc_date = datetime.now(UTC).strftime("%Y-%m-%d")
    lines = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[utf8]{inputenc}",
        r"\usepackage[hidelinks]{hyperref}",
        r"\title{PaperLoom Literature Review}",
        rf"\date{{{utc_date}}}",
        r"\begin{document}",
        r"\maketitle",
        "",
        f"\\noindent\\textbf{{Overall Quality:}} {float(lit.get('overall_quality') or 0.0):.1f}/10",
        "",
    ]
    if themes:
        lines.extend([r"\section{Themes}", r"\begin{itemize}"])
        for t in themes:
            lines.append(rf"  \item {escape_latex(str(t))}")
        lines.extend([r"\end{itemize}", ""])

    if lit.get("review_text"):
        lines.append(r"\section{Synthesis}")
        for para in normalize_review_text(str(lit["review_text"])).split("\n\n"):
            cleaned = para.strip()
            if cleaned:
                lines.append(escape_latex(cleaned))
                lines.append("")

    if lit.get("research_gaps_summary"):
        lines.extend(
            [
                r"\section{Research Gaps Summary}",
                escape_latex(str(lit["research_gaps_summary"]).strip()),
                "",
            ]
        )

    if lit.get("future_directions"):
        lines.extend(
            [
                r"\section{Future Directions}",
                escape_latex(str(lit["future_directions"]).strip()),
                "",
            ]
        )

    bib = lit.get("bibliography") or []
    if bib:
        lines.extend([r"\section*{References}", r"\begin{enumerate}"])
        for b in bib:
            lines.append(rf"  \item {escape_latex(str(b.get('formatted') or b.get('title', '')))}")
        lines.extend([r"\end{enumerate}", ""])
    else:
        lines.extend(
            [
                r"\nocite{*}",
                r"\bibliographystyle{plain}",
                rf"\bibliography{{{escape_latex(bib_stem)}}}",
                "",
            ]
        )

    lines.append(r"\end{document}")
    return "\n".join(lines) + "\n"
