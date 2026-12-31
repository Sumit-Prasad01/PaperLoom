"""BibTeX, RIS, Markdown, DOCX, LaTeX bibliography exporters and BibTeX/CSV importers."""

from __future__ import annotations

import csv
import io
import re
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any

from src.research_intelligence_system.utils.text_utils import clean_paper_title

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
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_BIB_FIELD_NAME_RE = re.compile(r"\s*(\w+)\s*=\s*")


def _clean_ris(val: Any) -> str:
    return str(val or "").replace("\r", " ").replace("\n", " ").strip()


def escape_latex(text: str) -> str:
    return _LATEX_SPECIAL_RE.sub(lambda m: _LATEX_SPECIAL_MAP[m.group(0)], str(text or ""))


def _escape_bib(text: str) -> str:
    cleaned = str(text or "").replace("\r", " ").replace("\n", " ")
    cleaned = cleaned.replace("\\", r"\\").replace("%", r"\%").replace('"', r"\"")
    cleaned = cleaned.replace("{", "").replace("}", "")
    return cleaned.strip()


def _make_citekey(entry: dict[str, Any], used: set[str]) -> str:
    authors = entry.get("authors") or []
    first_author = str(authors[0]) if authors else "paper"
    surname = _NON_ALNUM_RE.sub("", first_author.split()[-1].lower()) or "paper"
    year = str(entry.get("year") or "nd")
    title = str(entry.get("title") or "work")
    first_word = next(
        (w for w in _NON_ALNUM_RE.sub(" ", title.lower()).split() if len(w) >= 3),
        "work",
    )
    base = f"{surname}{year}{first_word}"
    key = base
    n = 2
    while key in used:
        key = f"{base}{n}"
        n += 1
    used.add(key)
    return key


def collect_bibliographic_entries(
    papers: Sequence[dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
) -> list[dict[str, Any]]:
    """Collect deduplicated bibliographic records across uploaded papers and local references."""
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _add(item: dict[str, Any], default_source: str) -> None:
        title = str(item.get("title") or "").strip()
        if not title:
            return
        doi = str(item.get("doi") or "").strip().lower()
        arxiv_id = str(item.get("arxiv_id") or "").strip().lower()
        dedupe = (
            f"doi:{doi}"
            if doi
            else f"arxiv:{arxiv_id}"
            if arxiv_id
            else f"title:{_NON_ALNUM_RE.sub(' ', title.lower()).strip()}"
        )
        if dedupe in seen:
            return
        seen.add(dedupe)
        entries.append(
            {
                "title": title,
                "authors": [str(a) for a in (item.get("authors") or []) if str(a).strip()],
                "year": item.get("year") or "",
                "venue": str(item.get("venue") or "").strip(),
                "doi": doi,
                "arxiv_id": arxiv_id,
                "url": str(item.get("url") or "").strip(),
                "source": str(item.get("resolved_source") or item.get("source") or default_source),
            }
        )

    for p in papers or []:
        ents = p.get("entities") or {}
        _add(
            {
                "title": ents.get("title") or clean_paper_title(p.get("filename", "")),
                "authors": ents.get("authors") or [],
                "year": ents.get("year") or "",
                "doi": ents.get("doi") or "",
                "arxiv_id": ents.get("arxiv_id") or "",
                "source": "uploaded",
            },
            default_source="uploaded",
        )
        if include_related:
            for rel in p.get("similar_papers") or []:
                _add(rel, default_source="related")
        if include_resolved_refs:
            for ref in p.get("references") or []:
                if ref.get("title"):
                    _add(ref, default_source="reference")

    return entries


def build_bibtex(
    papers: Sequence[dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
    extra_entries: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render BibTeX (.bib) string for uploaded and parsed reference papers."""
    entries = collect_bibliographic_entries(
        papers,
        include_related=include_related,
        include_resolved_refs=include_resolved_refs,
    )
    for ex in extra_entries or []:
        if ex.get("title"):
            entries.append(ex)

    used_keys: set[str] = set()
    blocks: list[str] = []
    for entry in entries:
        key = _make_citekey(entry, used_keys)
        entry_type = "article" if entry.get("venue") else "misc"
        fields = [f"  title = {{{_escape_bib(entry['title'])}}}"]
        if entry.get("authors"):
            auth_str = " and ".join(_escape_bib(a) for a in entry["authors"])
            fields.append(f"  author = {{{auth_str}}}")
        if entry.get("year"):
            fields.append(f"  year = {{{_escape_bib(str(entry['year']))}}}")
        if entry.get("venue"):
            fields.append(f"  journal = {{{_escape_bib(entry['venue'])}}}")
        if entry.get("doi"):
            fields.append(f"  doi = {{{_escape_bib(entry['doi'])}}}")
        if entry.get("arxiv_id"):
            fields.append(f"  eprint = {{{_escape_bib(entry['arxiv_id'])}}}")
            fields.append("  archivePrefix = {arXiv}")
        if entry.get("url"):
            fields.append(f"  url = {{{_escape_bib(entry['url'])}}}")
        blocks.append(f"@{entry_type}{{{key},\n" + ",\n".join(fields) + "\n}")

    return "\n\n".join(blocks) + ("\n" if blocks else "")


def build_ris(
    papers: Sequence[dict[str, Any]],
    include_related: bool = True,
    include_resolved_refs: bool = True,
    extra_entries: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render RIS format string with CR/LF stripped to prevent field injection."""
    entries = collect_bibliographic_entries(
        papers,
        include_related=include_related,
        include_resolved_refs=include_resolved_refs,
    )
    for ex in extra_entries or []:
        if ex.get("title"):
            entries.append(ex)

    blocks: list[str] = []
    for entry in entries:
        lines = ["TY  - JOUR", f"TI  - {_clean_ris(entry['title'])}"]
        for author in entry.get("authors") or []:
            lines.append(f"AU  - {_clean_ris(author)}")
        if entry.get("year"):
            lines.append(f"PY  - {_clean_ris(entry['year'])}")
        if entry.get("venue"):
            lines.append(f"JO  - {_clean_ris(entry['venue'])}")
        if entry.get("doi"):
            lines.append(f"DO  - {_clean_ris(entry['doi'])}")
        if entry.get("url"):
            lines.append(f"UR  - {_clean_ris(entry['url'])}")
        elif entry.get("arxiv_id"):
            lines.append(f"UR  - https://arxiv.org/abs/{_clean_ris(entry['arxiv_id'])}")
        lines.append("ER  - ")
        blocks.append("\n".join(lines))

    return "\n\n".join(blocks) + ("\n" if blocks else "")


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
            doc.add_paragraph(str(t), style="List Bullet")

    if lit.get("review_text"):
        doc.add_heading("Synthesis", level=1)
        for para in normalize_review_text(str(lit["review_text"])).split("\n\n"):
            cleaned = para.strip()
            if cleaned:
                doc.add_paragraph(cleaned)

    if lit.get("research_gaps_summary"):
        doc.add_heading("Research Gaps Summary", level=1)
        doc.add_paragraph(str(lit["research_gaps_summary"]).strip())

    if lit.get("future_directions"):
        doc.add_heading("Future Directions", level=1)
        doc.add_paragraph(str(lit["future_directions"]).strip())

    bib = lit.get("bibliography") or []
    if bib:
        doc.add_heading("Bibliography", level=1)
        for b in bib:
            doc.add_paragraph(str(b.get("formatted") or b.get("title", "")))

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
        r"\title{AMARIS Literature Review}",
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


def _iter_bibtex_entries(text: str) -> list[str]:
    """Brace-counting BibTeX entry extractor handling arbitrary nesting & indentation (M-21)."""
    entries: list[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        at = text.find("@", pos)
        if at == -1:
            break
        brace = text.find("{", at + 1)
        if brace == -1:
            break
        depth = 0
        i = brace
        while i < n:
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    entries.append(text[brace + 1 : i])
                    pos = i + 1
                    break
            i += 1
        else:
            break
    return entries


def _parse_bibtex_fields(body: str) -> dict[str, str]:
    comma = body.find(",")
    if comma == -1:
        return {}
    fields: dict[str, str] = {}
    i = comma + 1
    n = len(body)
    while i < n:
        m = _BIB_FIELD_NAME_RE.match(body, i)
        if not m:
            i += 1
            continue
        name = m.group(1).lower()
        i = m.end()
        if i >= n:
            break
        ch = body[i]
        if ch == "{":
            depth = 0
            start = i + 1
            while i < n:
                if body[i] == "{":
                    depth += 1
                elif body[i] == "}":
                    depth -= 1
                    if depth == 0:
                        val = body[start:i]
                        i += 1
                        break
                i += 1
            else:
                val = body[start:]
        elif ch == '"':
            start = i + 1
            i += 1
            while i < n and not (body[i] == '"' and body[i - 1] != "\\"):
                i += 1
            val = body[start:i]
            i += 1
        else:
            start = i
            while i < n and body[i] not in ",\n\r}":
                i += 1
            val = body[start:i]
        fields[name] = re.sub(r"\s+", " ", val).strip(" {}")
        while i < n and body[i] in " \t\r\n,":
            i += 1
    return fields


def parse_zotero_bibtex(text: str) -> list[dict[str, Any]]:
    """Parse BibTeX entries using brace-counting scanner."""
    items: list[dict[str, Any]] = []
    for entry_body in _iter_bibtex_entries(text or ""):
        fields = _parse_bibtex_fields(entry_body)
        title = fields.get("title", "").strip()
        if not title:
            continue
        authors = [a.strip() for a in fields.get("author", "").split(" and ") if a.strip()]
        year_raw = fields.get("year", "")
        year: Any = int(year_raw) if year_raw.isdigit() else ""
        items.append(
            {
                "title": title,
                "authors": authors[:8],
                "year": year,
                "doi": fields.get("doi", "").lower(),
                "arxiv_id": fields.get("eprint", ""),
                "venue": fields.get("journal") or fields.get("booktitle") or "",
                "url": fields.get("url", ""),
                "abstract": fields.get("abstract", "")[:600],
                "source": "bibtex",
                "sources": ["bibtex"],
                "why_suggested": "imported from BibTeX",
            }
        )
    return items


def parse_zotero_csv(text: str) -> list[dict[str, Any]]:
    """Parse bibliographic CSV rows."""
    items: list[dict[str, Any]] = []
    reader = csv.DictReader(io.StringIO(text or ""))
    for row in reader:
        norm = {str(k).strip().lower(): str(v or "").strip() for k, v in row.items() if k}
        title = norm.get("title", "")
        if not title:
            continue
        raw_auth = norm.get("author") or norm.get("authors") or ""
        authors = [a.strip() for a in re.split(r";|\band\b", raw_auth) if a.strip()]
        year_raw = norm.get("publication year") or norm.get("year") or ""
        year: Any = int(year_raw[:4]) if year_raw[:4].isdigit() else ""
        items.append(
            {
                "title": title,
                "authors": authors[:8],
                "year": year,
                "doi": norm.get("doi", "").lower(),
                "arxiv_id": "",
                "venue": norm.get("publication title") or norm.get("venue") or "",
                "url": norm.get("url", ""),
                "abstract": norm.get("abstract note", norm.get("abstract", ""))[:600],
                "source": "csv",
                "sources": ["csv"],
                "why_suggested": "imported from CSV",
            }
        )
    return items
