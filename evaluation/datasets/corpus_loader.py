"""Loader for local arXiv PDFs stored in ``artifacts/corpus/manifest.csv``."""

from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_MANIFEST_PATH = Path("artifacts/corpus/manifest.csv")
_SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+")

_SECTION_HEADERS: List[tuple[str, re.Pattern[str]]] = [
    ("abstract", re.compile(r"^\s*(?:abstract)\s*:?\s*$", re.IGNORECASE)),
    (
        "introduction",
        re.compile(r"^\s*(?:(?:\d+\.?|[ivx]+\.?)\s+)?introduction\s*$", re.IGNORECASE),
    ),
    (
        "methodology",
        re.compile(
            r"^\s*(?:(?:\d+(?:\.\d+)*\.?|[ivx]+\.?)\s+)?(?:method(?:ology|s)?|approach|model(?:\s+architecture)?|architecture|proposed\s+\w+|framework|system(?:\s+overview)?|background)(?:\s+and\s+\w+)?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "results",
        re.compile(
            r"^\s*(?:(?:\d+(?:\.\d+)*\.?|[ivx]+\.?)\s+)?(?:experiments?|experimental\s+(?:setup|results?|evaluation)|results?(?:\s+and\s+discussion)?|evaluation|empirical\s+results?)\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "conclusion",
        re.compile(
            r"^\s*(?:(?:\d+(?:\.\d+)*\.?|[ivx]+\.?)\s+)?(?:conclusions?|discussion|summary|limitations?|future\s+work)(?:\s+and\s+[\w\s]+)?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "references",
        re.compile(
            r"^\s*(?:(?:\d+\.?|[ivx]+\.?)\s+)?(?:references|bibliography)\s*$", re.IGNORECASE
        ),
    ),
]


def _classify_heading(line: str) -> Optional[str]:
    stripped = line.strip()
    if not stripped or len(stripped) > 65 or stripped.endswith("."):
        return None
    for sec_name, pat in _SECTION_HEADERS:
        if pat.match(stripped):
            return sec_name
    return None


def _chunk_sentences(text: str, max_chars: int = 900) -> List[str]:
    sents = [s.strip() for s in _SENT_BOUNDARY_RE.split((text or "").strip()) if s.strip()]
    chunks: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for sent in sents:
        slen = len(sent)
        if buf and cur_len + slen + 1 > max_chars:
            joined = " ".join(buf).strip()
            if len(joined) >= 60:
                chunks.append(joined)
            buf = [sent]
            cur_len = slen
        else:
            buf.append(sent)
            cur_len += slen + (1 if len(buf) > 1 else 0)
        if sum(len(c) for c in chunks) >= 8000:
            break
    if buf:
        joined = " ".join(buf).strip()
        if len(joined) >= 60:
            chunks.append(joined)
    return chunks


def split_text_into_sections(text: str, fallback_abstract: str = "") -> Dict[str, str]:
    """Split extracted PDF text into canonical research-paper sections (`frontmatter` pre-heading)."""
    buckets: Dict[str, List[str]] = {
        "frontmatter": [],
        "abstract": [],
        "introduction": [],
        "methodology": [],
        "results": [],
        "conclusion": [],
    }
    current = "frontmatter"
    in_references = False

    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        heading = _classify_heading(line)
        if heading == "references":
            in_references = True
            continue
        if in_references:
            continue
        if heading is not None:
            current = heading
            continue
        buckets[current].append(line)

    sections = {k: " ".join(v).strip() for k, v in buckets.items() if v}
    if fallback_abstract and len(sections.get("abstract", "")) < 100:
        sections["abstract"] = fallback_abstract.strip()
    return sections


def extract_pdf_text_pymupdf(pdf_path: Path, max_pages: int = 16) -> str:
    import pymupdf

    parts: List[str] = []
    with pymupdf.open(str(pdf_path)) as doc:
        for idx in range(min(len(doc), max_pages)):
            page_text = doc[idx].get_text("text") or ""
            if page_text.strip():
                parts.append(page_text)
    return "\n".join(parts)


def load_corpus_manifest(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    limit: Optional[int] = None,
    require_pdf: bool = True,
) -> List[Dict[str, Any]]:
    if not manifest_path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_pdf = (row.get("pdf_path") or "").replace("\\", "/").strip()
            pdf_path = Path(raw_pdf) if raw_pdf else None
            if require_pdf and (pdf_path is None or not pdf_path.exists()):
                continue
            item = {
                "paper_id": (row.get("arxiv_id") or "").strip(),
                "arxiv_id": (row.get("arxiv_id") or "").strip(),
                "title": (row.get("title") or "").strip(),
                "year": int(row["year"]) if str(row.get("year") or "").isdigit() else 0,
                "authors": (row.get("authors") or "").strip(),
                "abstract": (row.get("abstract") or "").strip(),
                "categories": (row.get("categories") or "").strip(),
                "pdf_path": str(pdf_path) if pdf_path else "",
            }
            if item["paper_id"]:
                rows.append(item)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_corpus_papers(
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    limit: Optional[int] = None,
    max_pages: int = 16,
    exclude_abstract_from_body: bool = False,
) -> List[Dict[str, Any]]:
    entries = load_corpus_manifest(manifest_path=manifest_path, limit=limit, require_pdf=True)
    papers: List[Dict[str, Any]] = []
    for entry in entries:
        pdf_path = Path(entry["pdf_path"])
        raw_text = extract_pdf_text_pymupdf(pdf_path, max_pages=max_pages)
        sections = split_text_into_sections(raw_text, fallback_abstract=entry["abstract"])
        body_sections = {k: v for k, v in sections.items() if k not in ("abstract", "frontmatter")}
        if not body_sections and entry["abstract"]:
            body_sections = {"introduction": entry["abstract"]}
        active_sections = body_sections if exclude_abstract_from_body else sections

        chunks: List[Dict[str, str]] = []
        for sec, txt in active_sections.items():
            for piece in _chunk_sentences(txt, max_chars=900):
                chunks.append({"section": sec, "text": piece})

        papers.append(
            {
                **entry,
                "sections": active_sections,
                "body_sections": body_sections,
                "reference_summary": entry["abstract"],
                "chunks": chunks,
            }
        )
    return papers
