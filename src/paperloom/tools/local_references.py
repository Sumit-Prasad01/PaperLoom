"""Offline local PDF reference parser & sibling-paper cross-linker (zero external APIs).

Fixes H-23: anchors venue stripping to sentence boundaries + case-sensitive `In\\b`
so titles like `"Transformers in Vision"` and `"Main topic"` are never truncated!
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

_SPLIT_NUM_RE = re.compile(r"\n(?=\s*(?:\[\d+\]|\d+\.\s+[A-Z]))")
_DOI_RE = re.compile(r"\b(10\.\d{4,9}/[^\s,;\"'<>]+)", re.IGNORECASE)
_ARXIV_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?)\b", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_QUOTED_TITLE_RE = re.compile(r"[\"“]([^\"”]{8,220})[\"”]")
# Anchored AFTER a period/semicolon or explicit `arXiv:` / `doi:` tag (fixes H-23!)
_VENUE_TAIL_RE = re.compile(
    r"(?:[.;]\s*In\s+[A-Z]|\s+arXiv:\s*\d|\s+doi:\s*10\.|\s+Proceedings\s+of\s+).*$"
)
_LEADING_NUM_RE = re.compile(r"^\s*(?:\[\d+\]|\d+[.)])\s*")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_PAREN_YEAR_RE = re.compile(r"\(((?:19|20)\d{2})\)")
_LAST_INITIAL_RE = re.compile(r"[A-Za-z'’\-]+,\s*[A-Z](?:\.|(?=[,;\s]|$))")
_AUTHOR_SPLIT_LAST_INIT_RE = re.compile(
    r"(?:;\s*|,\s*(?:and|&)\s*|\s+(?:and|&)\s+|(?<=\.)\s*,\s*|(?<=,\s[A-Z])\s*,\s*)"
)
_SENTENCE_SPLIT_NO_INITIAL_RE = re.compile(
    r"(?:\.\s+(?=[A-Z][a-z]{2,}\s+[A-Za-z])|(?<![A-Z])\.\s+)"
)


def normalize_title(title: str) -> str:
    return _NON_ALNUM_RE.sub(" ", (title or "").lower()).strip()


def clean_reference_title(raw_title: str) -> str:
    cleaned = _VENUE_TAIL_RE.sub("", (raw_title or "").strip())
    return cleaned.strip(' .;,"“”')


def _extract_year(text: str) -> int | None:
    paren_years = [int(y) for y in _PAREN_YEAR_RE.findall(text) if 1950 <= int(y) <= 2035]
    if paren_years:
        return paren_years[-1]
    years = [int(y) for y in _YEAR_RE.findall(text) if 1950 <= int(y) <= 2035]
    return years[-1] if years else None


def _split_authors(prefix: str) -> list[str]:
    text = (prefix or "").strip(" ,;")
    if not text:
        return []
    if _LAST_INITIAL_RE.search(text):
        parts = _AUTHOR_SPLIT_LAST_INIT_RE.split(text)
    else:
        parts = re.split(r",|\band\b|\s*&\s*", text.rstrip("."))
    authors = [p.strip(" ,;") for p in parts]
    return [a for a in authors if a and a.lower() not in {"and", "&"}][:8]


def _token_jaccard(a: str, b: str) -> float:
    ta, tb = set(a.split()), set(b.split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def parse_references_raw(references_raw: str, max_refs: int = 80) -> list[dict[str, Any]]:
    """Parse raw PDF references section strictly offline into structured records."""
    text = (references_raw or "").strip()
    if not text:
        return []

    blocks = [b.strip() for b in _SPLIT_NUM_RE.split(text) if len(b.strip()) >= 15]
    if len(blocks) <= 1:
        blocks = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]

    parsed: list[dict[str, Any]] = []
    for block in blocks[:max_refs]:
        clean = _LEADING_NUM_RE.sub("", " ".join(block.split())).strip()
        doi_m = _DOI_RE.search(clean)
        arxiv_m = _ARXIV_RE.search(clean)
        year = _extract_year(clean)

        quoted = _QUOTED_TITLE_RE.search(clean)
        authors: list[str] = []
        if quoted:
            title = clean_reference_title(quoted.group(1))
            prefix = clean[: quoted.start()].strip(" ,;:")
            if prefix:
                authors = _split_authors(prefix)
        else:
            # Heuristic: Authors. Title. Venue... (avoid splitting on single-letter initials)
            parts = [p.strip() for p in _SENTENCE_SPLIT_NO_INITIAL_RE.split(clean) if p.strip()]
            if len(parts) >= 2:
                authors = _split_authors(parts[0])
                title = clean_reference_title(parts[1])
            else:
                title = clean_reference_title(clean[:200])

        if not title:
            continue
        parsed.append(
            {
                "raw_text": clean[:600],
                "title": title[:300],
                "authors": authors,
                "year": year,
                "doi": doi_m.group(1).rstrip(".,;)") if doi_m else None,
                "arxiv_id": arxiv_m.group(1) if arxiv_m else None,
                "linked_paper_id": None,
            }
        )
    return parsed


def link_local_papers(
    refs: list[dict[str, Any]],
    chat_papers: list[dict[str, Any]],
    current_paper_id: str,
    threshold: float = 0.80,
) -> list[dict[str, Any]]:
    """Cross-link parsed references against other PDFs uploaded in the same chat."""
    candidates = [
        (str(p["id"]), normalize_title(str(p.get("title") or p.get("filename") or "")))
        for p in chat_papers
        if str(p["id"]) != str(current_paper_id)
    ]
    candidates = [(pid, norm) for pid, norm in candidates if len(norm) >= 6]
    if not candidates:
        return refs

    for ref in refs:
        ref_norm = normalize_title(ref.get("title", ""))
        if len(ref_norm) < 6:
            continue
        best_id: str | None = None
        best_score = 0.0
        for pid, cand_norm in candidates:
            if ref_norm == cand_norm:
                best_id, best_score = pid, 1.0
                break
            ratio = SequenceMatcher(None, ref_norm, cand_norm).ratio()
            if (
                ratio >= threshold
                and _token_jaccard(ref_norm, cand_norm) >= 0.65
                and ratio > best_score
            ):
                best_id, best_score = pid, ratio
        if best_id and best_score >= threshold:
            ref["linked_paper_id"] = best_id
    return refs
