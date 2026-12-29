"""Offline local PDF reference parser & sibling-paper cross-linker (zero external APIs).

Fixes H-23: anchors venue stripping to sentence boundaries + case-sensitive `In\\b`
so titles like `"Transformers in Vision"` and `"Main topic"` are never truncated!
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional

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


def normalize_title(title: str) -> str:
    return _NON_ALNUM_RE.sub(" ", (title or "").lower()).strip()


def clean_reference_title(raw_title: str) -> str:
    cleaned = _VENUE_TAIL_RE.sub("", (raw_title or "").strip())
    return cleaned.strip(' .;,"“”')


def parse_references_raw(references_raw: str, max_refs: int = 80) -> List[Dict[str, Any]]:
    """Parse raw PDF references section strictly offline into structured records."""
    text = (references_raw or "").strip()
    if not text:
        return []

    blocks = [b.strip() for b in _SPLIT_NUM_RE.split(text) if len(b.strip()) >= 15]
    if len(blocks) <= 1:
        blocks = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]

    parsed: List[Dict[str, Any]] = []
    for block in blocks[:max_refs]:
        clean = _LEADING_NUM_RE.sub("", " ".join(block.split())).strip()
        doi_m = _DOI_RE.search(clean)
        arxiv_m = _ARXIV_RE.search(clean)
        year_m = _YEAR_RE.search(clean)
        year = int(year_m.group(1)) if year_m else None

        quoted = _QUOTED_TITLE_RE.search(clean)
        authors: List[str] = []
        if quoted:
            title = clean_reference_title(quoted.group(1))
            prefix = clean[: quoted.start()].strip(" .,;:")
            if prefix:
                authors = [a.strip() for a in re.split(r",|\band\b", prefix) if a.strip()][:8]
        else:
            # Heuristic: Authors. Title. Venue...
            parts = [p.strip() for p in re.split(r"\.\s+", clean) if p.strip()]
            if len(parts) >= 2:
                authors = [a.strip() for a in re.split(r",|\band\b", parts[0]) if a.strip()][:8]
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
    refs: List[Dict[str, Any]],
    chat_papers: List[Dict[str, Any]],
    current_paper_id: str,
    threshold: float = 0.80,
) -> List[Dict[str, Any]]:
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
        best_id: Optional[str] = None
        best_score = 0.0
        for pid, cand_norm in candidates:
            if ref_norm == cand_norm or ref_norm in cand_norm or cand_norm in ref_norm:
                best_id, best_score = pid, 1.0
                break
            ratio = SequenceMatcher(None, ref_norm, cand_norm).ratio()
            if ratio > best_score:
                best_id, best_score = pid, ratio
        if best_id and best_score >= threshold:
            ref["linked_paper_id"] = best_id
    return refs
