"""Shared text-cleaning and section selection helpers for pipeline stages."""

from __future__ import annotations

import re
from typing import Any

LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\{[^}]*\}")
INLINE_MATH_RE = re.compile(r"\$(?!\s*\d+(?:\.\d+)?[BMKbm k]?\b)[^$\n]{1,60}\$")
PURE_FORMULA_RE = re.compile(r"^[\d\s+\-*/=<>.,\\{}()\[\]|;:]+$")
DIGIT_PUNCT_RE = re.compile(r"[\d\s.]")
YEAR_RE = re.compile(
    r"\b(19[7-9]\d|20[0-3]\d)\b(?![\s]*(?:dim|token|px|epoch|param|bit|byte|mb|gb))", re.I
)


def clean_text(text: str, max_chars: int) -> str:
    s = LATEX_CMD_RE.sub(" ", text or "")
    s = INLINE_MATH_RE.sub(" ", s)
    s = " ".join(s.split())
    return s[:max_chars]


def pick_section(sections: dict[str, str], keys: tuple[str, ...], limit: int) -> str:
    parts = [sections.get(k, "") for k in keys if sections.get(k)]
    return clean_text(" ".join(parts), limit)


def paper_summary_text(paper: Any) -> str:
    """Return best available summary text (refined summary falling back to comprehensive)."""
    refined = getattr(paper, "refined_summary", None)
    if refined:
        return str(refined)
    summaries = getattr(paper, "summaries", None) or {}
    if isinstance(summaries, dict):
        return str(summaries.get("comprehensive") or "")
    return ""
