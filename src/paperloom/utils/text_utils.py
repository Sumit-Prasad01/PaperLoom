"""Shared text-cleaning, title normalization, and JSON extraction helpers."""

from __future__ import annotations

import json
import re
from typing import Any

_HYPHEN_SPLIT_RE = re.compile(r"(\w+)-\s+(\w+)")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_UUID_PREFIX_RE = re.compile(r"^[a-f0-9]{32}_")
_PDF_EXT_RE = re.compile(r"\.pdf$", re.IGNORECASE)
_OUTER_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# Restrict subscript stripping to unambiguous CamelCase+lowercase math artifacts (fixes H-23).
# Never strips real English/ML words like Dropout, Layout, Retrieval, CrossRef, Minimax.
_CAMEL_SUBSCRIPT_RE = re.compile(
    r"^([A-Z][a-z]+[A-Z][a-zA-Z0-9]*)(prod|mse|mae|opt|est|err|lat|mem|init)$"
)


def clean_hyphenated_text(text: str) -> str:
    """Join mid-word hyphen splits from PDFs and collapse repeated horizontal spaces."""
    if not text:
        return ""
    cleaned = _HYPHEN_SPLIT_RE.sub(r"\1\2", text)
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def clean_paper_title(filename: str, default: str = "") -> str:
    """Strip upload UUID prefix and .pdf suffix, returning a human-readable title."""
    name = filename or default
    if not name:
        return default
    name = _UUID_PREFIX_RE.sub("", name)
    name = _PDF_EXT_RE.sub("", name)
    return name.replace("_", " ").strip() or default


def strip_latex_subscript(name: str) -> str:
    """Strip trailing LaTeX math subscript artifacts only from CamelCase model names."""
    if not name:
        return name
    m = _CAMEL_SUBSCRIPT_RE.match(name.strip())
    return m.group(1) if m else name


def strip_control_chars(text: str) -> str:
    """Replace ASCII control characters with spaces for safe JSON parsing."""
    return _CONTROL_CHARS_RE.sub(" ", text)


def strip_markdown_fences(raw: str) -> str:
    """Remove only outer wrapping Markdown code fences (preserves interior text)."""
    return _OUTER_FENCE_RE.sub("", (raw or "").strip()).strip()


def decode_first_json(raw: str, *, allow_array: bool = True) -> Any:
    """Decode the first valid JSON object (or array when `allow_array=True`) using raw_decode."""
    if not raw:
        raise ValueError("Empty LLM response")
    try:
        data = json.loads(raw)
        if allow_array or isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    open_chars = "{[" if allow_array else "{"
    for idx, ch in enumerate(raw):
        if ch in open_chars:
            try:
                obj, _ = decoder.raw_decode(raw[idx:])
                if allow_array or isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue
    if allow_array:
        raise ValueError("No valid JSON object or array found in response")
    raise ValueError("No JSON object found in response")


def parse_llm_json(raw: str) -> dict[str, Any]:
    """Extract and parse the first valid JSON object from an LLM response using raw_decode."""
    cleaned = strip_control_chars(strip_markdown_fences(raw))
    parsed = decode_first_json(cleaned, allow_array=False)
    if not isinstance(parsed, dict):
        raise ValueError("No JSON object found in response")
    return parsed
