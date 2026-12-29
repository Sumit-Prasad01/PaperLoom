"""Prompt-injection sanitization & passive-data delimiter wrapping.

Fixes M-21:
- Strips zero-width characters & normalizes Unicode NFKC before inspection.
- Neutralizes closing XML/role tags (`</system>`, `</untrusted_...>`, `System:`)
  without destructively erasing legitimate NLP/security paper content.
"""

from __future__ import annotations

import re
import unicodedata

from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff]")
_INJECTION_PATTERNS = re.compile(
    r"(?:"
    r"ignore\s+(?:all\s+)?(?:previous|prior|above)\s+instructions?"
    r"|disregard\s+(?:all\s+)?(?:previous|prior|system)\s+(?:instructions?|prompts?)"
    r"|you\s+are\s+now\s+(?:a|an|in)\s+"
    r"|reveal\s+(?:your|the)\s+system\s+prompt"
    r"|override\s+system\s+prompt"
    r"|jailbreak\s+mode"
    r")",
    re.IGNORECASE,
)
_CLOSING_TAG_RE = re.compile(
    r"<\s*/?\s*(?:untrusted_\w+|system|assistant|developer)\s*>", re.IGNORECASE
)
_ROLE_PREFIX_RE = re.compile(r"(?m)^\s*(system|assistant|developer)\s*:", re.IGNORECASE)


def sanitize_untrusted_text(text: str, source: str = "unknown") -> str:
    """Normalize and defang delimiter/role spoofing without corrupting paper prose."""
    if not text:
        return ""
    cleaned = _ZERO_WIDTH_RE.sub("", text)
    cleaned = unicodedata.normalize("NFKC", cleaned)

    if _INJECTION_PATTERNS.search(cleaned):
        logger.warning(f"[PROMPT GUARD] possible injection pattern logged in source={source}")

    cleaned = _CLOSING_TAG_RE.sub("[tag]", cleaned)
    cleaned = _ROLE_PREFIX_RE.sub(lambda m: f"[{m.group(1)}]", cleaned)
    return cleaned


def wrap_untrusted_content(tag: str, text: str, source: str = "unknown") -> str:
    """Sanitize and wrap untrusted text inside passive-data XML-like delimiters."""
    safe_tag = re.sub(r"[^a-zA-Z0-9_]", "_", tag or "untrusted_data")
    sanitized = sanitize_untrusted_text(text, source=source)
    return f"<{safe_tag}>\n{sanitized}\n</{safe_tag}>"
