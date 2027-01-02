"""Priority-windowed knowledge triple extraction stage."""

from __future__ import annotations

from typing import Any

from src.paperloom.domain.prompts import PROMPT_VERSIONS, TRIPLE_EXTRACTION_PROMPT, wrap_data
from src.paperloom.domain.schemas import RELATION_ALIASES, VALID_RELATIONS, TripleListOutput
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.knowledge_graph.canonicalize import canonicalize_triples
from src.paperloom.pipeline.stages.common import DIGIT_PUNCT_RE, PURE_FORMULA_RE, clean_text
from src.paperloom.utils.logger import get_logger
from src.paperloom.utils.text_utils import strip_latex_subscript

logger = get_logger(__name__)


def _build_triple_windows(
    sections: dict[str, str],
    *,
    window_chars: int = 6000,
    max_windows: int = 3,
) -> list[str]:
    buckets = [
        " ".join(
            p for p in (sections.get("results", ""), sections.get("tables", "")) if p.strip()
        ).strip(),
        " ".join(
            p for p in (sections.get("methodology", ""), sections.get("body", "")) if p.strip()
        ).strip(),
        " ".join(
            p
            for p in (
                sections.get("abstract", ""),
                sections.get("conclusion", ""),
                sections.get("limitations", ""),
                sections.get("future_work", ""),
            )
            if p.strip()
        ).strip(),
    ]
    non_empty = [b for b in buckets if b]
    combined = clean_text(" ".join(non_empty), window_chars * max_windows)
    if len(combined) < 80:
        return []
    if len(combined) <= 6500:
        return [combined]

    windows: list[str] = []
    for raw in non_empty:
        cleaned = clean_text(raw, window_chars)
        if len(cleaned) >= 80:
            windows.append(cleaned)
            if len(windows) >= max_windows:
                break
    return windows or [combined[:6500]]


async def extract_triples(
    sections: dict[str, str],
    entities: dict[str, Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
    alias_lookup: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    llm = client or ollama_client
    windows = _build_triple_windows(sections)
    if not windows:
        logger.warning("[TRIPLES] input text <80 chars after cleaning; returning []")
        return []

    def _clean_list(key: str) -> str:
        items = [strip_latex_subscript(str(e)) for e in (entities.get(key) or [])[:15]]
        return ", ".join(dict.fromkeys(x for x in items if x)) or "none"

    inventory = (
        f"Models: {_clean_list('models')}\n"
        f"Datasets: {_clean_list('datasets')}\n"
        f"Metrics: {_clean_list('metrics')}\n"
        f"Methods: {_clean_list('methods')}\n\n"
    )

    candidates: list[dict[str, Any]] = []
    for w_text in windows:
        prompt = TRIPLE_EXTRACTION_PROMPT.format(
            data=wrap_data(
                "untrusted_paper_text", f"{inventory}Text:\n{w_text}", "triple_extraction"
            )
        )
        parsed, _ = await llm.structured_chat(
            prompt,
            TripleListOutput,
            model=model,
            max_tokens=2400,
            max_repairs=1,
            priority=Priority.ANALYSIS,
        )
        for t in parsed.triples:
            s = t.subject.strip()
            r = RELATION_ALIASES.get(t.relation.strip().upper(), t.relation.strip().upper())
            o = t.object.strip()
            if r not in VALID_RELATIONS or s.lower() == o.lower():
                continue
            if PURE_FORMULA_RE.match(s) or PURE_FORMULA_RE.match(o):
                continue
            if not DIGIT_PUNCT_RE.sub("", s) or not DIGIT_PUNCT_RE.sub("", o):
                continue
            candidates.append(
                {
                    "subject": s,
                    "relation": r,
                    "object": o,
                    "confidence": t.confidence,
                    "prompt_version": PROMPT_VERSIONS["triple_extraction"],
                }
            )

    canonical = canonicalize_triples(candidates, alias_lookup)
    canonical.sort(key=lambda x: (0 if x["relation"] == "ACHIEVES" else 1, -x["confidence"]))
    return canonical[:25]
