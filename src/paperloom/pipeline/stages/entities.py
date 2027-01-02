"""Entity extraction and paper-year detection stage."""

from __future__ import annotations

from typing import Any

from src.paperloom.domain.prompts import EXTRACTION_PROMPT, PROMPT_VERSIONS, wrap_data
from src.paperloom.domain.schemas import ExtractedEntities
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.pipeline.stages.common import YEAR_RE, clean_text, pick_section


async def extract_entities(
    sections: dict[str, str],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    llm = client or ollama_client
    body_text = "\n\n".join(
        [
            f"ABSTRACT: {pick_section(sections, ('abstract',), 2000)}",
            f"INTRODUCTION: {pick_section(sections, ('introduction',), 1500)}",
            f"METHODOLOGY: {pick_section(sections, ('methodology', 'body'), 2500)}",
            f"RESULTS: {pick_section(sections, ('results', 'discussion'), 2500)}",
            f"CONCLUSION: {pick_section(sections, ('conclusion', 'limitations', 'future_work'), 1200)}",
            f"RESULTS TABLES: {clean_text(sections.get('tables', ''), 2500) or 'none'}",
        ]
    )
    prompt = EXTRACTION_PROMPT.format(
        data=wrap_data("untrusted_paper_sections", body_text, "extraction")
    )
    parsed, meta = await llm.structured_chat(
        prompt,
        ExtractedEntities,
        model=model,
        max_tokens=1500,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    out = parsed.model_dump()
    out["prompt_version"] = PROMPT_VERSIONS["extraction"]
    out["repaired"] = meta["repaired"]
    return out


def extract_paper_year(entities: dict[str, Any], text: str = "") -> int | None:
    raw_yr = str((entities or {}).get("year") or "").strip()
    if raw_yr.isdigit() and 1970 <= int(raw_yr) <= 2039:
        return int(raw_yr)
    m = YEAR_RE.search((text or "")[:1500])
    return int(m.group(1)) if m else None
