"""Single-stage Ollama paper summarization."""

from __future__ import annotations

from typing import Any

from src.paperloom.domain.prompts import PROMPT_VERSIONS, SUMMARY_PROMPT, wrap_data
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.pipeline.stages.common import clean_text, pick_section


async def summarize_paper(
    sections: dict[str, str],
    entities: dict[str, Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, str]:
    llm = client or ollama_client
    raw_block = "\n\n".join(
        [
            f"Abstract: {pick_section(sections, ('abstract',), 1800)}",
            f"Introduction: {pick_section(sections, ('introduction',), 1500)}",
            f"Methodology: {pick_section(sections, ('methodology', 'body'), 3000)}",
            f"Results: {pick_section(sections, ('results', 'discussion'), 3000)}",
            f"Tables: {clean_text(sections.get('tables', ''), 1800)}",
            f"Conclusion: {pick_section(sections, ('conclusion', 'limitations', 'future_work'), 1500)}",
            f"Models: {', '.join((entities.get('models') or [])[:10])}",
            f"Datasets: {', '.join((entities.get('datasets') or [])[:10])}",
            f"Metrics: {', '.join((entities.get('metrics') or [])[:10])}",
            f"Methods: {', '.join((entities.get('methods') or [])[:10])}",
        ]
    )
    prompt = SUMMARY_PROMPT.format(data=wrap_data("untrusted_paper_content", raw_block, "summary"))
    msg = await llm.chat(
        prompt,
        model=model,
        temperature=0.1,
        max_tokens=1200,
        priority=Priority.ANALYSIS,
    )
    text = msg.content.strip()
    if not text:
        raise RuntimeError("Ollama returned empty summary.")
    return {
        "comprehensive": text,
        "overall": text,
        "prompt_version": PROMPT_VERSIONS["summary"],
    }
