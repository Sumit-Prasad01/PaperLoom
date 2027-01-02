"""Cross-paper comparison and literature review synthesis stages."""

from __future__ import annotations

from typing import Any

from src.paperloom.domain.prompts import (
    COMPARISON_PROMPT,
    LIT_REVIEW_GENERATE_PROMPT,
    LIT_REVIEW_THEMES_PROMPT,
    PROMPT_VERSIONS,
    wrap_data,
)
from src.paperloom.domain.schemas import (
    ComparisonOutput,
    LiteratureReviewOutput,
    ThemesOutput,
)
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.pipeline.stages.common import paper_summary_text
from src.paperloom.utils.exporters import normalize_review_text


async def compare_papers(
    analyses: list[Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    if not analyses:
        return {
            "comparison_table": {"headers": [], "rows": []},
            "ranking": [],
            "evolution_trends": "",
            "positioning": "",
        }
    llm = client or ollama_client
    parts: list[str] = []
    for i, a in enumerate(analyses, start=1):
        ents = a.entities or {}
        summary = paper_summary_text(a)[:900]
        parts.append(
            f"Paper {i}: {a.filename} (year={a.paper_year or 'unknown'})\n"
            f"  Models: {', '.join((ents.get('models') or [])[:8])}\n"
            f"  Datasets: {', '.join((ents.get('datasets') or [])[:8])}\n"
            f"  Metrics: {', '.join((ents.get('metrics') or [])[:8])}\n"
            f"  Summary: {summary}"
        )
    prompt = COMPARISON_PROMPT.format(
        data=wrap_data("untrusted_papers_comparison", "\n\n".join(parts), "comparison")
    )
    parsed, _ = await llm.structured_chat(
        prompt,
        ComparisonOutput,
        model=model,
        max_tokens=1800,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    out = parsed.model_dump()
    out["prompt_version"] = PROMPT_VERSIONS["comparison"]
    return out


async def generate_literature_review(
    analyses: list[Any],
    comparison: dict[str, Any] | None = None,
    bibliography: list[dict[str, Any]] | None = None,
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    if not analyses:
        return {
            "themes": [],
            "review_text": "",
            "research_gaps_summary": "",
            "future_directions": "",
            "overall_quality": 0.0,
            "bibliography": [],
        }
    llm = client or ollama_client
    paper_blocks: list[str] = []
    per_paper_budget = max(400, min(1400, 12000 // max(1, len(analyses))))
    for i, a in enumerate(analyses, start=1):
        ents = a.entities or {}
        gaps = [g["gap"] if isinstance(g, dict) else str(g) for g in (a.research_gaps or [])[:4]]
        paper_blocks.append(
            f"Paper {i} ({a.filename}, year={a.paper_year or 'unknown'}):\n"
            f"  Summary: {paper_summary_text(a)[:per_paper_budget]}\n"
            f"  Methods: {', '.join((ents.get('methods') or [])[:6])}\n"
            f"  Datasets: {', '.join((ents.get('datasets') or [])[:6])}\n"
            f"  Gaps: {'; '.join(gaps)}"
        )
    papers_text = "\n\n".join(paper_blocks)
    themes_obj, _ = await llm.structured_chat(
        LIT_REVIEW_THEMES_PROMPT.format(
            data=wrap_data("untrusted_review_papers", papers_text, "lit_review_themes")
        ),
        ThemesOutput,
        model=model,
        max_tokens=600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )

    bib_lines = [
        f"[{i}] {b.get('title', '')} ({b.get('year') or 'n.d.'})"
        for i, b in enumerate((bibliography or [])[:30], start=1)
        if b.get("title")
    ]
    gen_block = (
        "Themes:\n"
        + "\n".join(f"- {t}" for t in themes_obj.themes)
        + f"\n\nPapers:\n{papers_text}"
        + (
            f"\n\nComparison positioning: {(comparison or {}).get('positioning', '')}"
            if comparison
            else ""
        )
        + ("\n\nLocal References:\n" + "\n".join(bib_lines) if bib_lines else "")
    )
    rev_obj, _ = await llm.structured_chat(
        LIT_REVIEW_GENERATE_PROMPT.format(
            data=wrap_data("untrusted_review_context", gen_block, "lit_review_generate")
        ),
        LiteratureReviewOutput,
        model=model,
        max_tokens=2200,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "themes": themes_obj.themes,
        "review_text": normalize_review_text(rev_obj.review_text),
        "research_gaps_summary": rev_obj.research_gaps_summary,
        "future_directions": rev_obj.future_directions,
        "overall_quality": rev_obj.overall_quality,
        "bibliography": list(bibliography or []),
        "themes_prompt_version": PROMPT_VERSIONS["lit_review_themes"],
        "prompt_version": PROMPT_VERSIONS["lit_review_generate"],
    }
