"""Plain async stage functions replacing all 7 LangGraph agent wrappers.

Uses `ollama_client` (`qwen3.5:4b`), native Ollama JSON Schema `format`,
canonical `domain/schemas.py` Pydantic models, and `domain/prompts.py`
passive-data framing. Zero LangGraph boilerplate, zero `sync_wait_for_llm`,
zero nested event loops, zero BART/LED.
"""

from __future__ import annotations

import re
from typing import Any

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.domain.prompts import (
    COMPARISON_PROMPT,
    CRITIC_EVAL_PROMPT,
    CRITIC_REFINE_PROMPT,
    CROSS_PAPER_GAPS_PROMPT,
    EXTRACTION_PROMPT,
    GAP_INTERPRETATION_PROMPT,
    LIT_REVIEW_GENERATE_PROMPT,
    LIT_REVIEW_THEMES_PROMPT,
    PROMPT_VERSIONS,
    SUMMARY_PROMPT,
    TRIPLE_EXTRACTION_PROMPT,
    wrap_data,
)
from src.research_intelligence_system.domain.schemas import (
    VALID_RELATIONS,
    ComparisonOutput,
    CriticEvaluation,
    CrossPaperGapOutput,
    ExtractedEntities,
    GapInterpretationOutput,
    LiteratureReviewOutput,
    ThemesOutput,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import OllamaClient, ollama_client
from src.research_intelligence_system.infra.resources import Priority
from src.research_intelligence_system.rag.verifier import verify_summary
from src.research_intelligence_system.utils.logger import get_logger
from src.research_intelligence_system.utils.text_utils import strip_latex_subscript

logger = get_logger(__name__)

# Single-line non-currency math filter (preserves `$5M to $10M` in finance papers!)
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\{[^}]*\}")
_INLINE_MATH_RE = re.compile(r"\$(?!\s*\d+(?:\.\d+)?[BMKbm k]?\b)[^$\n]{1,60}\$")
_PURE_FORMULA_RE = re.compile(r"^[\d\s+\-*/=<>.,\\{}()\[\]|;:]+$")
_DIGIT_PUNCT_RE = re.compile(r"[\d\s.]")
_YEAR_RE = re.compile(
    r"\b(19[7-9]\d|20[0-3]\d)\b(?![\s]*(?:dim|token|px|epoch|param|bit|byte|mb|gb))", re.I
)


def _clean_text(text: str, max_chars: int) -> str:
    s = _LATEX_CMD_RE.sub(" ", text or "")
    s = _INLINE_MATH_RE.sub(" ", s)
    s = " ".join(s.split())
    return s[:max_chars]


def _pick_section(sections: dict[str, str], keys: tuple[str, ...], limit: int) -> str:
    parts = [sections.get(k, "") for k in keys if sections.get(k)]
    return _clean_text(" ".join(parts), limit)


async def extract_entities(
    sections: dict[str, str],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Extract structured named entities from paper sections (single bounded repair)."""
    llm = client or ollama_client
    body_text = "\n\n".join(
        [
            f"ABSTRACT: {_pick_section(sections, ('abstract',), 2000)}",
            f"INTRODUCTION: {_pick_section(sections, ('introduction',), 1500)}",
            f"METHODOLOGY: {_pick_section(sections, ('methodology', 'body'), 2500)}",
            f"RESULTS: {_pick_section(sections, ('results', 'discussion'), 2500)}",
            f"CONCLUSION: {_pick_section(sections, ('conclusion',), 1200)}",
            f"RESULTS TABLES: {_clean_text(sections.get('tables', ''), 2500) or 'none'}",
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


async def summarize_paper(
    sections: dict[str, str],
    entities: dict[str, Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, str]:
    """Single-stage Ollama summary with full section budgets (no BART/LED, fixes M-03)."""
    llm = client or ollama_client
    raw_block = "\n\n".join(
        [
            f"Abstract: {_pick_section(sections, ('abstract',), 1800)}",
            f"Introduction: {_pick_section(sections, ('introduction',), 1500)}",
            f"Methodology: {_pick_section(sections, ('methodology', 'body'), 3000)}",
            f"Results: {_pick_section(sections, ('results', 'discussion'), 3000)}",
            f"Tables: {_clean_text(sections.get('tables', ''), 1800)}",
            f"Conclusion: {_pick_section(sections, ('conclusion',), 1500)}",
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


async def critique_and_refine(
    summary: str,
    entities: dict[str, Any],
    chunks: list[dict[str, Any]],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Evaluate summary, optionally refine once, and ALWAYS re-score final text (fixes M-02)."""
    llm = client or ollama_client
    critic_model = (settings.CRITIC_MODEL or model or settings.OLLAMA_MODEL).strip()

    async def _eval_once(text: str) -> CriticEvaluation:
        block = (
            f"Summary:\n{text[:4000]}\n\n"
            f"Models: {', '.join((entities.get('models') or [])[:12])}\n"
            f"Datasets: {', '.join((entities.get('datasets') or [])[:12])}\n"
            f"Metrics: {', '.join((entities.get('metrics') or [])[:12])}\n"
            f"Methods: {', '.join((entities.get('methods') or [])[:12])}"
        )
        prompt = CRITIC_EVAL_PROMPT.format(
            data=wrap_data("untrusted_summary", block, "critic_eval")
        )
        parsed, _ = await llm.structured_chat(
            prompt,
            CriticEvaluation,
            model=critic_model,
            max_tokens=900,
            max_repairs=1,
            priority=Priority.ANALYSIS,
        )
        return parsed

    ev = await _eval_once(summary)
    refined = summary
    raw_max = settings.CRITIC_MAX_ATTEMPTS
    max_attempts = max(0, min(2, 0 if raw_max is None else int(raw_max)))
    re_scored = True
    attempts_used = 0

    for _ in range(max_attempts):
        if ev.quality_score >= 7.0:
            break
        attempts_used += 1
        ev_block = (
            f"Current summary:\n{refined[:4000]}\n\n"
            f"Feedback: {ev.feedback}\n"
            f"Missing entities: {', '.join(ev.missing_entities[:15])}\n"
            f"Source excerpt:\n{' '.join(str(c.get('text') or '') for c in chunks[:4])[:2500]}"
        )
        ref_prompt = CRITIC_REFINE_PROMPT.format(
            data=wrap_data("untrusted_critic_refine", ev_block, "critic_refine")
        )
        msg = await llm.chat(
            ref_prompt,
            model=model,
            temperature=0.1,
            max_tokens=1200,
            priority=Priority.ANALYSIS,
        )
        if msg.content.strip():
            refined = msg.content.strip()
            # Re-score the refined draft so quality_score reflects the FINAL summary!
            ev = await _eval_once(refined)
            re_scored = True
        else:
            re_scored = False
            break

    known = [
        str(e)
        for k in ("models", "datasets", "metrics", "methods", "tasks")
        for e in (entities.get(k) or [])
    ]
    ver = verify_summary(refined, chunks, known_entities=known)
    return {
        "refined_summary": refined,
        "quality_score": ev.quality_score if re_scored else None,
        "critic_validated": (ev.quality_score >= 7.0) if re_scored else None,
        "missing_entities": ev.missing_entities,
        "inconsistencies": ev.inconsistencies,
        "faithfulness_score": ver["faithfulness_score"],
        "hallucination_score": ver["hallucination_score"],
        "hallucinated_sentences": ver["hallucinated_sentences"],
        "sentence_details": ver["sentence_details"],
        "verifier_available": ver["verifier_available"],
        "critic_model": critic_model,
        "critic_attempts": attempts_used,
        "prompt_version": PROMPT_VERSIONS["critic_eval"],
        "refine_prompt_version": PROMPT_VERSIONS["critic_refine"] if attempts_used else None,
    }


async def extract_triples(
    sections: dict[str, str],
    entities: dict[str, Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> list[dict[str, Any]]:
    """Extract up to 25 validated triples using native JSON Schema `{"triples": [...]}` (fixes C-03)."""
    llm = client or ollama_client
    raw_text = " ".join(
        [
            sections.get("results", "")[:4000],
            sections.get("tables", "")[:2000],
            sections.get("methodology", "")[:2000],
            sections.get("body", "")[:1500],
            sections.get("abstract", "")[:1000],
            sections.get("conclusion", "")[:1000],
        ]
    ).strip()
    cleaned = _clean_text(raw_text, 6500)
    if len(cleaned) < 80:
        logger.warning("[TRIPLES] input text <80 chars after cleaning; returning []")
        return []

    def _clean_list(key: str) -> str:
        items = [strip_latex_subscript(str(e)) for e in (entities.get(key) or [])[:15]]
        return ", ".join(dict.fromkeys(x for x in items if x)) or "none"

    data_block = (
        f"Models: {_clean_list('models')}\n"
        f"Datasets: {_clean_list('datasets')}\n"
        f"Metrics: {_clean_list('metrics')}\n"
        f"Methods: {_clean_list('methods')}\n\n"
        f"Text:\n{cleaned}"
    )
    prompt = TRIPLE_EXTRACTION_PROMPT.format(
        data=wrap_data("untrusted_paper_text", data_block, "triple_extraction")
    )
    parsed, _ = await llm.structured_chat(
        prompt,
        TripleListOutput,
        model=model,
        max_tokens=2400,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )

    seen: set[tuple[str, str, str]] = set()
    unique: list[dict[str, Any]] = []
    for t in parsed.triples:
        s, r, o = t.subject.strip(), t.relation.strip().upper(), t.object.strip()
        if r not in VALID_RELATIONS or s.lower() == o.lower():
            continue
        if _PURE_FORMULA_RE.match(s) or _PURE_FORMULA_RE.match(o):
            continue
        if not _DIGIT_PUNCT_RE.sub("", s) or not _DIGIT_PUNCT_RE.sub("", o):
            continue
        key = (s.lower(), r, o.lower())
        if key in seen:
            continue
        seen.add(key)
        unique.append(
            {
                "subject": s,
                "relation": r,
                "object": o,
                "confidence": t.confidence,
                "prompt_version": PROMPT_VERSIONS["triple_extraction"],
            }
        )

    unique.sort(key=lambda x: (0 if x["relation"] == "ACHIEVES" else 1, -x["confidence"]))
    return unique[:25]


async def detect_paper_gaps(
    chat_id: str,
    entities: dict[str, Any],
    *,
    neo4j: Any = None,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Compute structural missing edges (case-insensitive) + LLM gap interpretation."""
    llm = client or ollama_client
    models = [str(m).strip() for m in (entities.get("models") or []) if str(m).strip()]
    datasets = [str(d).strip() for d in (entities.get("datasets") or []) if str(d).strip()]
    tasks = [str(t).strip() for t in (entities.get("tasks") or []) if str(t).strip()]

    existing_eval: set[tuple[str, str]] = set()
    existing_task: set[tuple[str, str]] = set()
    if neo4j is not None:
        for rel in ("EVALUATED_ON", "TRAINED_ON"):
            for edge in neo4j.get_edges_by_type(chat_id, rel, strict=False):
                src = edge.get("subject") or edge.get("source") or ""
                dst = edge.get("object") or edge.get("target") or ""
                if src and dst:
                    existing_eval.add((str(src).lower(), str(dst).lower()))
        for edge in neo4j.get_edges_by_type(chat_id, "APPLIED_TO", strict=False):
            src = edge.get("subject") or edge.get("source") or ""
            dst = edge.get("object") or edge.get("target") or ""
            if src and dst:
                existing_task.add((str(src).lower(), str(dst).lower()))

    missing_edges: list[dict[str, str]] = []
    for m in models[:8]:
        for d in datasets[:8]:
            if (m.lower(), d.lower()) not in existing_eval:
                missing_edges.append({"source": m, "relation": "EVALUATED_ON", "target": d})
        for t in tasks[:6]:
            if (m.lower(), t.lower()) not in existing_task:
                missing_edges.append({"source": m, "relation": "APPLIED_TO", "target": t})
    missing_edges = missing_edges[:15]

    block = (
        f"Models: {', '.join(models[:12])}\n"
        f"Datasets: {', '.join(datasets[:12])}\n"
        f"Tasks: {', '.join(tasks[:10])}\n"
        f"Candidate missing relations:\n"
        + "\n".join(f"- {e['source']} --{e['relation']}--> {e['target']}" for e in missing_edges)
    )
    prompt = GAP_INTERPRETATION_PROMPT.format(
        data=wrap_data("untrusted_gap_candidates", block, "gap_detection")
    )
    parsed, _ = await llm.structured_chat(
        prompt,
        GapInterpretationOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "missing_edges": missing_edges,
        "research_gaps": [g.model_dump() for g in parsed.research_gaps],
        "future_directions": parsed.future_directions,
        "novelty_score": parsed.overall_novelty_score,
        "prompt_version": PROMPT_VERSIONS["gap_interpretation"],
    }


def find_cross_paper_candidates(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic cross-paper candidate gaps using set-valued paper ownership (fixes H-16)."""
    model_papers: dict[str, set[str]] = {}
    dataset_papers: dict[str, set[str]] = {}
    task_papers: dict[str, set[str]] = {}
    display: dict[str, str] = {}

    for p in papers:
        pname = str(p.get("filename") or p.get("id") or "paper")
        ents = p.get("entities") or {}
        for m in ents.get("models") or []:
            k = str(m).strip().lower()
            if k:
                display.setdefault(k, str(m).strip())
                model_papers.setdefault(k, set()).add(pname)
        for d in ents.get("datasets") or []:
            k = str(d).strip().lower()
            if k:
                display.setdefault(k, str(d).strip())
                dataset_papers.setdefault(k, set()).add(pname)
        for t in ents.get("tasks") or []:
            k = str(t).strip().lower()
            if k:
                display.setdefault(k, str(t).strip())
                task_papers.setdefault(k, set()).add(pname)

    candidates: list[dict[str, Any]] = []
    for mk in sorted(model_papers)[:10]:
        mp = model_papers[mk]
        for dk in sorted(dataset_papers)[:10]:
            dp = dataset_papers[dk]
            if mp.isdisjoint(dp):
                p1, p2 = sorted(mp)[0], sorted(dp)[0]
                candidates.append(
                    {
                        "gap": f"{display[mk]} (from {p1}) has not been evaluated on {display[dk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
        for tk in sorted(task_papers)[:8]:
            tp = task_papers[tk]
            if mp.isdisjoint(tp):
                p1, p2 = sorted(mp)[0], sorted(tp)[0]
                candidates.append(
                    {
                        "gap": f"{display[mk]} (from {p1}) has not been applied to {display[tk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
    return candidates[:20]


async def detect_cross_paper_gaps(
    papers: list[dict[str, Any]],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Identify cross-paper gaps across >=2 uploaded PDFs (uses ResourceCoordinator via ollama_client)."""
    if len(papers) < 2:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}
    candidates = find_cross_paper_candidates(papers)
    if not candidates:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}

    llm = client or ollama_client
    block = "\n".join(f"- {c['gap']}" for c in candidates)
    prompt = CROSS_PAPER_GAPS_PROMPT.format(
        data=wrap_data("untrusted_cross_paper_candidates", block, "cross_paper_gaps")
    )
    parsed, _ = await llm.structured_chat(
        prompt,
        CrossPaperGapOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "cross_paper_gaps": [g.model_dump() for g in parsed.cross_paper_gaps],
        "field_level_insight": parsed.field_level_insight,
        "overall_novelty_score": parsed.overall_novelty_score,
        "prompt_version": PROMPT_VERSIONS["cross_paper_gaps"],
    }


def extract_paper_year(entities: dict[str, Any], text: str = "") -> int | None:
    raw_yr = str((entities or {}).get("year") or "").strip()
    if raw_yr.isdigit() and 1970 <= int(raw_yr) <= 2039:
        return int(raw_yr)
    m = _YEAR_RE.search((text or "")[:1500])
    return int(m.group(1)) if m else None


async def compare_papers(
    analyses: list[Any],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Compare uploaded PDFs only (no external arXiv/Tavily), returning strict `ranking: List[str]`."""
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
        summary = (a.refined_summary or (a.summaries or {}).get("comprehensive") or "")[:900]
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
    """Generate themes + literature review over uploaded PDFs (no silent truncation/fake 7.0)."""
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
            f"  Summary: {(a.refined_summary or '')[:per_paper_budget]}\n"
            f"  Methods: {', '.join((ents.get('methods') or [])[:6])}\n"
            f"  Datasets: {', '.join((ents.get('datasets') or [])[:6])}\n"
            f"  Gaps: {'; '.join(gaps)}"
        )
    papers_text = "\n\n".join(paper_blocks)

    t_prompt = LIT_REVIEW_THEMES_PROMPT.format(
        data=wrap_data("untrusted_review_papers", papers_text, "lit_review_themes")
    )
    themes_obj, _ = await llm.structured_chat(
        t_prompt,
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
    r_prompt = LIT_REVIEW_GENERATE_PROMPT.format(
        data=wrap_data("untrusted_review_context", gen_block, "lit_review_generate")
    )
    rev_obj, _ = await llm.structured_chat(
        r_prompt,
        LiteratureReviewOutput,
        model=model,
        max_tokens=2200,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "themes": themes_obj.themes,
        "review_text": rev_obj.review_text,
        "research_gaps_summary": rev_obj.research_gaps_summary,
        "future_directions": rev_obj.future_directions,
        "overall_quality": rev_obj.overall_quality,
        "bibliography": list(bibliography or []),
        "themes_prompt_version": PROMPT_VERSIONS["lit_review_themes"],
        "prompt_version": PROMPT_VERSIONS["lit_review_generate"],
    }
