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
    CRITIC_PATCH_PROMPT,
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
    CrossPaperGapOutput,
    ExtractedEntities,
    GapInterpretationOutput,
    LiteratureReviewOutput,
    SummaryPatchOutput,
    ThemesOutput,
    TripleListOutput,
)
from src.research_intelligence_system.infra.ollama_client import OllamaClient, ollama_client
from src.research_intelligence_system.infra.resources import Priority
from src.research_intelligence_system.rag.verifier import verify_summary
from src.research_intelligence_system.utils.exporters import normalize_review_text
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


_WORD_TOK_RE = re.compile(r"[a-z0-9][a-z0-9.\-%]*")


def _grounded_key_entities(
    entities: dict[str, Any],
    chunks: list[dict[str, Any]],
    limit: int = 10,
) -> list[str]:
    """Return key models/datasets/metrics that actually occur in the source chunks."""
    if not chunks:
        return []
    corpus = " ".join(str(c.get("text") or c.get("page_content") or "") for c in chunks).lower()
    seen: set[str] = set()
    grounded: list[str] = []
    for key in ("models", "datasets", "metrics"):
        for raw in entities.get(key) or []:
            val = str(raw).strip()
            low = val.lower()
            if len(val) >= 2 and low not in seen and low in corpus:
                seen.add(low)
                grounded.append(val)
                if len(grounded) >= limit:
                    return grounded
    return grounded


def _missing_entities(text: str, grounded_entities: list[str]) -> list[str]:
    low_text = (text or "").lower()
    return [e for e in grounded_entities if e.lower() not in low_text]


def _retrieve_evidence_chunks(
    flagged: list[dict[str, Any]],
    missing: list[str],
    chunks: list[dict[str, Any]],
    *,
    per_issue: int = 2,
    max_unique: int = 6,
    max_chars: int = 5000,
) -> list[dict[str, Any]]:
    """Select the most relevant chunks per flagged claim / missing entity (fixes chunks[:4] gap)."""
    if not chunks:
        return []
    norm: list[dict[str, Any]] = []
    toks_list: list[set[str]] = []
    by_id: dict[str, int] = {}
    for idx, ch in enumerate(chunks):
        txt = str(ch.get("text") or ch.get("page_content") or "").strip()
        if len(txt) < 20:
            continue
        cid = str(ch.get("chunk_id") or f"c{idx}")
        entry = {"chunk_id": cid, "page": ch.get("page"), "text": txt}
        by_id[cid] = len(norm)
        norm.append(entry)
        toks_list.append(set(_WORD_TOK_RE.findall(txt.lower())))
    if not norm:
        return []

    chosen_idx: list[int] = []
    chosen_set: set[int] = set()

    def _add(i: int) -> None:
        if i not in chosen_set and len(chosen_idx) < max_unique:
            chosen_set.add(i)
            chosen_idx.append(i)

    def _top_for_query(query: str, prefer_id: str | None = None) -> None:
        added = 0
        if prefer_id and prefer_id in by_id:
            _add(by_id[prefer_id])
            added += 1
        qtoks = {t for t in _WORD_TOK_RE.findall((query or "").lower()) if len(t) >= 3}
        if not qtoks or added >= per_issue:
            return
        scored = sorted(
            range(len(norm)),
            key=lambda i: len(qtoks & toks_list[i]),
            reverse=True,
        )
        for i in scored:
            if added >= per_issue:
                break
            if len(qtoks & toks_list[i]) == 0:
                break
            if i not in chosen_set:
                _add(i)
                added += 1

    for row in flagged:
        _top_for_query(str(row.get("claim") or ""), prefer_id=row.get("best_chunk_id"))
    for ent in missing[:5]:
        _top_for_query(ent)

    out: list[dict[str, Any]] = []
    used_chars = 0
    for i in chosen_idx:
        if used_chars >= max_chars:
            break
        entry = norm[i]
        remaining = max_chars - used_chars
        clipped = entry["text"][: min(1200, remaining)]
        if clipped:
            out.append({**entry, "text": clipped})
            used_chars += len(clipped)
    return out


def _apply_surgical_patches(text: str, patch_out: SummaryPatchOutput) -> tuple[str, int]:
    """Apply exact substring patches + up to 2 short missing additions, preserving untouched text."""
    updated = text
    applied = 0
    for patch in patch_out.patches:
        old = (patch.old or "").strip()
        if not old or old not in updated:
            continue
        repl = (patch.new or "").strip()
        updated = updated.replace(old, repl, 1)
        applied += 1
    updated = re.sub(r"\s{2,}", " ", updated).strip()
    low_updated = updated.lower()
    for addition in patch_out.missing_additions[:2]:
        clean = str(addition or "").strip()
        if len(clean) >= 15 and clean.lower() not in low_updated:
            sep = " " if updated.endswith((".", "!", "?")) else ". "
            updated = f"{updated}{sep}{clean}" if updated else clean
            low_updated = updated.lower()
            applied += 1
    return updated.strip(), applied


def _critic_composite_score(faith: float, grounded_count: int, missing_count: int) -> float:
    coverage = (grounded_count - missing_count) / grounded_count if grounded_count else 1.0
    return round(max(0.0, min(10.0, 10.0 * (0.75 * faith + 0.25 * max(0.0, coverage)))), 2)


async def critique_and_refine(
    summary: str,
    entities: dict[str, Any],
    chunks: list[dict[str, Any]],
    *,
    model: str | None = None,
    client: OllamaClient | None = None,
    max_attempts: int | None = None,
) -> dict[str, Any]:
    """Verifier-driven surgical critic (different model family, retrieved evidence, rollback gate).

    1. Runs `verify_summary()` (`BAAI/bge-reranker-v2-m3` + deterministic numeric/entity checks)
       and grounded entity-coverage diff FIRST (0 LLM tokens).
    2. Skips LLM entirely if `max_attempts == 0` OR no flagged sentences / missing entities.
    3. Retrieves top-2 chunks per flagged issue (never blind `chunks[:4]`).
    4. Requests surgical JSON patches (`SummaryPatchOutput`) leaving faithful sentences untouched.
    5. Re-verifies and ACCEPTS ONLY IF faithfulness does not regress and issues decrease
       (or entity coverage improves at equal issue count); otherwise rolls back cleanly.
    """
    llm = client or ollama_client
    critic_model = (settings.CRITIC_MODEL or model or settings.OLLAMA_MODEL).strip()
    raw_max = settings.CRITIC_MAX_ATTEMPTS if max_attempts is None else max_attempts
    budget = max(0, min(2, 1 if raw_max is None else int(raw_max)))

    known = [
        str(e)
        for k in ("models", "datasets", "metrics", "methods", "tasks")
        for e in (entities.get(k) or [])
    ]
    grounded_keys = _grounded_key_entities(entities, chunks)

    current = (summary or "").strip()
    ver = verify_summary(current, chunks, known_entities=known)
    cur_missing = _missing_entities(current, grounded_keys)
    attempts_used = 0
    accepted_patches = 0
    rolled_back = False

    if ver["verifier_available"] and budget > 0:
        for _ in range(budget):
            flagged = [r for r in ver["sentence_details"] if not r["is_supported"]]
            if not flagged and not cur_missing:
                break

            evidence = _retrieve_evidence_chunks(flagged, cur_missing, chunks)
            if not evidence:
                break

            attempts_used += 1
            flagged_lines = [
                f"- {r['claim']} [checks_failed={r['checks_failed']}, score={r['score']:.2f}]"
                for r in flagged[:6]
            ]
            ev_lines = [f"[chunk={e['chunk_id']} page={e['page']}] {e['text']}" for e in evidence]
            block = (
                f"Draft summary:\n{current[:4500]}\n\n"
                f"Flagged unsupported sentences:\n"
                f"{chr(10).join(flagged_lines) if flagged_lines else '(none)'}\n\n"
                f"Missing entities present in source:\n"
                f"{', '.join(cur_missing[:8]) if cur_missing else '(none)'}\n\n"
                f"Retrieved evidence chunks:\n{chr(10).join(ev_lines)}"
            )
            prompt = CRITIC_PATCH_PROMPT.format(
                data=wrap_data("untrusted_critic_patch", block, "critic_refine")
            )
            patch_out, _ = await llm.structured_chat(
                prompt,
                SummaryPatchOutput,
                model=critic_model,
                max_tokens=900,
                max_repairs=1,
                priority=Priority.ANALYSIS,
            )
            candidate, n_applied = _apply_surgical_patches(current, patch_out)
            if n_applied == 0 or not candidate or candidate == current:
                break

            cand_ver = verify_summary(candidate, chunks, known_entities=known)
            if not cand_ver["verifier_available"]:
                rolled_back = True
                break

            cand_missing = _missing_entities(candidate, grounded_keys)
            cur_faith = float(ver["faithfulness_score"] or 0.0)
            cand_faith = float(cand_ver["faithfulness_score"] or 0.0)
            cur_failed = len(flagged)
            cand_failed = len(cand_ver["hallucinated_sentences"])

            improved = cand_faith >= cur_faith and (
                cand_failed < cur_failed
                or (cand_failed == cur_failed and len(cand_missing) < len(cur_missing))
            )
            if improved:
                current = candidate
                ver = cand_ver
                cur_missing = cand_missing
                accepted_patches += n_applied
            else:
                rolled_back = True
                break

    if ver["verifier_available"]:
        faith = float(ver["faithfulness_score"])
        q_val = _critic_composite_score(faith, len(grounded_keys), len(cur_missing))
        quality_score: float | None = q_val
        critic_validated: bool | None = q_val >= 7.0
    else:
        quality_score = None
        critic_validated = None

    inconsistencies = [
        f"{r['claim'][:120]} ({'; '.join(r['checks_failed']) or 'low_support'})"
        for r in ver["sentence_details"]
        if not r["is_supported"]
    ]
    return {
        "refined_summary": current,
        "quality_score": quality_score,
        "critic_validated": critic_validated,
        "missing_entities": cur_missing,
        "inconsistencies": inconsistencies,
        "faithfulness_score": ver["faithfulness_score"],
        "hallucination_score": ver["hallucination_score"],
        "hallucinated_sentences": ver["hallucinated_sentences"],
        "sentence_details": ver["sentence_details"],
        "verifier_available": ver["verifier_available"],
        "critic_model": f"{settings.RERANKER_MODEL_NAME}+{critic_model}"
        if attempts_used
        else settings.RERANKER_MODEL_NAME,
        "critic_attempts": attempts_used,
        "accepted_patches": accepted_patches,
        "rolled_back": rolled_back,
        "prompt_version": PROMPT_VERSIONS["critic_eval"],
        "refine_prompt_version": PROMPT_VERSIONS["critic_refine"] if attempts_used else None,
    }


def _build_triple_windows(
    sections: dict[str, str],
    *,
    window_chars: int = 6000,
    max_windows: int = 3,
) -> list[str]:
    """Build priority-ordered extraction windows covering results/tables first (no hard 6.5k drop)."""
    buckets = [
        " ".join(
            p for p in (sections.get("results", ""), sections.get("tables", "")) if p.strip()
        ).strip(),
        " ".join(
            p for p in (sections.get("methodology", ""), sections.get("body", "")) if p.strip()
        ).strip(),
        " ".join(
            p for p in (sections.get("abstract", ""), sections.get("conclusion", "")) if p.strip()
        ).strip(),
    ]
    non_empty = [b for b in buckets if b]
    combined = _clean_text(" ".join(non_empty), window_chars * max_windows)
    if len(combined) < 80:
        return []
    if len(combined) <= 6500:
        return [combined]

    windows: list[str] = []
    for raw in non_empty:
        cleaned = _clean_text(raw, window_chars)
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
    """Extract up to 25 canonicalized triples across priority windows (fixes 6.5k truncation)."""
    from src.research_intelligence_system.domain.schemas import RELATION_ALIASES
    from src.research_intelligence_system.knowledge_graph.canonicalize import (
        canonicalize_triples,
    )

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
            if _PURE_FORMULA_RE.match(s) or _PURE_FORMULA_RE.match(o):
                continue
            if not _DIGIT_PUNCT_RE.sub("", s) or not _DIGIT_PUNCT_RE.sub("", o):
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


def _collect_neo4j_edges(chat_id: str, neo4j: Any) -> list[dict[str, Any]]:
    if neo4j is None:
        return []
    edges: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for rel in (
        "EVALUATED_ON",
        "TRAINED_ON",
        "APPLIED_TO",
        "USES",
        "IMPROVES_OVER",
        "OUTPERFORMS",
        "BASED_ON",
        "ACHIEVES",
    ):
        for edge in neo4j.get_edges_by_type(chat_id, rel, strict=False):
            src = str(edge.get("subject") or edge.get("source") or "").strip()
            dst = str(edge.get("object") or edge.get("target") or "").strip()
            if not src or not dst:
                continue
            key = (src.lower(), rel, dst.lower())
            if key not in seen:
                seen.add(key)
                edges.append({"source": src, "relation": rel, "target": dst})
    return edges


def _canon_name(name: str, alias_lookup: dict[str, dict[str, Any]] | None) -> str:
    clean = str(name or "").strip()
    if not clean or not alias_lookup:
        return clean
    info = alias_lookup.get(clean.lower())
    if info and info.get("canonical_name"):
        return str(info["canonical_name"]).strip()
    return clean


_LIMITATION_CUE_RE = re.compile(
    r"\b(limitation(?:s)?|future\s+work|remains?\s+(?:unexplored|open|challenging|difficult)|"
    r"fails?\s+to|does\s+not\s+(?:handle|support|scale|generalize|evaluate)|"
    r"not\s+evaluated\s+on|open\s+question(?:s)?|out\s+of\s+scope|weakness(?:es)?|"
    r"bottleneck(?:s)?|leave\s+for\s+future|beyond\s+the\s+scope|drawback(?:s)?)\b",
    re.I,
)


def extract_author_limitation_snippets(
    chunks: list[dict[str, Any]] | None,
    *,
    max_snippets: int = 8,
    max_chars: int = 420,
) -> list[dict[str, Any]]:
    """Extract grounded limitation / future-work excerpts with page provenance."""
    if not chunks:
        return []
    priority_secs = {"limitations", "limitation", "future_work", "conclusion", "discussion"}
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    # Pass 1: explicit limitation/future-work/conclusion sections + cue phrases
    for idx, ch in enumerate(chunks):
        text = " ".join(str(ch.get("text") or "").split())
        if len(text) < 40:
            continue
        sec = str(ch.get("section") or "").strip().lower()
        cid = str(ch.get("chunk_id") or f"c{idx}")
        if (
            (sec in ("limitations", "limitation", "future_work"))
            or (sec in priority_secs and _LIMITATION_CUE_RE.search(text))
        ) and cid not in seen_ids:
            seen_ids.add(cid)
            picked.append(
                {
                    "chunk_id": cid,
                    "page": ch.get("page"),
                    "section": sec or "body",
                    "text": text[:max_chars],
                }
            )
        if len(picked) >= max_snippets:
            return picked

    # Pass 2: cue phrases anywhere in body
    for idx, ch in enumerate(chunks):
        text = " ".join(str(ch.get("text") or "").split())
        if len(text) < 40:
            continue
        cid = str(ch.get("chunk_id") or f"c{idx}")
        if cid in seen_ids or not _LIMITATION_CUE_RE.search(text):
            continue
        seen_ids.add(cid)
        picked.append(
            {
                "chunk_id": cid,
                "page": ch.get("page"),
                "section": str(ch.get("section") or "body").strip().lower(),
                "text": text[:max_chars],
            }
        )
        if len(picked) >= max_snippets:
            break
    return picked


def _format_candidate_line(cand: dict[str, Any]) -> str:
    src = str(cand.get("source") or "")
    rel = str(cand.get("relation") or "EVALUATED_ON")
    dst = str(cand.get("target") or "")
    parts: list[str] = []
    if cand.get("plausibility_score") is not None:
        parts.append(f"plaus={float(cand['plausibility_score']):.2f}")
    if cand.get("compatibility_score") is not None:
        parts.append(f"compat={float(cand['compatibility_score']):.2f}")
    if cand.get("workspace_novelty_score") is not None:
        parts.append(f"ws_nov={float(cand['workspace_novelty_score']):.1f}/10")
    if cand.get("evidence_score") is not None:
        parts.append(f"ev={float(cand['evidence_score']):.2f}")
    if cand.get("combined_score") is not None:
        parts.append(f"rank={float(cand['combined_score']):.1f}/10")
    if cand.get("best_page") is not None:
        parts.append(f"p.{int(cand['best_page'])}")
    meta = f" [{', '.join(parts)}]" if parts else ""
    label = str(cand.get("gap") or f"{src} --{rel}--> {dst}")
    snippet = str(cand.get("best_evidence") or "").strip()
    snip_txt = f" | snippet: {snippet[:140]}" if snippet else ""
    ref = str(cand.get("nearest_workspace_ref") or "").strip()
    ref_txt = f" | closest_chat_ref: {ref[:90]}" if ref else ""
    warn = str(cand.get("domain_warning") or "").strip()
    warn_txt = f" | warning: {warn}" if warn else ""
    return f"- {label}{meta}{snip_txt}{ref_txt}{warn_txt}"


def _match_candidate(
    gap_dict: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any] | None:
    src = str(gap_dict.get("source") or "").strip().lower()
    dst = str(gap_dict.get("target") or "").strip().lower()
    if src and dst:
        for c in candidates:
            if (
                str(c.get("source") or "").lower() == src
                and str(c.get("target") or "").lower() == dst
            ):
                return c
    gtxt = str(gap_dict.get("gap") or "").lower()
    if gtxt:
        for c in candidates:
            cs = str(c.get("source") or "").lower()
            ct = str(c.get("target") or "").lower()
            if cs and ct and cs in gtxt and ct in gtxt:
                return c
    return None


def _attach_candidate_scores(
    gap_items: list[dict[str, Any]],
    ranked_candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    from src.research_intelligence_system.knowledge_graph.gap_scoring import (
        compute_gap_composite_score,
    )

    enriched: list[dict[str, Any]] = []
    for item in gap_items:
        row = dict(item)
        gsrc = str(row.get("gap_source") or "missing_edge").strip().lower()
        matched = None if gsrc == "author_stated" else _match_candidate(row, ranked_candidates)
        if matched is not None:
            if not row.get("source"):
                row["source"] = matched.get("source") or ""
            if not row.get("relation"):
                row["relation"] = matched.get("relation") or ""
            if not row.get("target"):
                row["target"] = matched.get("target") or ""
            row["plausibility_score"] = matched.get("plausibility_score")
            row["compatibility_score"] = matched.get("compatibility_score")
            if matched.get("domain_warning") and not row.get("domain_warning"):
                row["domain_warning"] = matched["domain_warning"]
            if matched.get("workspace_novelty_score") is not None:
                row["workspace_novelty_score"] = matched["workspace_novelty_score"]
            if matched.get("evidence_score") is not None:
                row["evidence_score"] = matched["evidence_score"]
            if matched.get("nearest_workspace_ref") and not row.get("nearest_workspace_ref"):
                row["nearest_workspace_ref"] = matched["nearest_workspace_ref"]
            if matched.get("score_breakdown"):
                row["score_breakdown"] = matched["score_breakdown"]
            pages = list(row.get("cited_pages") or [])
            bp = matched.get("best_page")
            if bp is not None:
                try:
                    bpi = int(bp)
                    if bpi >= 1 and bpi not in pages:
                        pages.append(bpi)
                except (TypeError, ValueError):
                    pass
            row["cited_pages"] = pages[:10]
        row["combined_score"] = compute_gap_composite_score(
            plausibility_score=row.get("plausibility_score"),
            workspace_novelty_score=row.get("workspace_novelty_score"),
            evidence_score=row.get("evidence_score"),
            compatibility_score=row.get("compatibility_score"),
            llm_novelty_score=row.get("novelty_score"),
            gap_source=gsrc,
        )
        enriched.append(row)

    enriched.sort(
        key=lambda g: (
            -float(g.get("combined_score") or 0.0),
            -float(g.get("plausibility_score") or 0.0),
            -float(g.get("novelty_score") or 0.0),
        )
    )
    return enriched


async def detect_paper_gaps(
    chat_id: str,
    entities: dict[str, Any],
    *,
    neo4j: Any = None,
    chunks: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    sibling_summaries: list[dict[str, Any]] | None = None,
    alias_lookup: dict[str, dict[str, Any]] | None = None,
    embed_fn: Any = None,
    verifier_fn: Any = None,
    enable_workspace_novelty: bool | None = None,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Compute author-stated + graph-ranked, chat-scoped gaps (no eval-corpus coupling)."""
    from src.research_intelligence_system.knowledge_graph.gap_scoring import (
        compute_gap_composite_score,
        rank_candidate_edges,
        score_workspace_novelty,
    )
    from src.research_intelligence_system.rag.verifier import score_gaps

    llm = client or ollama_client
    models = list(
        dict.fromkeys(
            _canon_name(m, alias_lookup) for m in (entities.get("models") or []) if str(m).strip()
        )
    )
    methods = list(
        dict.fromkeys(
            _canon_name(m, alias_lookup) for m in (entities.get("methods") or []) if str(m).strip()
        )
    )
    datasets = list(
        dict.fromkeys(
            _canon_name(d, alias_lookup) for d in (entities.get("datasets") or []) if str(d).strip()
        )
    )
    tasks = list(
        dict.fromkeys(
            _canon_name(t, alias_lookup) for t in (entities.get("tasks") or []) if str(t).strip()
        )
    )

    graph_edges = _collect_neo4j_edges(chat_id, neo4j)
    existing_eval: set[tuple[str, str]] = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] in ("EVALUATED_ON", "TRAINED_ON")
    }
    existing_task: set[tuple[str, str]] = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] == "APPLIED_TO"
    }

    # Include both Model and Method subjects against Datasets and Tasks (deduped).
    subjects = list(dict.fromkeys(models[:14] + methods[:8]))
    raw_candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for s in subjects:
        sl = s.lower()
        for d in datasets[:14]:
            dl = d.lower()
            key = (sl, "EVALUATED_ON", dl)
            if (sl, dl) not in existing_eval and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "EVALUATED_ON", "target": d})
        for t in tasks[:10]:
            tl = t.lower()
            key = (sl, "APPLIED_TO", tl)
            if (sl, tl) not in existing_task and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "APPLIED_TO", "target": t})

    missing_edges, filtered_incompatible = rank_candidate_edges(
        raw_candidates,
        graph_edges,
        limit=15,
        drop_incompatible=True,
    )

    if chunks and missing_edges:
        scorer = verifier_fn or score_gaps
        probe_gaps = [
            {
                **c,
                "gap": f"{c['source']} {c['relation'].replace('_', ' ').lower()} {c['target']}",
            }
            for c in missing_edges
        ]
        try:
            missing_edges = scorer(probe_gaps, chunks)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[GAPS] candidate evidence scoring failed: {exc}")

    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    if run_novelty and missing_edges and (references or sibling_summaries):
        nov_rows = await score_workspace_novelty(
            [
                f"{c['source']} {c['relation'].replace('_', ' ').lower()} {c['target']}"
                for c in missing_edges
            ],
            references=references,
            sibling_summaries=sibling_summaries,
            embed_fn=embed_fn,
            client=client,
        )
        for c, nrow in zip(missing_edges, nov_rows, strict=True):
            c.update(nrow)

    for c in missing_edges:
        c["combined_score"] = compute_gap_composite_score(
            plausibility_score=c.get("plausibility_score"),
            workspace_novelty_score=c.get("workspace_novelty_score"),
            evidence_score=c.get("evidence_score"),
            compatibility_score=c.get("compatibility_score"),
        )
    missing_edges.sort(
        key=lambda c: (
            -float(c.get("combined_score") or 0.0),
            -float(c.get("plausibility_score") or 0.0),
        )
    )

    lim_snippets = extract_author_limitation_snippets(chunks)
    lim_block = (
        "\n".join(
            f"- [p.{sn['page'] if sn.get('page') is not None else '?'} | {sn['section']}] {sn['text']}"
            for sn in lim_snippets
        )
        if lim_snippets
        else "(none detected)"
    )

    block = (
        f"Models: {', '.join(models[:12])}\n"
        f"Methods: {', '.join(methods[:10])}\n"
        f"Datasets: {', '.join(datasets[:12])}\n"
        f"Tasks: {', '.join(tasks[:10])}\n"
        f"Filtered hard-incompatible candidates: {filtered_incompatible}\n\n"
        f"Author-stated limitation / future-work excerpts:\n{lim_block}\n\n"
        f"Ranked candidate missing relations:\n"
        + "\n".join(_format_candidate_line(e) for e in missing_edges)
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
    raw_items = [g.model_dump() for g in parsed.research_gaps]

    # Verify author-stated gaps directly against chunks & workspace refs for grounded scores
    if chunks:
        scorer = verifier_fn or score_gaps
        author_idx = [
            i for i, item in enumerate(raw_items) if item.get("gap_source") == "author_stated"
        ]
        if author_idx:
            try:
                checked_author = scorer([raw_items[i] for i in author_idx], chunks)
                for idx, crow in zip(author_idx, checked_author, strict=True):
                    if crow.get("evidence_score") is not None:
                        raw_items[idx]["evidence_score"] = crow["evidence_score"]
                    bp = crow.get("best_page")
                    if bp is not None:
                        pages = list(raw_items[idx].get("cited_pages") or [])
                        if int(bp) not in pages:
                            pages.append(int(bp))
                        raw_items[idx]["cited_pages"] = pages[:10]
            except Exception as exc:  # noqa: BLE001
                logger.warning(f"[GAPS] author-stated evidence scoring failed: {exc}")

    if run_novelty and (references or sibling_summaries):
        author_idx = [
            i for i, item in enumerate(raw_items) if item.get("gap_source") == "author_stated"
        ]
        if author_idx:
            an_rows = await score_workspace_novelty(
                [str(raw_items[i].get("gap") or "") for i in author_idx],
                references=references,
                sibling_summaries=sibling_summaries,
                embed_fn=embed_fn,
                client=client,
            )
            for idx, nrow in zip(author_idx, an_rows, strict=True):
                raw_items[idx].update(nrow)

    enriched_gaps = _attach_candidate_scores(raw_items, missing_edges)
    return {
        "missing_edges": missing_edges,
        "research_gaps": enriched_gaps,
        "future_directions": parsed.future_directions,
        "novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
        "prompt_version": PROMPT_VERSIONS["gap_interpretation"],
    }


def find_cross_paper_candidates(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deterministic cross-paper candidate gaps using set-valued paper ownership (Model + Method)."""
    subject_papers: dict[str, set[str]] = {}
    dataset_papers: dict[str, set[str]] = {}
    task_papers: dict[str, set[str]] = {}
    display: dict[str, str] = {}

    for p in papers:
        pname = str(p.get("filename") or p.get("id") or "paper")
        ents = p.get("entities") or {}
        for skey in ("models", "methods"):
            for s in ents.get(skey) or []:
                k = str(s).strip().lower()
                if k:
                    display.setdefault(k, str(s).strip())
                    subject_papers.setdefault(k, set()).add(pname)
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
    for sk in sorted(subject_papers)[:16]:
        sp = subject_papers[sk]
        for dk in sorted(dataset_papers)[:12]:
            dp = dataset_papers[dk]
            if sp.isdisjoint(dp):
                p1, p2 = sorted(sp)[0], sorted(dp)[0]
                candidates.append(
                    {
                        "source": display[sk],
                        "relation": "EVALUATED_ON",
                        "target": display[dk],
                        "gap": f"{display[sk]} (from {p1}) has not been evaluated on {display[dk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
        for tk in sorted(task_papers)[:10]:
            tp = task_papers[tk]
            if sp.isdisjoint(tp):
                p1, p2 = sorted(sp)[0], sorted(tp)[0]
                candidates.append(
                    {
                        "source": display[sk],
                        "relation": "APPLIED_TO",
                        "target": display[tk],
                        "gap": f"{display[sk]} (from {p1}) has not been applied to {display[tk]} (from {p2}).",
                        "paper_1": p1,
                        "paper_2": p2,
                    }
                )
    return candidates[:80]


async def detect_cross_paper_gaps(
    papers: list[dict[str, Any]],
    *,
    chat_id: str | None = None,
    neo4j: Any = None,
    chunks: list[dict[str, Any]] | None = None,
    references: list[dict[str, Any]] | None = None,
    sibling_summaries: list[dict[str, Any]] | None = None,
    embed_fn: Any = None,
    verifier_fn: Any = None,
    enable_workspace_novelty: bool | None = None,
    model: str | None = None,
    client: OllamaClient | None = None,
) -> dict[str, Any]:
    """Identify ranked, domain-checked, chat-scoped cross-paper gaps across >=2 PDFs."""
    from src.research_intelligence_system.knowledge_graph.gap_scoring import (
        compute_gap_composite_score,
        rank_candidate_edges,
        score_workspace_novelty,
    )
    from src.research_intelligence_system.rag.verifier import score_gaps

    if len(papers) < 2:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}
    raw_candidates = find_cross_paper_candidates(papers)
    if not raw_candidates:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}

    graph_edges = _collect_neo4j_edges(chat_id, neo4j) if (chat_id and neo4j is not None) else []
    candidates, filtered_incompatible = rank_candidate_edges(
        raw_candidates,
        graph_edges,
        limit=20,
        drop_incompatible=True,
    )
    if not candidates:
        return {
            "cross_paper_gaps": [],
            "field_level_insight": "",
            "overall_novelty_score": 0.0,
            "filtered_incompatible": filtered_incompatible,
        }

    if chunks:
        scorer = verifier_fn or score_gaps
        try:
            candidates = scorer(candidates, chunks)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[CROSS_GAPS] candidate evidence scoring failed: {exc}")

    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    if run_novelty and (references or sibling_summaries):
        nov_rows = await score_workspace_novelty(
            [str(c["gap"]) for c in candidates],
            references=references,
            sibling_summaries=sibling_summaries,
            embed_fn=embed_fn,
            client=client,
        )
        for c, nrow in zip(candidates, nov_rows, strict=True):
            c.update(nrow)

    for c in candidates:
        c["combined_score"] = compute_gap_composite_score(
            plausibility_score=c.get("plausibility_score"),
            workspace_novelty_score=c.get("workspace_novelty_score"),
            evidence_score=c.get("evidence_score"),
            compatibility_score=c.get("compatibility_score"),
        )
    candidates.sort(
        key=lambda c: (
            -float(c.get("combined_score") or 0.0),
            -float(c.get("plausibility_score") or 0.0),
        )
    )

    llm = client or ollama_client
    block = "\n".join(_format_candidate_line(c) for c in candidates)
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
    enriched_gaps = _attach_candidate_scores(
        [g.model_dump() for g in parsed.cross_paper_gaps],
        candidates,
    )
    return {
        "cross_paper_gaps": enriched_gaps,
        "field_level_insight": parsed.field_level_insight,
        "overall_novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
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
        "review_text": normalize_review_text(rev_obj.review_text),
        "research_gaps_summary": rev_obj.research_gaps_summary,
        "future_directions": rev_obj.future_directions,
        "overall_quality": rev_obj.overall_quality,
        "bibliography": list(bibliography or []),
        "themes_prompt_version": PROMPT_VERSIONS["lit_review_themes"],
        "prompt_version": PROMPT_VERSIONS["lit_review_generate"],
    }
