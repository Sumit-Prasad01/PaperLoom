"""Helper utilities for single-paper and cross-paper gap detection."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from src.paperloom.infra.ollama_client import OllamaClient
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

_LIMITATION_CUE_RE = re.compile(
    r"\b(limitation(?:s)?|future\s+work|remains?\s+(?:unexplored|open|challenging|difficult)|"
    r"fails?\s+to|does\s+not\s+(?:handle|support|scale|generalize|evaluate)|"
    r"not\s+evaluated\s+on|open\s+question(?:s)?|out\s+of\s+scope|weakness(?:es)?|"
    r"bottleneck(?:s)?|leave\s+for\s+future|beyond\s+the\s+scope|drawback(?:s)?)\b",
    re.I,
)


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
    if not info:
        return clean
    canon = info.get("canonical") or info.get("canonical_name")
    return str(canon).strip() if canon else clean


def extract_author_limitation_snippets(
    chunks: list[dict[str, Any]] | None,
    *,
    max_snippets: int = 8,
    max_chars: int = 420,
) -> list[dict[str, Any]]:
    if not chunks:
        return []
    priority_secs = {"limitations", "limitation", "future_work", "conclusion", "discussion"}
    picked: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for pass_num in (1, 2):
        for idx, ch in enumerate(chunks):
            text = " ".join(str(ch.get("text") or "").split())
            if len(text) < 40:
                continue
            sec = str(ch.get("section") or "").strip().lower()
            cid = str(ch.get("chunk_id") or f"c{idx}")
            if cid in seen_ids:
                continue
            matches = (
                (sec in ("limitations", "limitation", "future_work"))
                or (sec in priority_secs and _LIMITATION_CUE_RE.search(text))
                if pass_num == 1
                else bool(_LIMITATION_CUE_RE.search(text))
            )
            if matches:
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
    return picked


def _format_candidate_line(cand: dict[str, Any]) -> str:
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
    label = str(
        cand.get("gap")
        or f"{cand.get('source', '')} --{cand.get('relation', 'EVALUATED_ON')}--> {cand.get('target', '')}"
    )
    snip = str(cand.get("best_evidence") or "").strip()
    ref = str(cand.get("nearest_workspace_ref") or "").strip()
    warn = str(cand.get("domain_warning") or "").strip()
    return (
        f"- {label}{meta}"
        + (f" | snippet: {snip[:140]}" if snip else "")
        + (f" | closest_chat_ref: {ref[:90]}" if ref else "")
        + (f" | warning: {warn}" if warn else "")
    )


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
            cs, ct = str(c.get("source") or "").lower(), str(c.get("target") or "").lower()
            if cs and ct and cs in gtxt and ct in gtxt:
                return c
    return None


def _attach_candidate_scores(
    gap_items: list[dict[str, Any]], ranked_candidates: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    from src.paperloom.knowledge_graph.gap_scoring import compute_gap_composite_score

    enriched: list[dict[str, Any]] = []
    for item in gap_items:
        row = dict(item)
        gsrc = str(row.get("gap_source") or "missing_edge").strip().lower()
        matched = None if gsrc == "author_stated" else _match_candidate(row, ranked_candidates)
        if matched is not None:
            for key in ("source", "relation", "target"):
                if not row.get(key):
                    row[key] = matched.get(key) or ""
            for key in (
                "plausibility_score",
                "compatibility_score",
                "workspace_novelty_score",
                "evidence_score",
                "score_breakdown",
            ):
                if matched.get(key) is not None:
                    row[key] = matched[key]
            for key in ("domain_warning", "nearest_workspace_ref"):
                if matched.get(key) and not row.get(key):
                    row[key] = matched[key]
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


async def _score_and_rank_candidates(
    candidates: list[dict[str, Any]],
    *,
    chunks: list[dict[str, Any]] | None,
    references: list[dict[str, Any]] | None,
    sibling_summaries: list[dict[str, Any]] | None,
    embed_fn: Any,
    verifier_fn: Any,
    run_novelty: bool,
    client: OllamaClient | None,
    log_tag: str,
) -> list[dict[str, Any]]:
    from src.paperloom.knowledge_graph.gap_scoring import (
        compute_gap_composite_score,
        score_workspace_novelty,
    )
    from src.paperloom.rag.verifier import score_gaps

    if chunks and candidates:
        scorer = verifier_fn or score_gaps
        probe_gaps = [
            c
            if c.get("gap")
            else {
                **c,
                "gap": f"{c['source']} {c['relation'].replace('_', ' ').lower()} {c['target']}",
            }
            for c in candidates
        ]
        try:
            candidates = await asyncio.to_thread(scorer, probe_gaps, chunks)
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"[{log_tag}] candidate evidence scoring failed: {exc}")

    if run_novelty and candidates and (references or sibling_summaries):
        texts = [
            str(
                c.get("gap")
                or f"{c['source']} {c['relation'].replace('_', ' ').lower()} {c['target']}"
            )
            for c in candidates
        ]
        nov_rows = await score_workspace_novelty(
            texts,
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
    return candidates
