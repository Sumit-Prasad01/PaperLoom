"""Single-paper and cross-paper gap detection stages."""

from __future__ import annotations

import re
from typing import Any

from src.paperloom.domain.prompts import (
    CROSS_PAPER_GAPS_PROMPT,
    GAP_INTERPRETATION_PROMPT,
    PROMPT_VERSIONS,
    wrap_data,
)
from src.paperloom.domain.schemas import CrossPaperGapOutput, GapInterpretationOutput
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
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
    return str(info["canonical_name"]).strip() if info and info.get("canonical_name") else clean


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
            candidates = scorer(probe_gaps, chunks)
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
    from src.paperloom.knowledge_graph.gap_scoring import (
        rank_candidate_edges,
        score_workspace_novelty,
    )
    from src.paperloom.rag.verifier import score_gaps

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
    existing_eval = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] in ("EVALUATED_ON", "TRAINED_ON")
    }
    existing_task = {
        (e["source"].lower(), e["target"].lower())
        for e in graph_edges
        if e["relation"] == "APPLIED_TO"
    }

    raw_candidates: list[dict[str, Any]] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for s in dict.fromkeys(models[:14] + methods[:8]):
        sl = s.lower()
        for d in datasets[:14]:
            key = (sl, "EVALUATED_ON", d.lower())
            if (sl, d.lower()) not in existing_eval and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "EVALUATED_ON", "target": d})
        for t in tasks[:10]:
            key = (sl, "APPLIED_TO", t.lower())
            if (sl, t.lower()) not in existing_task and key not in seen_pairs:
                seen_pairs.add(key)
                raw_candidates.append({"source": s, "relation": "APPLIED_TO", "target": t})

    missing_edges, filtered_incompatible = rank_candidate_edges(
        raw_candidates, graph_edges, limit=15, drop_incompatible=True
    )
    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    missing_edges = await _score_and_rank_candidates(
        missing_edges,
        chunks=chunks,
        references=references,
        sibling_summaries=sibling_summaries,
        embed_fn=embed_fn,
        verifier_fn=verifier_fn,
        run_novelty=run_novelty,
        client=client,
        log_tag="GAPS",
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
        f"Models: {', '.join(models[:12])}\nMethods: {', '.join(methods[:10])}\n"
        f"Datasets: {', '.join(datasets[:12])}\nTasks: {', '.join(tasks[:10])}\n"
        f"Filtered hard-incompatible candidates: {filtered_incompatible}\n\n"
        f"Author-stated limitation / future-work excerpts:\n{lim_block}\n\n"
        "Ranked candidate missing relations:\n"
        + "\n".join(_format_candidate_line(e) for e in missing_edges)
    )
    parsed, _ = await llm.structured_chat(
        GAP_INTERPRETATION_PROMPT.format(
            data=wrap_data("untrusted_gap_candidates", block, "gap_detection")
        ),
        GapInterpretationOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    raw_items = [g.model_dump() for g in parsed.research_gaps]

    author_idx = [
        i for i, item in enumerate(raw_items) if item.get("gap_source") == "author_stated"
    ]
    if chunks and author_idx:
        scorer = verifier_fn or score_gaps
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

    if run_novelty and author_idx and (references or sibling_summaries):
        an_rows = await score_workspace_novelty(
            [str(raw_items[i].get("gap") or "") for i in author_idx],
            references=references,
            sibling_summaries=sibling_summaries,
            embed_fn=embed_fn,
            client=client,
        )
        for idx, nrow in zip(author_idx, an_rows, strict=True):
            raw_items[idx].update(nrow)

    return {
        "missing_edges": missing_edges,
        "research_gaps": _attach_candidate_scores(raw_items, missing_edges),
        "future_directions": parsed.future_directions,
        "novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
        "prompt_version": PROMPT_VERSIONS["gap_interpretation"],
    }


def find_cross_paper_candidates(papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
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
    from src.paperloom.knowledge_graph.gap_scoring import rank_candidate_edges

    if len(papers) < 2:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}
    raw_candidates = find_cross_paper_candidates(papers)
    if not raw_candidates:
        return {"cross_paper_gaps": [], "field_level_insight": "", "overall_novelty_score": 0.0}

    graph_edges = _collect_neo4j_edges(chat_id, neo4j) if (chat_id and neo4j is not None) else []
    candidates, filtered_incompatible = rank_candidate_edges(
        raw_candidates, graph_edges, limit=20, drop_incompatible=True
    )
    if not candidates:
        return {
            "cross_paper_gaps": [],
            "field_level_insight": "",
            "overall_novelty_score": 0.0,
            "filtered_incompatible": filtered_incompatible,
        }

    run_novelty = (
        enable_workspace_novelty
        if enable_workspace_novelty is not None
        else (embed_fn is not None or bool(sibling_summaries))
    )
    candidates = await _score_and_rank_candidates(
        candidates,
        chunks=chunks,
        references=references,
        sibling_summaries=sibling_summaries,
        embed_fn=embed_fn,
        verifier_fn=verifier_fn,
        run_novelty=run_novelty,
        client=client,
        log_tag="CROSS_GAPS",
    )

    llm = client or ollama_client
    block = "\n".join(_format_candidate_line(c) for c in candidates)
    parsed, _ = await llm.structured_chat(
        CROSS_PAPER_GAPS_PROMPT.format(
            data=wrap_data("untrusted_cross_paper_candidates", block, "cross_paper_gaps")
        ),
        CrossPaperGapOutput,
        model=model,
        max_tokens=1600,
        max_repairs=1,
        priority=Priority.ANALYSIS,
    )
    return {
        "cross_paper_gaps": _attach_candidate_scores(
            [g.model_dump() for g in parsed.cross_paper_gaps], candidates
        ),
        "field_level_insight": parsed.field_level_insight,
        "overall_novelty_score": parsed.overall_novelty_score,
        "filtered_incompatible": filtered_incompatible,
        "prompt_version": PROMPT_VERSIONS["cross_paper_gaps"],
    }
