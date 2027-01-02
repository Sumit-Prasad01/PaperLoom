"""Unified reranker-based faithfulness verifier & deterministic numeric/entity checks.

Merges the former `agents/hallucination_detector.py` and `ml/verifier.py`
(with `NLIVerifier` removed as requested). Fixes:
- Checks numbers against the FULL scored chunk (never truncated 200-char snippet!).
- Reads `settings.VERIFIER_*_THRESHOLD` consistently.
- Abbreviation-aware sentence splitting with NO 15-sentence truncation.
- Explicit `verifier_available` flag (never silently fakes `faithfulness_score=1.0`).
- Normalized `[0, 1]` sigmoid support probabilities everywhere (including gap scoring).
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.domain.schemas import RELATION_TEMPLATES
from src.paperloom.domain.text_chunks import Document
from src.paperloom.infra.resources import Priority
from src.paperloom.rag.bm25_index import _BM25Index
from src.paperloom.rag.reranker import score_pairs
from src.paperloom.utils.logger import get_logger

logger = get_logger(__name__)

# Protect common academic abbreviations before splitting sentences
_ABBREV_RE = re.compile(
    r"\b(et al|Fig|Figs|Eq|Eqs|Tab|Sec|Ref|Refs|e\.g|i\.e|vs|Dr|Prof|cf|approx)\.",
    re.IGNORECASE,
)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")
_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])(\d+(?:\.\d+)?)\s*(%?)")
_ENTITY_CODE_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)+\b|\b[A-Z]{2,}[0-9]*\b")
_IGNORE_NUMS = frozenset({"0", "1", "2", "3", "4", "5"})


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def split_sentences(text: str) -> list[str]:
    """Abbreviation-aware sentence splitter without dropping late summary sentences."""
    raw = (text or "").strip()
    if not raw:
        return []
    protected = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", "\x00"), raw)
    parts = [p.replace("\x00", ".").strip() for p in _SENT_SPLIT_RE.split(protected)]
    return [p for p in parts if len(p) >= 10]


def verbalize_triple(subject: str, relation: str, obj: str) -> str:
    s = str(subject or "").strip()
    o = str(obj or "").strip()
    rel = str(relation or "").strip().upper().replace(" ", "_").replace("-", "_")
    tmpl = RELATION_TEMPLATES.get(rel)
    if tmpl:
        return tmpl.format(s=s, o=o)
    return f"{s} {rel.replace('_', ' ').lower()} {o}."


def _expand_numeric_forms(num_str: str, pct: str) -> set[str]:
    forms: set[str] = set()
    try:
        val = float(num_str)
    except ValueError:
        return forms

    def _fmt(x: float) -> str:
        return f"{x:.4f}".rstrip("0").rstrip(".") or "0"

    forms.add(_fmt(val))
    if pct == "%":
        forms.add(_fmt(val / 100.0))
    elif 0.0 < val <= 1.0:
        forms.add(_fmt(val * 100.0))
    return forms


def extract_numbers(text: str) -> list[tuple[str, set[str]]]:
    found: list[tuple[str, set[str]]] = []
    for num_str, pct in _NUMBER_RE.findall(text or ""):
        if not pct and num_str in _IGNORE_NUMS:
            continue
        if not pct and len(num_str) == 4 and num_str.isdigit() and 1900 <= int(num_str) <= 2039:
            continue
        forms = _expand_numeric_forms(num_str, pct)
        if forms:
            found.append((f"{num_str}{pct}", forms))
    return found


def run_deterministic_checks(
    claim: str,
    evidence_text: str,
    known_entities: Sequence[str] | None = None,
) -> list[str]:
    """Fast deterministic numeric & entity grounding checks against full evidence text."""
    failed: list[str] = []
    claim_nums = extract_numbers(claim)
    if claim_nums:
        ev_forms: set[str] = set()
        for num_str, pct in _NUMBER_RE.findall(evidence_text or ""):
            ev_forms.update(_expand_numeric_forms(num_str, pct))
        for raw, forms in claim_nums:
            if not (forms & ev_forms):
                failed.append(f"numeric_mismatch:{raw}")

    if known_entities:
        ev_lower = (evidence_text or "").lower()
        known_lower = {str(e).strip().lower() for e in known_entities if str(e).strip()}
        for tok in _ENTITY_CODE_RE.findall(claim or ""):
            tl = tok.lower()
            if (
                len(tok) >= 3
                and tl not in ev_lower
                and tl not in known_lower
                and any(c.isdigit() for c in tok)
            ):
                failed.append(f"entity_missing:{tok}")
    return failed


def _normalize_chunks(
    chunks: Sequence[str | dict[str, Any]],
    max_chunks: int | None = None,
) -> list[dict[str, Any]]:
    selected = chunks if max_chunks is None else chunks[:max_chunks]
    norm: list[dict[str, Any]] = []
    for idx, item in enumerate(selected):
        if isinstance(item, dict):
            txt = str(item.get("text") or item.get("page_content") or "").strip()
            if len(txt) < 30:
                continue
            norm.append(
                {
                    "text": txt,
                    "page": item.get("page")
                    if item.get("page") is not None
                    else item.get("page_number"),
                    "chunk_id": str(item.get("chunk_id") or f"c{idx}"),
                }
            )
        else:
            txt = str(item or "").strip()
            if len(txt) >= 30:
                norm.append({"text": txt, "page": None, "chunk_id": f"c{idx}"})
    return norm


def verify_claims(
    claims: list[str],
    chunks: Sequence[str | dict[str, Any]],
    *,
    threshold: float,
    known_entities: Sequence[str] | None = None,
    model: Any | None = None,
    max_chunks: int | None = None,
    max_candidates_per_claim: int = 6,
    priority: Priority = Priority.ANALYSIS,
) -> tuple[list[dict[str, Any]], bool]:
    """Score each claim against BM25-prefiltered candidate chunks in one reranker pass.

    Returns `(results, verifier_available)`.
    """
    norm_chunks = _normalize_chunks(chunks, max_chunks=max_chunks)
    if not claims or not norm_chunks:
        return [], bool(norm_chunks)

    limit = max(1, int(max_candidates_per_claim))
    bm25 = (
        _BM25Index(
            [
                Document(page_content=ch["text"], metadata={"_idx": i})
                for i, ch in enumerate(norm_chunks)
            ]
        )
        if len(norm_chunks) > limit
        else None
    )

    pairs: list[tuple[str, str]] = []
    claim_cands: list[list[dict[str, Any]]] = []
    offsets: list[tuple[int, int]] = []
    for claim in claims:
        if bm25 is None:
            cands = norm_chunks
        else:
            hits = bm25.search(claim, k=limit)
            cands = (
                [norm_chunks[int(h.metadata["_idx"])] for h in hits]
                if hits
                else norm_chunks[:limit]
            )
        start = len(pairs)
        claim_cands.append(cands)
        for ch in cands:
            pairs.append((claim, ch["text"][:1024]))
        offsets.append((start, len(pairs)))

    try:
        flat_scores = score_pairs(pairs, priority=priority, model=model)
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[VERIFIER] reranker unavailable: {exc}")
        return [], False

    results: list[dict[str, Any]] = []
    for c_idx, claim in enumerate(claims):
        cands = claim_cands[c_idx]
        start, end = offsets[c_idx]
        slice_scores = flat_scores[start:end]
        ranked_j = sorted(range(len(cands)), key=lambda j: slice_scores[j], reverse=True)
        best_j = ranked_j[0]
        best_logit = float(slice_scores[best_j])
        best_prob = _sigmoid(best_logit)
        best_chunk = cands[best_j]
        # Check numbers against FULL best_chunk['text']; re-check top-3 joined if needed.
        checks_failed = run_deterministic_checks(
            claim, best_chunk["text"], known_entities=known_entities
        )
        if checks_failed and len(cands) >= 2:
            top_joined = "\n".join(cands[j]["text"] for j in ranked_j[:3])
            checks_failed = run_deterministic_checks(
                claim, top_joined, known_entities=known_entities
            )
        is_supported = (best_prob >= threshold) and (not checks_failed)
        results.append(
            {
                "claim": claim,
                "score": round(best_prob, 4),
                "logit": round(best_logit, 4),
                "is_supported": is_supported,
                "checks_failed": checks_failed,
                "best_chunk_id": best_chunk["chunk_id"],
                "best_page": best_chunk["page"],
                "best_evidence": best_chunk["text"][:220],
            }
        )
    return results, True


def verify_summary(
    summary: str,
    chunks: Sequence[str | dict[str, Any]],
    *,
    known_entities: Sequence[str] | None = None,
    model: Any | None = None,
) -> dict[str, Any]:
    sents = split_sentences(summary)
    if not sents or not chunks:
        return {
            "faithfulness_score": None,
            "hallucination_score": None,
            "hallucinated_sentences": [],
            "sentence_details": [],
            "verifier_available": False,
        }
    rows, ok = verify_claims(
        sents,
        chunks,
        threshold=float(settings.VERIFIER_SUMMARY_THRESHOLD),
        known_entities=known_entities,
        model=model,
    )
    if not ok:
        return {
            "faithfulness_score": None,
            "hallucination_score": None,
            "hallucinated_sentences": [],
            "sentence_details": [],
            "verifier_available": False,
        }
    supported = sum(1 for r in rows if r["is_supported"])
    faith = round(supported / len(rows), 4)
    hall_sents = [r["claim"] for r in rows if not r["is_supported"]]
    return {
        "faithfulness_score": faith,
        "hallucination_score": round(1.0 - faith, 4),
        "hallucinated_sentences": hall_sents,
        "sentence_details": rows,
        "verifier_available": True,
    }


def filter_triples(
    triples: list[dict[str, Any]],
    chunks: Sequence[str | dict[str, Any]],
    *,
    known_entities: Sequence[str] | None = None,
    model: Any | None = None,
) -> list[dict[str, Any]]:
    """Annotate every triple with `is_supported`, `faithfulness_score`, and `rejected_reason`."""
    if not triples:
        return []
    claims = [
        verbalize_triple(t.get("subject", ""), t.get("relation", ""), t.get("object", ""))
        for t in triples
    ]
    rows, ok = verify_claims(
        claims,
        chunks,
        threshold=float(settings.VERIFIER_TRIPLE_THRESHOLD),
        known_entities=known_entities,
        model=model,
    )
    if not ok:
        return [
            {
                **t,
                "faithfulness_score": None,
                "is_supported": None,
                "rejected_reason": "verifier_unavailable",
            }
            for t in triples
        ]

    annotated: list[dict[str, Any]] = []
    for t, r in zip(triples, rows, strict=True):
        reason = None
        if not r["is_supported"]:
            if r["checks_failed"]:
                reason = "; ".join(r["checks_failed"])
            else:
                reason = f"low_support:{r['score']:.2f}"
        annotated.append(
            {
                **t,
                "faithfulness_score": r["score"],
                "is_supported": r["is_supported"],
                "rejected_reason": reason,
            }
        )
    return annotated


def score_gaps(
    gaps: list[dict[str, Any]],
    chunks: Sequence[str | dict[str, Any]],
    *,
    model: Any | None = None,
) -> list[dict[str, Any]]:
    """Score gap evidence on a consistent `[0, 1]` sigmoid probability scale."""
    if not gaps:
        return []
    claims = [str(g.get("supporting_evidence") or g.get("gap") or "") for g in gaps]
    rows, ok = verify_claims(
        claims,
        chunks,
        threshold=float(settings.VERIFIER_GAP_THRESHOLD),
        model=model,
    )
    if not ok:
        return [{**g, "evidence_score": None} for g in gaps]
    out: list[dict[str, Any]] = []
    for g, r in zip(gaps, rows, strict=True):
        item = {**g, "evidence_score": r["score"]}
        if r.get("best_page") is not None:
            item.setdefault("best_page", r["best_page"])
        if r.get("best_evidence"):
            item.setdefault("best_evidence", r["best_evidence"])
        out.append(item)
    return out
