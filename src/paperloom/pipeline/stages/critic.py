"""Verifier-driven surgical summary critic with rollback gate."""

from __future__ import annotations

import asyncio
import re
from typing import Any

from src.paperloom.config.settings import settings
from src.paperloom.domain.prompts import CRITIC_PATCH_PROMPT, PROMPT_VERSIONS, wrap_data
from src.paperloom.domain.schemas import SummaryPatchOutput
from src.paperloom.infra.ollama_client import OllamaClient, ollama_client
from src.paperloom.infra.resources import Priority
from src.paperloom.rag.verifier import split_sentences, verify_summary

_WORD_TOK_RE = re.compile(r"[a-z0-9][a-z0-9.\-%]*")


def _grounded_key_entities(
    entities: dict[str, Any],
    chunks: list[dict[str, Any]],
    limit: int = 10,
) -> list[str]:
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
        by_id[cid] = len(norm)
        norm.append({"chunk_id": cid, "page": ch.get("page"), "text": txt})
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
        scored = sorted(range(len(norm)), key=lambda i: len(qtoks & toks_list[i]), reverse=True)
        for i in scored:
            if added >= per_issue or len(qtoks & toks_list[i]) == 0:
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
        clipped = entry["text"][: min(1200, max_chars - used_chars)]
        if clipped:
            out.append({**entry, "text": clipped})
            used_chars += len(clipped)
    return out


def _replace_anchored(text: str, old: str, new: str) -> tuple[str, bool]:
    """Replace an exact full sentence first; fall back to unambiguous boundary match."""
    sents = split_sentences(text)
    if old in sents:
        sent_pat = re.compile(r"(?:(?<=^)|(?<=\s))" + re.escape(old) + r"(?=\s|$)")
        updated, count = sent_pat.subn(lambda _m: new, text, count=1)
        if count == 1:
            return updated, True
    bound_pat = re.compile(r"(?<!\w)" + re.escape(old) + r"(?!\w)")
    matches = list(bound_pat.finditer(text))
    if len(matches) == 1:
        m = matches[0]
        return f"{text[: m.start()]}{new}{text[m.end() :]}", True
    return text, False


def _apply_surgical_patches(text: str, patch_out: SummaryPatchOutput) -> tuple[str, int]:
    updated = text
    applied = 0
    for patch in patch_out.patches:
        old = (patch.old or "").strip()
        if not old:
            continue
        candidate, did_replace = _replace_anchored(updated, old, (patch.new or "").strip())
        if did_replace:
            updated = candidate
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
    ver = await asyncio.to_thread(verify_summary, current, chunks, known_entities=known)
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
            cand_ver = await asyncio.to_thread(
                verify_summary, candidate, chunks, known_entities=known
            )
            if not cand_ver["verifier_available"]:
                rolled_back = True
                break
            cand_missing = _missing_entities(candidate, grounded_keys)
            cur_faith = float(ver["faithfulness_score"] or 0.0)
            cand_faith = float(cand_ver["faithfulness_score"] or 0.0)
            improved = cand_faith >= cur_faith and (
                len(cand_ver["hallucinated_sentences"]) < len(flagged)
                or (
                    len(cand_ver["hallucinated_sentences"]) == len(flagged)
                    and len(cand_missing) < len(cur_missing)
                )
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
        q_val = _critic_composite_score(
            float(ver["faithfulness_score"]), len(grounded_keys), len(cur_missing)
        )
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
