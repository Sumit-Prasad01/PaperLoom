"""Entity canonicalization, alias clustering, and structured ACHIEVES parsing (Phase 18)."""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from difflib import SequenceMatcher
from typing import Any

from src.paperloom.utils.math_utils import cosine_similarity

_ENTITY_KEYS: tuple[tuple[str, str], ...] = (
    ("models", "Model"),
    ("datasets", "Dataset"),
    ("tasks", "Task"),
    ("metrics", "Metric"),
    ("methods", "Method"),
)
_TYPE_THRESHOLDS: dict[str, float] = {
    "Model": 0.90,
    "Dataset": 0.88,
    "Metric": 0.88,
    "Task": 0.86,
    "Method": 0.86,
}

_PAREN_CITATION_RE = re.compile(r"\s*\([^)]*(?:et\s+al\.?|\d{4})[^)]*\)\s*", re.IGNORECASE)
_SEPARATOR_RE = re.compile(r"[-_/]+")
_NON_ALNUM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_DIGIT_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_SCALE_TOKEN_RE = re.compile(
    r"\b(tiny|small|mini|base|medium|large|xl|xxl|huge|giant|\d+[bm])\b", re.IGNORECASE
)
_ACHIEVES_RE = re.compile(
    r"^\s*(?P<score>\d+(?:\.\d+)?)\s*(?P<pct>%?)\s*(?P<metric>[A-Za-z][A-Za-z0-9\-/@ ]{0,24}?)"
    r"\s+(?:on|for|in)\s+(?P<dataset>.+?)\s*$",
    re.IGNORECASE,
)


def strip_citations(name: str) -> str:
    cleaned = _PAREN_CITATION_RE.sub(" ", str(name or ""))
    return _MULTI_SPACE_RE.sub(" ", cleaned).strip()


def normalize_entity_key(name: str) -> str:
    """Lowercase normalized key stripping parenthetical citations and punctuation."""
    s = strip_citations(name).lower()
    s = _SEPARATOR_RE.sub(" ", s)
    s = _NON_ALNUM_SPACE_RE.sub(" ", s)
    return _MULTI_SPACE_RE.sub(" ", s).strip()


def _compact_key(name: str) -> str:
    return normalize_entity_key(name).replace(" ", "")


def _numeric_signature(name: str) -> tuple[str, ...]:
    return tuple(_DIGIT_TOKEN_RE.findall(strip_citations(name)))


def _scale_signature(name: str) -> tuple[str, ...]:
    return tuple(sorted({m.lower() for m in _SCALE_TOKEN_RE.findall(strip_citations(name))}))


def should_merge_names(
    a: str,
    b: str,
    entity_type: str = "Model",
    *,
    threshold: float | None = None,
    emb_sim: float | None = None,
) -> tuple[bool, float, str]:
    """Return `(merge?, confidence, method)` with strict numeric & scale guards."""
    key_a, key_b = normalize_entity_key(a), normalize_entity_key(b)
    if not key_a or not key_b:
        return False, 0.0, "empty"
    if key_a == key_b:
        return True, 1.0, "exact_norm"
    if _numeric_signature(a) != _numeric_signature(b):
        return False, 0.0, "numeric_conflict"
    if _scale_signature(a) != _scale_signature(b):
        return False, 0.0, "scale_conflict"
    if _compact_key(a) == _compact_key(b):
        return True, 0.98, "compact_norm"

    ratio = SequenceMatcher(None, key_a, key_b).ratio()
    cutoff = float(threshold) if threshold is not None else _TYPE_THRESHOLDS.get(entity_type, 0.88)
    if ratio >= cutoff:
        return True, round(ratio, 4), "string_sim"
    if emb_sim is not None and emb_sim >= max(cutoff, 0.92) and ratio >= 0.65:
        return True, round(emb_sim, 4), "embedding_sim"
    return False, round(ratio, 4), "below_threshold"


def choose_canonical_name(names: Sequence[str]) -> str:
    """Pick the cleanest canonical display string from a cluster of aliases."""

    def _rank(raw: str) -> tuple[int, int, int, str]:
        stripped = strip_citations(raw)
        has_citation = 1 if stripped != raw.strip() else 0
        # Prefer mixed-case ("SciBERT") > ALL-CAPS acronym ("BERT") > all-lower ("bert")
        if any(c.isupper() for c in stripped) and stripped != stripped.upper():
            case_rank = 0
        elif any(c.isupper() for c in stripped):
            case_rank = 1
        else:
            case_rank = 2
        return (case_rank, has_citation, len(stripped), stripped.lower())

    chosen = min((n for n in names if str(n).strip()), key=_rank)
    return strip_citations(chosen) or chosen.strip()


def _build_seed_map(seed_canonicals: dict[str, str] | None) -> dict[str, str]:
    seed_map: dict[str, str] = {}
    for raw_key, raw_canon in (seed_canonicals or {}).items():
        canon = str(raw_canon or "").strip()
        if not canon:
            continue
        for candidate in (str(raw_key or "").strip(), canon):
            if candidate:
                seed_map[candidate.lower()] = canon
                norm = normalize_entity_key(candidate)
                if norm:
                    seed_map.setdefault(norm, canon)
    return seed_map


def _cluster_display_name(member_names: Sequence[str], seed_map: dict[str, str]) -> str:
    ranked = sorted(
        (n for n in member_names if str(n).strip()),
        key=lambda raw: (
            0
            if (
                any(c.isupper() for c in strip_citations(raw))
                and strip_citations(raw) != strip_citations(raw).upper()
            )
            else (1 if any(c.isupper() for c in strip_citations(raw)) else 2),
            1 if strip_citations(raw) != raw.strip() else 0,
            len(strip_citations(raw)),
            strip_citations(raw).lower(),
        ),
    )
    if seed_map:
        for name in ranked:
            hit = seed_map.get(name.lower()) or seed_map.get(normalize_entity_key(name))
            if hit:
                return hit
    return choose_canonical_name(member_names)


def canonicalize_entities(
    entities: dict[str, Any],
    *,
    threshold: float | None = None,
    embed_fn: Callable[[list[str]], list[list[float]]] | None = None,
    seed_canonicals: dict[str, str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Canonicalize entity lists within each type using guarded connected-component clustering.

    Returns `(canonical_entities, alias_records, lookup)` where:
    - `canonical_entities`: deduplicated entity dict preserving non-entity keys.
    - `alias_records`: rows ready for Postgres `entity_aliases`.
    - `lookup`: `{alias_lower: {"canonical": str, "entity_type": str, "aliases": list[str]}}`.
    """
    out = dict(entities or {})
    alias_records: list[dict[str, Any]] = []
    lookup: dict[str, dict[str, Any]] = {}
    seed_map = _build_seed_map(seed_canonicals)

    for key, label in _ENTITY_KEYS:
        raw_items = [str(x).strip() for x in (entities or {}).get(key) or [] if str(x).strip()]
        deduped = list(dict.fromkeys(raw_items))
        if not deduped:
            if key in out:
                out[key] = []
            continue

        cutoff = float(threshold) if threshold is not None else _TYPE_THRESHOLDS.get(label, 0.88)
        embeddings: list[list[float]] | None = None
        if embed_fn is not None and len(deduped) > 1:
            embeddings = embed_fn(deduped)

        parent = list(range(len(deduped)))
        comp_members: dict[int, list[int]] = {i: [i] for i in range(len(deduped))}
        pair_meta: dict[tuple[int, int], tuple[float, str]] = {}
        merge_candidates: list[tuple[float, int, int, str]] = []

        def _find(i: int, p: list[int] = parent) -> int:
            while p[i] != i:
                p[i] = p[p[i]]
                i = p[i]
            return i

        for i in range(len(deduped)):
            for j in range(i + 1, len(deduped)):
                emb_sim = (
                    cosine_similarity(embeddings[i], embeddings[j])
                    if embeddings is not None and len(embeddings) == len(deduped)
                    else None
                )
                merge, conf, method = should_merge_names(
                    deduped[i],
                    deduped[j],
                    label,
                    threshold=threshold,
                    emb_sim=emb_sim,
                )
                pair_meta[(i, j)] = (conf, method)
                if merge:
                    merge_candidates.append((conf, i, j, method))

        merge_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _conf, i, j, _method in merge_candidates:
            ri, rj = _find(i, parent), _find(j, parent)
            if ri == rj:
                continue
            members_i, members_j = comp_members[ri], comp_members[rj]
            blocked = False
            cross_sims: list[float] = []
            for u in members_i:
                for v in members_j:
                    u_conf, u_method = pair_meta[(min(u, v), max(u, v))]
                    if u_method in ("numeric_conflict", "scale_conflict"):
                        blocked = True
                        break
                    cross_sims.append(u_conf)
                if blocked:
                    break
            if blocked or not cross_sims or (sum(cross_sims) / len(cross_sims)) < cutoff:
                continue
            parent[rj] = ri
            comp_members[ri].extend(comp_members.pop(rj))

        clusters: dict[int, list[int]] = {}
        for i in range(len(deduped)):
            clusters.setdefault(_find(i, parent), []).append(i)

        canonical_list: list[str] = []
        seen_canon: set[str] = set()
        for members in clusters.values():
            member_names = [deduped[i] for i in members]
            canon = _cluster_display_name(member_names, seed_map)
            if canon.lower() not in seen_canon:
                seen_canon.add(canon.lower())
                canonical_list.append(canon)
            aliases = [m for m in member_names if m != canon]

            for m_idx in members:
                raw_name = deduped[m_idx]
                best_conf = 1.0
                best_method = "canonical" if raw_name == canon else "seed_canonical"
                if raw_name != canon:
                    for o_idx in members:
                        if o_idx == m_idx:
                            continue
                        pair_key = (min(m_idx, o_idx), max(m_idx, o_idx))
                        if pair_key in pair_meta:
                            best_conf, best_method = pair_meta[pair_key]
                            break
                    alias_records.append(
                        {
                            "entity_type": label,
                            "alias_name": raw_name,
                            "canonical_name": canon,
                            "confidence": best_conf,
                            "method": best_method,
                        }
                    )
                lookup[raw_name.lower()] = {
                    "canonical": canon,
                    "entity_type": label,
                    "aliases": aliases,
                }
            lookup[canon.lower()] = {
                "canonical": canon,
                "entity_type": label,
                "aliases": aliases,
            }

        out[key] = canonical_list

    return out, alias_records, lookup


def canonicalize_triples(
    triples: list[dict[str, Any]],
    lookup: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Rewrite triple endpoints via canonical lookup, drop self-loops, and deduplicate."""
    if not triples:
        return []
    lmap = lookup or {}

    def _resolve(name: str) -> str:
        raw = str(name or "").strip()
        if not raw:
            return ""
        hit = lmap.get(raw.lower())
        if hit:
            return str(hit["canonical"])
        stripped = strip_citations(raw)
        hit2 = lmap.get(stripped.lower())
        if hit2:
            return str(hit2["canonical"])
        hit3 = lmap.get(normalize_entity_key(raw))
        if hit3:
            return str(hit3["canonical"])
        return stripped or raw

    seen: set[tuple[str, str, str]] = set()
    out: list[dict[str, Any]] = []
    for t in triples:
        subj = _resolve(str(t.get("subject") or ""))
        obj = _resolve(str(t.get("object") or ""))
        rel = str(t.get("relation") or "").strip().upper()
        if not subj or not obj or subj.lower() == obj.lower():
            continue
        key = (subj.lower(), rel, obj.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append({**t, "subject": subj, "relation": rel, "object": obj})
    return out


def parse_achieves_object(obj_text: str) -> dict[str, Any] | None:
    """Parse `'28.4 BLEU on WMT 2014 EN-DE'` into `{score, metric, dataset, raw}`."""
    raw = str(obj_text or "").strip()
    m = _ACHIEVES_RE.match(raw)
    if not m:
        return None
    try:
        score = float(m.group("score"))
    except ValueError:
        return None
    metric = _MULTI_SPACE_RE.sub(" ", m.group("metric")).strip()
    dataset = _MULTI_SPACE_RE.sub(" ", m.group("dataset")).strip(" .;,")
    if len(metric) < 1 or len(dataset) < 2:
        return None
    return {"score": score, "metric": metric, "dataset": dataset, "raw": raw}


def evaluate_alias_pairs(
    pairs: Sequence[dict[str, Any]],
    *,
    threshold: float | None = None,
) -> dict[str, float]:
    """Compute merge precision/recall/F1 on labeled alias pairs."""
    tp = fp = fn = tn = 0
    for row in pairs:
        a = str(row["a"])
        b = str(row["b"])
        etype = str(row.get("entity_type") or "Model")
        gold = bool(row["is_alias"])
        pred, _, _ = should_merge_names(a, b, etype, threshold=threshold)
        if pred and gold:
            tp += 1
        elif pred and not gold:
            fp += 1
        elif not pred and gold:
            fn += 1
        else:
            tn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }
