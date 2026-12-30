"""Deterministic link plausibility, domain compatibility, and offline corpus novelty scoring.

Phase 19 — stays 100% offline and inference-only:
- Fast graph heuristics (Adamic-Adar, Jaccard, Resource Allocation, Preferential Attachment,
  bounded 2/3-hop proximity) exported from Neo4j or triple lists (no GDS / no PyKEEN training).
- Type/domain compatibility filter preventing bogus cross-domain gaps (e.g. ResNet on SQuAD).
- Offline novelty via local Ollama `embeddinggemma-2:740m` cosine distance against
  `artifacts/corpus/manifest.csv` abstracts + parsed local `paper_references`.
- Composite gap ranking rewarding high plausibility + high offline novelty + low existing evidence.
"""

from __future__ import annotations

import asyncio
import csv
import math
import re
from collections import deque
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from typing import Any

from src.research_intelligence_system.config.settings import settings
from src.research_intelligence_system.infra.ollama_client import OllamaClient, ollama_client
from src.research_intelligence_system.infra.resources import Priority
from src.research_intelligence_system.utils.logger import get_logger

logger = get_logger(__name__)

# Domain patterns matched on entity names (and optionally lightweight context).
# Unknown/general entities stay "general" so recall is never hurt by false drops.
_DOMAIN_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "multimodal",
        re.compile(
            r"\b(clip|blip|llava|flamingo|vqa|visual\s+question|image[-\s]?text|multimodal|ocr)\b",
            re.I,
        ),
    ),
    (
        "speech",
        re.compile(
            r"\b(whisper|wav2vec|hubert|librispeech|common\s?voice|asr|speech\s+recognition|tts)\b",
            re.I,
        ),
    ),
    (
        "bio_chem",
        re.compile(
            r"\b(alphafold|esm-?\d|chemberta|protein|molecule|molecular|drug\s+discovery|pdb|smiles)\b",
            re.I,
        ),
    ),
    (
        "graph_kg",
        re.compile(
            r"\b(transe|transh|transr|transd|distmult|complex|rotate|conve|convkb|tucker|simple|"
            r"quate|hake|boxe|boxte|lineare|r-?gcn|compgcn|gnn|gcn|gat|node2vec|deepwalk|mde|"
            r"fb15k(?:-?237)?|wn18(?:rr)?|yago\d*-?\d*|nell-?995|kinship|umls|dbp15k|dwy100k|"
            r"dbpedia|wikidata|freebase|wordnet|icews\d*-?\d*|gdelt|link\s+prediction|"
            r"entity\s+alignment|knowledge\s+graph|kg\s+completion|node\s+classification)\b",
            re.I,
        ),
    ),
    (
        "vision",
        re.compile(
            r"\b(resnet-?\d*|vgg-?\d*|efficientnet|convnext|yolo(?:v\d+)?|unet|u-net|vit-?\w*|"
            r"swin|densenet|inception|imagenet|cifar-?\d*|mnist|coco|ade20k|cityscapes|"
            r"object\s+detection|semantic\s+segmentation|image\s+classification|face\s+recognition)\b",
            re.I,
        ),
    ),
    (
        "nlp",
        re.compile(
            r"\b(bert(?:-\w+)?|roberta|scibert|biobert|deberta|albert|electra|gpt-?\d*|llama-?\d*|"
            r"t5|bart(?:-\w+)?|dpr|rag|squad(?:\s*v?\d+(?:\.\d+)?)?|glue|superglue|wmt-?\d*|"
            r"natural\s+questions|scifact|scierc|hotpotqa|bleu|rouge(?:-[12l])?|perplexity|"
            r"machine\s+translation|named\s+entity|summarization|sentiment\s+analysis|"
            r"question\s+answering|text\s+classification|language\s+model)\b",
            re.I,
        ),
    ),
]

# In-process cache for local corpus reference embeddings:
# key = (resolved_path, mtime_ns, model_name) -> (entries, vectors)
_CORPUS_EMB_CACHE: dict[tuple[str, int, str], tuple[list[dict[str, Any]], list[list[float]]]] = {}

EmbedFn = Callable[[list[str]], Awaitable[list[list[float]]]]


def infer_domain(name: str, context: str = "") -> str:
    """Classify an entity into a coarse scientific domain, defaulting to `general`."""
    text = (name or "").strip()
    if text:
        for domain, pat in _DOMAIN_PATTERNS:
            if pat.search(text):
                return domain
    ctx = (context or "").strip()
    if ctx:
        for domain, pat in _DOMAIN_PATTERNS:
            if pat.search(ctx):
                return domain
    return "general"


def is_domain_compatible(
    source: str,
    target: str,
    *,
    source_context: str = "",
    target_context: str = "",
) -> tuple[bool, str]:
    """Return `(compatible, reason)` rejecting clear cross-domain mismatches."""
    src_dom = infer_domain(source, source_context)
    dst_dom = infer_domain(target, target_context)
    if src_dom in ("general", "multimodal") or dst_dom in ("general", "multimodal"):
        return True, "compatible"
    if src_dom == dst_dom:
        return True, "compatible"
    # NLP models and KG/graph tasks regularly overlap (e.g. BERT on KG completion / QA).
    if {src_dom, dst_dom} == {"nlp", "graph_kg"}:
        return True, "compatible"
    return False, f"domain_mismatch:{src_dom}->{dst_dom}"


def build_adjacency(edges: Sequence[dict[str, Any]]) -> dict[str, set[str]]:
    """Build an undirected normalized-key adjacency map from edge dicts."""
    adj: dict[str, set[str]] = {}
    for edge in edges:
        src = str(edge.get("subject") or edge.get("source") or "").strip().lower()
        dst = str(edge.get("object") or edge.get("target") or "").strip().lower()
        if not src or not dst or src == dst:
            continue
        adj.setdefault(src, set()).add(dst)
        adj.setdefault(dst, set()).add(src)
    return adj


def _shortest_path_proximity(u: str, v: str, adj: dict[str, set[str]], max_hops: int = 3) -> float:
    if u not in adj or v not in adj or u == v:
        return 0.0
    if v in adj[u]:
        return 1.0
    visited = {u}
    queue: deque[tuple[str, int]] = deque([(u, 0)])
    while queue:
        cur, dist = queue.popleft()
        if dist >= max_hops:
            continue
        for nxt in adj.get(cur, ()):
            if nxt == v:
                return 1.0 / float(dist + 1)
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return 0.0


def compute_heuristic_scores(
    source: str,
    target: str,
    adj: dict[str, set[str]],
) -> dict[str, float]:
    """Compute direct 2-hop and bipartite 3-hop (peer-closure) link heuristics.

    In bipartite `(Model, Dataset)` graphs, direct common neighbors `N(u) ∩ N(v)` is 0,
    so `peer_closure_aa` / `peer_closure_ra` capture 3-hop paths `u - shared - peer - v`
    (e.g. `RotatE - FB15k-237 - TransE - WN18RR`).
    """
    u = (source or "").strip().lower()
    v = (target or "").strip().lower()
    nu = adj.get(u, set())
    nv = adj.get(v, set())
    common = nu & nv
    union_len = len(nu | nv)
    cn = float(len(common))
    jaccard = (cn / float(union_len)) if union_len > 0 else 0.0
    aa = sum(1.0 / math.log(max(2, len(adj.get(w, ())))) for w in common)
    ra = sum(1.0 / float(max(1, len(adj.get(w, ())))) for w in common)
    pa = float(len(nu) * len(nv))
    hop = _shortest_path_proximity(u, v, adj, max_hops=3)

    # Bipartite 3-hop peer closure: peers already linked to v that share neighbors with u
    peer_aa = 0.0
    peer_ra = 0.0
    peer_count = 0.0
    for peer in nv:
        if peer == u:
            continue
        shared = nu & adj.get(peer, set())
        if not shared:
            continue
        peer_count += 1.0
        peer_deg = max(2, len(adj.get(peer, ())))
        peer_aa += sum(
            1.0 / (math.log(max(2, len(adj.get(s, ())))) * math.log(peer_deg)) for s in shared
        )
        peer_ra += sum(1.0 / float(max(1, len(adj.get(s, ()))) * peer_deg) for s in shared)

    return {
        "common_neighbors": cn,
        "jaccard": round(jaccard, 4),
        "adamic_adar": round(aa, 4),
        "resource_allocation": round(ra, 4),
        "preferential_attachment": round(pa, 4),
        "hop_proximity": round(hop, 4),
        "peer_count": peer_count,
        "peer_closure_aa": round(peer_aa, 4),
        "peer_closure_ra": round(peer_ra, 4),
        "deg_u": float(len(nu)),
        "deg_v": float(len(nv)),
    }


def _saturate(x: float, scale: float = 1.0) -> float:
    if x <= 0.0:
        return 0.0
    return x / (x + max(scale, 1e-9))


def score_plausibility(
    source: str,
    target: str,
    adj: dict[str, set[str]],
    *,
    method: str = "hybrid",
) -> tuple[float, dict[str, float]]:
    """Return `(plausibility_score in [0, 1], breakdown)` for a candidate missing link."""
    feats = compute_heuristic_scores(source, target, adj)
    m = (method or "hybrid").strip().lower()
    if m == "adamic_adar":
        raw = feats["adamic_adar"] if feats["adamic_adar"] > 0 else feats["peer_closure_aa"]
    elif m == "jaccard":
        raw = feats["jaccard"]
    elif m == "resource_allocation":
        raw = (
            feats["resource_allocation"]
            if feats["resource_allocation"] > 0
            else feats["peer_closure_ra"]
        )
    elif m == "preferential_attachment":
        raw = feats["preferential_attachment"]
    elif m == "common_neighbors":
        raw = feats["common_neighbors"] if feats["common_neighbors"] > 0 else feats["peer_count"]
    else:
        # Smooth bounded blend in [0, 1] handling both triangles & bipartite 3-hop paths.
        eff_aa = max(feats["adamic_adar"], feats["peer_closure_aa"])
        eff_ra = max(feats["resource_allocation"], feats["peer_closure_ra"])
        raw = (
            0.35 * _saturate(eff_aa, scale=1.5)
            + 0.20 * max(feats["jaccard"], _saturate(feats["peer_count"], scale=2.0))
            + 0.20 * _saturate(eff_ra, scale=0.5)
            + 0.10 * _saturate(feats["preferential_attachment"], scale=12.0)
            + 0.15 * feats["hop_proximity"]
        )
        return round(min(1.0, max(0.0, raw)), 4), feats
    return round(raw, 4), feats


def rank_candidate_edges(
    candidates: Sequence[dict[str, Any]],
    edges: Sequence[dict[str, Any]],
    *,
    context_by_entity: dict[str, str] | None = None,
    limit: int = 15,
    drop_incompatible: bool = True,
    method: str = "hybrid",
) -> tuple[list[dict[str, Any]], int]:
    """Filter domain-incompatible pairs and rank missing-edge candidates by link plausibility.

    Returns `(ranked_candidates[:limit], filtered_incompatible_count)`.
    """
    adj = build_adjacency(edges)
    ctx_map = {k.strip().lower(): v for k, v in (context_by_entity or {}).items()}
    ranked: list[dict[str, Any]] = []
    filtered_incompatible = 0

    for cand in candidates:
        src = str(cand.get("source") or cand.get("subject") or "").strip()
        dst = str(cand.get("target") or cand.get("object") or "").strip()
        if not src or not dst or src.lower() == dst.lower():
            continue
        ok, dom_reason = is_domain_compatible(
            src,
            dst,
            source_context=ctx_map.get(src.lower(), ""),
            target_context=ctx_map.get(dst.lower(), ""),
        )
        if not ok and drop_incompatible:
            filtered_incompatible += 1
            continue
        score, breakdown = score_plausibility(src, dst, adj, method=method)
        ranked.append(
            {
                **cand,
                "source": src,
                "target": dst,
                "plausibility_score": score,
                "domain_compatible": ok,
                "domain_reason": dom_reason,
                "score_breakdown": breakdown,
            }
        )

    ranked.sort(
        key=lambda c: (
            -float(c.get("plausibility_score") or 0.0),
            -float((c.get("score_breakdown") or {}).get("common_neighbors") or 0.0),
            str(c.get("source") or "").lower(),
            str(c.get("target") or "").lower(),
        )
    )
    return ranked[: max(1, int(limit))], filtered_incompatible


def _cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def load_corpus_reference_texts(
    manifest_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Load title + abstract reference entries from local `artifacts/corpus/manifest.csv`."""
    path = Path(manifest_path or settings.GAP_CORPUS_MANIFEST_PATH)
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            title = (row.get("title") or "").strip()
            abstract = (row.get("abstract") or "").strip()
            year = (row.get("year") or "").strip()
            if not title and not abstract:
                continue
            entries.append(
                {
                    "title": title,
                    "year": year,
                    "text": f"{title}. {abstract}".strip()[:900],
                    "source": "corpus",
                }
            )
    return entries


def _normalize_local_refs(references: Sequence[dict[str, Any]] | None) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for ref in references or []:
        title = str(ref.get("title") or "").strip()
        raw = str(ref.get("raw_text") or "").strip()
        year = str(ref.get("year") or "").strip()
        label = title or raw[:120]
        if not label:
            continue
        entries.append(
            {
                "title": label,
                "year": year,
                "text": (f"{title}. {raw}" if raw and raw != title else label)[:600],
                "source": "local_reference",
            }
        )
    return entries


def _inspect_manifest(
    manifest_path: Path, model_name: str
) -> tuple[tuple[str, int, str] | None, list[dict[str, Any]]]:
    if not manifest_path.exists():
        return None, []
    key = (str(manifest_path.resolve()), manifest_path.stat().st_mtime_ns, model_name)
    return key, load_corpus_reference_texts(manifest_path)


async def score_offline_novelty(
    gap_texts: Sequence[str],
    *,
    references: Sequence[dict[str, Any]] | None = None,
    corpus_entries: Sequence[dict[str, Any]] | None = None,
    manifest_path: Path | str | None = None,
    embed_fn: EmbedFn | None = None,
    client: OllamaClient | None = None,
) -> list[dict[str, Any]]:
    """Score novelty in `[0, 10]` via cosine distance to local corpus + parsed references.

    Returns one dict per gap text with `offline_novelty_score`, `max_corpus_similarity`,
    `nearest_corpus_ref`, and `nearest_corpus_year`. Gracefully returns `None` scores when
    local embeddings or corpus entries are unavailable.
    """
    texts = [str(t or "").strip() for t in gap_texts]
    empty = [
        {
            "offline_novelty_score": None,
            "max_corpus_similarity": None,
            "nearest_corpus_ref": "",
            "nearest_corpus_year": "",
        }
        for _ in texts
    ]
    if not texts:
        return []

    model_name = settings.OLLAMA_EMBEDDING_MODEL
    embedder = embed_fn
    if embedder is None:
        llm = client or ollama_client

        async def _default_embed(batch: list[str]) -> list[list[float]]:
            return await llm.embed_batch(batch, model=model_name, priority=Priority.ANALYSIS)

        embedder = _default_embed

    corpus_vecs: list[list[float]] = []
    corpus_meta: list[dict[str, Any]] = []

    try:
        if corpus_entries is not None:
            corpus_meta = list(corpus_entries)
            if corpus_meta:
                corpus_vecs = await embedder([str(e.get("text") or "") for e in corpus_meta])
        else:
            mpath = Path(manifest_path or settings.GAP_CORPUS_MANIFEST_PATH)
            cache_key, loaded_meta = await asyncio.to_thread(_inspect_manifest, mpath, model_name)
            if cache_key is not None and loaded_meta:
                if embed_fn is None and client is None and cache_key in _CORPUS_EMB_CACHE:
                    corpus_meta, corpus_vecs = _CORPUS_EMB_CACHE[cache_key]
                else:
                    corpus_meta = loaded_meta
                    corpus_vecs = await embedder([e["text"] for e in corpus_meta])
                    if embed_fn is None and client is None:
                        _CORPUS_EMB_CACHE[cache_key] = (corpus_meta, corpus_vecs)

        local_refs = _normalize_local_refs(references)[:60]
        local_vecs = await embedder([e["text"] for e in local_refs]) if local_refs else []
        all_meta = corpus_meta + local_refs
        all_vecs = corpus_vecs + local_vecs
        if not all_meta or not all_vecs or len(all_meta) != len(all_vecs):
            return empty

        gap_vecs = await embedder(texts)
        if len(gap_vecs) != len(texts):
            return empty
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"[GAPS] offline novelty scoring unavailable: {exc}")
        return empty

    results: list[dict[str, Any]] = []
    for gvec in gap_vecs:
        best_sim = -1.0
        best_meta: dict[str, Any] | None = None
        for rvec, meta in zip(all_vecs, all_meta, strict=True):
            sim = _cosine_similarity(gvec, rvec)
            if sim > best_sim:
                best_sim = sim
                best_meta = meta
        clamped_sim = max(0.0, min(1.0, best_sim))
        novelty = round((1.0 - clamped_sim) * 10.0, 2)
        results.append(
            {
                "offline_novelty_score": novelty,
                "max_corpus_similarity": round(clamped_sim, 4),
                "nearest_corpus_ref": str((best_meta or {}).get("title") or "")[:180],
                "nearest_corpus_year": str((best_meta or {}).get("year") or ""),
            }
        )
    return results


def compute_gap_composite_score(
    *,
    plausibility_score: float | None = None,
    offline_novelty_score: float | None = None,
    evidence_score: float | None = None,
    llm_novelty_score: float | None = None,
) -> float:
    """Combine available gap signals into a `[0, 10]` ranking score.

    Rewards high link plausibility (`0.40`), high offline novelty vs local corpus (`0.35`),
    and *low* existing verified evidence (`0.25`, since lower evidence = more unexplored).
    Weights re-normalize automatically when optional signals are unavailable.
    """
    weighted: list[tuple[float, float]] = []
    if plausibility_score is not None:
        weighted.append((0.40, max(0.0, min(1.0, float(plausibility_score)))))
    if offline_novelty_score is not None:
        weighted.append((0.35, max(0.0, min(1.0, float(offline_novelty_score) / 10.0))))
    if evidence_score is not None:
        weighted.append((0.25, max(0.0, min(1.0, 1.0 - float(evidence_score)))))

    if not weighted:
        if llm_novelty_score is not None:
            return round(max(0.0, min(10.0, float(llm_novelty_score))), 2)
        return 0.0

    total_w = sum(w for w, _ in weighted)
    norm_score = sum(w * v for w, v in weighted) / total_w
    return round(norm_score * 10.0, 2)
