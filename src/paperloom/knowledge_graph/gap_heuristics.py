"""Domain taxonomy, 2-tier compatibility checks, and zero-training link-heuristic helpers."""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Sequence
from typing import Any

# Coarse domain hints for known modalities. Unknown / non-CS entities remain "general".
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
    ("graph_kg", re.compile(r"\bSimplE\b")),
    (
        "graph_kg",
        re.compile(
            r"\b(transe|transh|transr|transd|distmult|complex|rotate|conve|convkb|tucker|"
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

# Only unambiguous cross-modality contradictions are hard-blocked (when unbridged in graph).
_HARD_INCOMPATIBLE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"vision", "nlp"}),
        frozenset({"speech", "bio_chem"}),
    }
)

# High-affinity cross-domain overlaps that incur zero penalty.
_NATURAL_OVERLAPS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"nlp", "graph_kg"}),
        frozenset({"bio_chem", "graph_kg"}),
    }
)


def infer_domain(name: str, context: str = "") -> str:
    """Classify an entity into a coarse modality/domain, defaulting to `general`."""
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


def _has_graph_bridge(u: str, v: str, adj: dict[str, set[str]] | None, max_hops: int = 2) -> bool:
    if not adj:
        return False
    uk, vk = u.strip().lower(), v.strip().lower()
    if uk not in adj or vk not in adj:
        return False
    if vk in adj[uk]:
        return True
    visited = {uk}
    queue: deque[tuple[str, int]] = deque([(uk, 0)])
    while queue:
        cur, dist = queue.popleft()
        if dist >= max_hops:
            continue
        for nxt in adj.get(cur, ()):
            if nxt == vk:
                return True
            if nxt not in visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return False


def assess_domain_compatibility(
    source: str,
    target: str,
    *,
    adj: dict[str, set[str]] | None = None,
    source_context: str = "",
    target_context: str = "",
) -> tuple[bool, float, str]:
    """2-tier hybrid compatibility check returning `(allowed, compatibility_score, reason)`.

    1. Graph-first override: entities bridged within 2 hops in the chat's own graph are kept.
    2. Hard-drop only unambiguous cross-modality contradictions (`vision <-> nlp`,
       `speech <-> bio_chem`).
    3. Soft-penalty (`0.55`) for weak cross-domain pairings so interdisciplinary gaps survive.
    4. Unknown/`general` and `multimodal` entities remain untouched (`1.0` if bridged, else `0.90`/`1.0`).
    """
    src_dom = infer_domain(source, source_context)
    dst_dom = infer_domain(target, target_context)
    bridged = _has_graph_bridge(source, target, adj, max_hops=2)

    if src_dom == "multimodal" or dst_dom == "multimodal":
        return True, 1.0, "compatible"
    if src_dom == dst_dom and src_dom != "general":
        return True, 1.0, "compatible"
    if frozenset({src_dom, dst_dom}) in _NATURAL_OVERLAPS:
        return True, 1.0, "compatible"
    if src_dom == "general" or dst_dom == "general":
        return True, (1.0 if bridged else 0.90), "compatible_general"
    if bridged:
        return True, 0.80, f"graph_bridged:{src_dom}->{dst_dom}"
    if frozenset({src_dom, dst_dom}) in _HARD_INCOMPATIBLE_PAIRS:
        return False, 0.0, f"domain_mismatch:{src_dom}->{dst_dom}"
    return True, 0.55, f"weak_cross_domain:{src_dom}->{dst_dom}"


def is_domain_compatible(
    source: str,
    target: str,
    *,
    adj: dict[str, set[str]] | None = None,
    source_context: str = "",
    target_context: str = "",
) -> tuple[bool, str]:
    """Boolean compatibility helper wrapping `assess_domain_compatibility`."""
    allowed, _score, reason = assess_domain_compatibility(
        source,
        target,
        adj=adj,
        source_context=source_context,
        target_context=target_context,
    )
    return allowed, reason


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
    """Compute direct 2-hop and bipartite 3-hop (peer-closure) link heuristics."""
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
    """Return `(plausibility_score, breakdown)` for a candidate missing link."""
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
    elif m == "hybrid_low_pa":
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
    else:
        # Balanced hybrid default (PA tuned after 5-fold historical validation in evaluation/).
        eff_aa = max(feats["adamic_adar"], feats["peer_closure_aa"])
        eff_ra = max(feats["resource_allocation"], feats["peer_closure_ra"])
        raw = (
            0.25 * _saturate(eff_aa, scale=1.5)
            + 0.15 * max(feats["jaccard"], _saturate(feats["peer_count"], scale=2.0))
            + 0.15 * _saturate(eff_ra, scale=0.5)
            + 0.35 * _saturate(feats["preferential_attachment"], scale=12.0)
            + 0.10 * feats["hop_proximity"]
        )
        return round(min(1.0, max(0.0, raw)), 4), feats
    return round(raw, 4), feats
