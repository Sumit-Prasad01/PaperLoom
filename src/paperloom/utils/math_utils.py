"""Shared vector math and embedding normalization helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity between equal-length vectors, returning 0.0 on degenerate inputs."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def normalize_embeddings(
    raw_vecs: Sequence[Sequence[float]],
    expected_count: int,
    target_dim: int,
    model_name: str,
) -> list[list[float]]:
    """Validate count/dimension, truncate to `target_dim`, and L2-normalize embedding rows."""
    if len(raw_vecs) != expected_count:
        raise ValueError(
            f"Ollama /api/embed returned {len(raw_vecs)} vectors for {expected_count} inputs"
        )
    out: list[list[float]] = []
    for row in raw_vecs:
        if len(row) < target_dim:
            raise ValueError(f"Embedding dim {len(row)} < expected {target_dim} for {model_name}")
        sliced = row[:target_dim]
        norm = math.sqrt(sum(float(x) * float(x) for x in sliced)) or 1e-12
        out.append([float(x) / norm for x in sliced])
    return out
