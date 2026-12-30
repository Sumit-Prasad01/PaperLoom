"""Dataset loaders and schema utilities for evaluation."""

from __future__ import annotations

import json
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent


def load_jsonl(filename: str, limit: int | None = None) -> list[dict]:
    path = DATASET_DIR / filename
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows
