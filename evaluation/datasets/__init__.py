"""Dataset loaders, split helpers, and SHA-256 manifest utilities for evaluation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

DATASET_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = DATASET_DIR / "manifest.json"
CORPUS_MANIFEST_PATH = Path("artifacts/corpus/manifest.csv")
TRACKED_DATASETS: tuple[str, ...] = (
    "papers.jsonl",
    "qa_benchmark.jsonl",
    "triples_gold.jsonl",
    "summaries_gold.jsonl",
    "aliases_gold.jsonl",
)


def load_jsonl(
    filename: str,
    limit: int | None = None,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Load JSONL rows from `evaluation/datasets/`, optionally filtered by `split`."""
    norm_split = (split or "").strip().lower()
    if norm_split and norm_split not in ("all", "dev", "test"):
        raise ValueError(f"Unsupported dataset split: {split!r} (expected all|dev|test)")
    path = DATASET_DIR / filename
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if norm_split in ("dev", "test"):
                row_split = str(obj.get("split") or "").strip().lower()
                if row_split != norm_split:
                    continue
            rows.append(obj)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def sha256_file(path: Path) -> str:
    """Line-ending-normalized SHA-256 so checksums match across Windows CRLF and Linux LF."""
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def compute_dataset_manifest(
    dataset_dir: Path = DATASET_DIR,
    corpus_manifest: Path = CORPUS_MANIFEST_PATH,
) -> dict[str, Any]:
    """Compute SHA-256 checksums, versions, row counts, and split counts for eval datasets."""
    files_meta: dict[str, dict[str, Any]] = {}
    for name in TRACKED_DATASETS:
        p = dataset_dir / name
        if not p.exists():
            continue
        rows = [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        versions = sorted({str(r.get("dataset_version", "unknown")) for r in rows})
        split_counts: dict[str, int] = {}
        for r in rows:
            sp = str(r.get("split") or "unassigned")
            split_counts[sp] = split_counts.get(sp, 0) + 1
        files_meta[name] = {
            "sha256": sha256_file(p),
            "rows": len(rows),
            "versions": versions,
            "split_counts": split_counts,
        }

    external_meta: dict[str, dict[str, Any]] = {}
    if corpus_manifest.exists():
        external_meta[str(corpus_manifest).replace("\\", "/")] = {
            "sha256": sha256_file(corpus_manifest),
            "eval_only": True,
        }

    return {
        "schema_version": "1.2.0",
        "files": files_meta,
        "external_eval_only": external_meta,
    }


def write_dataset_manifest(
    out_path: Path = MANIFEST_PATH,
    dataset_dir: Path = DATASET_DIR,
    corpus_manifest: Path = CORPUS_MANIFEST_PATH,
) -> dict[str, Any]:
    manifest = compute_dataset_manifest(dataset_dir=dataset_dir, corpus_manifest=corpus_manifest)
    out_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def verify_dataset_manifest(
    manifest_path: Path = MANIFEST_PATH,
    dataset_dir: Path = DATASET_DIR,
) -> tuple[bool, list[str]]:
    """Verify tracked dataset JSONL checksums against `manifest.json`."""
    if not manifest_path.exists():
        return False, [f"missing manifest: {manifest_path}"]
    expected = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    for name, info in (expected.get("files") or {}).items():
        p = dataset_dir / name
        if not p.exists():
            errors.append(f"missing file: {name}")
            continue
        actual_sha = sha256_file(p)
        if actual_sha != info.get("sha256"):
            errors.append(
                f"checksum mismatch for {name}: expected {info.get('sha256')}, got {actual_sha}"
            )
    return len(errors) == 0, errors
