"""Optional offline-corpus bootstrapper: fetches arXiv PDFs listed in papers.jsonl."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import httpx

DATASET_DIR = Path(__file__).resolve().parent
PAPERS_FILE = DATASET_DIR / "papers.jsonl"
PDF_DIR = DATASET_DIR / "pdfs"
_ARXIV_ID_RE = re.compile(r"^(?:\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+/\d{7}(?:v\d+)?)$", re.IGNORECASE)
_MAX_PDF_BYTES = 50 * 1024 * 1024


def load_paper_records(path: Path = PAPERS_FILE) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def download_all(
    limit: int | None = None,
    delay_s: float = 3.0,
    out_dir: Path = PDF_DIR,
    papers_file: Path = PAPERS_FILE,
) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = load_paper_records(path=papers_file)
    if limit is not None:
        records = records[:limit]

    saved: list[Path] = []
    with httpx.Client(
        timeout=30.0, follow_redirects=True, headers={"User-Agent": "PaperLoom-Eval/1.0"}
    ) as client:
        for idx, rec in enumerate(records):
            arxiv_id = str(rec["arxiv_id"]).strip()
            if not _ARXIV_ID_RE.match(arxiv_id):
                raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")
            safe_name = arxiv_id.replace("/", "_")
            dest = (out_dir / f"{safe_name}.pdf").resolve()
            if dest.parent != out_dir.resolve():
                raise ValueError(f"Unsafe destination path for {arxiv_id!r}")
            if dest.exists() and dest.stat().st_size > 1024:
                saved.append(dest)
                continue

            url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
            buf = bytearray()
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                for chunk in resp.iter_bytes(65536):
                    buf.extend(chunk)
                    if len(buf) > _MAX_PDF_BYTES:
                        raise ValueError(f"Downloaded PDF exceeds {_MAX_PDF_BYTES} bytes: {url}")
            if not buf.startswith(b"%PDF-"):
                raise ValueError(f"Unexpected non-PDF payload from {url}")
            dest.write_bytes(bytes(buf))
            saved.append(dest)
            if idx < len(records) - 1 and delay_s > 0:
                time.sleep(delay_s)
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch benchmark arXiv PDFs locally.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on paper count.")
    parser.add_argument("--delay", type=float, default=3.0, help="Polite delay between requests.")
    args = parser.parse_args()
    files = download_all(limit=args.limit, delay_s=args.delay)
    print(f"Downloaded/verified {len(files)} PDF(s) in {PDF_DIR}")


if __name__ == "__main__":
    main()
