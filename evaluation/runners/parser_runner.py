"""PDF parser comparison runner evaluating PyMuPDF vs Docling backends."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from evaluation.metrics import build_provenance_metadata, format_markdown_table, mean
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_document


async def run_parser_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
    pdf_paths: list[Path] | None = None,
    backends: list[str] | None = None,
) -> dict[str, Any]:
    """Compare PDF parsing backends on fixture or downloaded PDFs."""

    def _discover_pdfs() -> list[Path]:
        dl_dir = Path("evaluation/datasets/pdfs")
        found = sorted(dl_dir.glob("*.pdf")) if dl_dir.exists() else []
        return found if found else sorted(Path("tests/fixtures").glob("*.pdf"))

    if pdf_paths is None:
        pdf_paths = await asyncio.to_thread(_discover_pdfs)
    if limit is not None:
        pdf_paths = pdf_paths[:limit]

    selected_backends = backends or (["pymupdf"] if mode == "fake" else ["pymupdf", "docling"])
    results: dict[str, dict[str, float]] = {}
    rows: list[list[str]] = []

    for backend in selected_backends:
        latencies: list[float] = []
        text_counts: list[int] = []
        table_counts: list[int] = []
        figure_counts: list[int] = []
        ref_chars: list[int] = []
        failures = 0

        for path in pdf_paths:
            t0 = time.perf_counter()
            try:
                chunks, parsed_doc = await parse_pdf_document(
                    str(path),
                    chat_id="eval-parser",
                    paper_id=path.stem,
                    source_filename=path.name,
                    backend=backend,
                )
                latencies.append((time.perf_counter() - t0) * 1000.0)
                text_counts.append(sum(1 for c in chunks if c.metadata.get("type") == "text"))
                table_counts.append(len(parsed_doc.tables))
                figure_counts.append(len(parsed_doc.figures))
                ref_chars.append(len(parsed_doc.references_raw))
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"[PARSER EVAL] {backend} failed on {path.name}: {exc}")

        fail_rate = failures / len(pdf_paths) if pdf_paths else 0.0
        agg = {
            "avg_parse_ms": mean(latencies),
            "avg_text_chunks": mean(text_counts),
            "total_tables": float(sum(table_counts)),
            "total_figures": float(sum(figure_counts)),
            "avg_ref_chars": mean(ref_chars),
            "failure_rate": round(fail_rate, 4),
        }
        results[backend] = agg
        rows.append(
            [
                backend,
                f"{agg['avg_parse_ms']:.1f}",
                f"{agg['avg_text_chunks']:.1f}",
                f"{int(agg['total_tables'])}",
                f"{int(agg['total_figures'])}",
                f"{agg['avg_ref_chars']:.0f}",
                f"{agg['failure_rate']:.1%}",
            ]
        )

    table_md = format_markdown_table(
        [
            "Backend",
            "Avg ms/PDF",
            "Avg Text Chunks",
            "Tables",
            "Figures",
            "Avg Ref Chars",
            "Fail Rate",
        ],
        rows,
    )
    return {
        "metadata": build_provenance_metadata(
            suite="parser",
            mode=mode,
            seed=seed,
            extra={"pdf_count": len(pdf_paths)},
        ),
        "metrics": results,
        "markdown": table_md,
    }
