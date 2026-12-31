"""PDF parser comparison runner evaluating PyMuPDF vs Docling backends."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

from evaluation.datasets.corpus_loader import load_corpus_manifest
from evaluation.metrics import (
    build_provenance_metadata,
    cluster_bootstrap_ci,
    format_ci,
    format_markdown_table,
    mean,
    reset_pytorch_peak_vram,
    sample_gpu_vram_mb,
)
from src.research_intelligence_system.rag.pdf_parser import parse_pdf_document


async def run_parser_eval(
    mode: str = "fake",
    limit: int | None = None,
    seed: int = 42,
    pdf_paths: list[Path] | None = None,
    backends: list[str] | None = None,
    source: str = "gold",
) -> dict[str, Any]:
    """Compare PDF parsing backends on downloaded, corpus, or fixture PDFs."""
    reset_pytorch_peak_vram()
    fallback_fixtures_used = False

    def _discover_pdfs() -> tuple[list[Path], bool]:
        if source == "corpus":
            entries = load_corpus_manifest(limit=limit, require_pdf=True)
            paths = [Path(e["pdf_path"]) for e in entries if e.get("pdf_path")]
            if paths:
                return paths, False
        dl_dir = Path("evaluation/datasets/pdfs")
        found = sorted(dl_dir.glob("*.pdf")) if dl_dir.exists() else []
        if found:
            return found, False
        return sorted(Path("tests/fixtures").glob("*.pdf")), True

    active_paths: list[Path]
    if pdf_paths is None:
        active_paths, fallback_fixtures_used = await asyncio.to_thread(_discover_pdfs)
    else:
        active_paths = list(pdf_paths)
    if limit is not None:
        active_paths = active_paths[:limit]

    selected_backends = backends or (["pymupdf"] if mode == "fake" else ["pymupdf", "docling"])
    results: dict[str, dict[str, float]] = {}
    cis: dict[str, dict[str, dict[str, float]]] = {}
    per_item: list[dict[str, Any]] = []
    rows: list[list[str]] = []

    for backend in selected_backends:
        latencies: list[float] = []
        lat_groups: list[str] = []
        text_counts: list[int] = []
        table_counts: list[int] = []
        figure_counts: list[int] = []
        ref_chars: list[int] = []
        failures = 0

        for path in active_paths:
            t0 = time.perf_counter()
            ok = True
            err_msg = ""
            n_txt = n_tab = n_fig = n_ref = 0
            try:
                chunks, parsed_doc = await parse_pdf_document(
                    str(path),
                    chat_id="eval-parser",
                    paper_id=path.stem,
                    source_filename=path.name,
                    backend=backend,
                )
                dur_ms = (time.perf_counter() - t0) * 1000.0
                n_txt = sum(1 for c in chunks if c.metadata.get("type") == "text")
                n_tab = len(parsed_doc.tables)
                n_fig = len(parsed_doc.figures)
                n_ref = len(parsed_doc.references_raw)
                latencies.append(dur_ms)
                lat_groups.append(path.stem)
                text_counts.append(n_txt)
                table_counts.append(n_tab)
                figure_counts.append(n_fig)
                ref_chars.append(n_ref)
            except Exception as exc:  # noqa: BLE001
                dur_ms = (time.perf_counter() - t0) * 1000.0
                ok = False
                err_msg = str(exc)
                failures += 1
                print(f"[PARSER EVAL] {backend} failed on {path.name}: {exc}")

            per_item.append(
                {
                    "item_id": path.stem,
                    "paper_id": path.stem,
                    "config": backend,
                    "ok": ok,
                    "error": err_msg,
                    "scores": {
                        "latency_ms": round(dur_ms, 2),
                        "text_chunks": float(n_txt),
                        "tables": float(n_tab),
                        "figures": float(n_fig),
                        "ref_chars": float(n_ref),
                    },
                }
            )

        fail_rate = failures / len(active_paths) if active_paths else 0.0
        lat_ci = cluster_bootstrap_ci(latencies, lat_groups, n_resamples=500, seed=seed)
        agg = {
            "avg_parse_ms": lat_ci["mean"],
            "avg_text_chunks": mean(text_counts),
            "total_tables": float(sum(table_counts)),
            "total_figures": float(sum(figure_counts)),
            "avg_ref_chars": mean(ref_chars),
            "failure_rate": round(fail_rate, 4),
        }
        results[backend] = agg
        cis[backend] = {"latency_ms": lat_ci}
        rows.append(
            [
                backend,
                format_ci(lat_ci["mean"], lat_ci["ci_low"], lat_ci["ci_high"], digits=1),
                f"{agg['avg_text_chunks']:.1f}",
                f"{int(agg['total_tables'])}",
                f"{int(agg['total_figures'])}",
                f"{agg['avg_ref_chars']:.0f}",
                f"{agg['failure_rate']:.1%}",
            ]
        )

    vram_mb = sample_gpu_vram_mb()
    table_md = format_markdown_table(
        [
            "Backend",
            "Avg ms/PDF (95% CI)",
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
            split="all",
            extra={
                "source": source,
                "pdf_count": len(active_paths),
                "fallback_fixtures_used": fallback_fixtures_used,
                "vram_mb": vram_mb,
            },
        ),
        "metrics": results,
        "confidence_intervals": cis,
        "per_item": per_item,
        "markdown": table_md,
    }
