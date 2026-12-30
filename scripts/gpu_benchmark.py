"""Measure real VRAM, latency, and throughput for Ollama + `BAAI/bge-reranker-v2-m3` fp16."""

from __future__ import annotations

import asyncio
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from src.research_intelligence_system.config.settings import settings  # noqa: E402
from src.research_intelligence_system.infra.ollama_client import ollama_client  # noqa: E402
from src.research_intelligence_system.infra.resources import (  # noqa: E402
    clear_cuda_cache,
    get_gpu_memory_info,
)


def _reset_peak() -> None:
    clear_cuda_cache()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


async def _bench_ollama_embed() -> dict[str, Any]:
    texts = [
        "Transformers replace recurrence with multi-head self-attention for machine translation."
    ] * 16
    t0 = time.perf_counter()
    vecs = await ollama_client.embed_batch(texts, batch_size=16)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    dim = len(vecs[0]) if vecs else 0
    return {
        "name": f"`ollama:{settings.OLLAMA_EMBEDDING_MODEL}`",
        "policy": "ollama-resident",
        "dtype": "GGUF Q8_0",
        "alloc_mb": 0.0,
        "peak_mb": 0.0,
        "throughput": f"{len(texts) / max(elapsed_ms / 1000.0, 1e-4):.1f} texts/s",
        "notes": f"dim={dim}, batch=16, {elapsed_ms:.0f} ms (Ollama process manages VRAM)",
    }


async def _bench_ollama_chat() -> dict[str, Any]:
    prompt = "Summarize multi-head self-attention in two concise sentences."
    t0 = time.perf_counter()
    msg = await ollama_client.chat(prompt, temperature=0.0, max_tokens=128)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    out_tok = (msg.usage_metadata or {}).get("output_tokens", 0)
    return {
        "name": f"`ollama:{settings.OLLAMA_MODEL}`",
        "policy": "ollama-resident",
        "dtype": "GGUF Q4_K_M",
        "alloc_mb": 0.0,
        "peak_mb": 0.0,
        "throughput": f"{out_tok / max(elapsed_ms / 1000.0, 1e-4):.1f} tok/s",
        "notes": f"{out_tok} tok in {elapsed_ms:.0f} ms (think={settings.OLLAMA_THINK})",
    }


def _bench_reranker(device: str) -> dict[str, Any]:
    from sentence_transformers import CrossEncoder

    pairs = [
        ("How do Transformers work?", "Multi-head self-attention relates positions in a sequence."),
        (
            "What is BERT?",
            "BERT is a bidirectional encoder pre-trained on masked language modeling.",
        ),
    ] * 8
    _reset_peak()
    kwargs: dict[str, Any] = {"device": device, "local_files_only": True}
    if device == "cuda":
        kwargs["model_kwargs"] = {"dtype": torch.float16}
    t0 = time.perf_counter()
    try:
        model = CrossEncoder(settings.RERANKER_MODEL_NAME, **kwargs)
    except TypeError:
        kwargs.pop("model_kwargs", None)
        model = CrossEncoder(settings.RERANKER_MODEL_NAME, **kwargs)
    t1 = time.perf_counter()
    with torch.inference_mode():
        _ = model.predict(pairs, batch_size=settings.RERANKER_BATCH_SIZE)
    elapsed_ms = (time.perf_counter() - t1) * 1000.0
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2) if device == "cuda" else 0.0
    alloc_mb = torch.cuda.memory_allocated() / (1024**2) if device == "cuda" else 0.0
    del model
    clear_cuda_cache()
    return {
        "name": f"`{settings.RERANKER_MODEL_NAME}`",
        "policy": "stage-serialized",
        "dtype": "fp16" if device == "cuda" else "fp32",
        "alloc_mb": round(alloc_mb, 1),
        "peak_mb": round(peak_mb, 1),
        "throughput": f"{len(pairs) / max(elapsed_ms / 1000.0, 1e-4):.1f} pairs/s",
        "notes": f"load ~{(t1 - t0) * 1000:.0f} ms, batch={settings.RERANKER_BATCH_SIZE}",
    }


def _write_report(rows: list[dict[str, Any]], gpu_info: dict[str, Any], device: str) -> Path:
    out_path = ROOT / "docs" / "GPU_BUDGET.md"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# AMARIS GPU VRAM Budget & Measured Benchmarks",
        "",
        f"- **Generated:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Device:** `{gpu_info.get('device', device)}`",
        f"- **CUDA available:** `{gpu_info.get('cuda_available', False)}`",
        f"- **Total VRAM:** `{gpu_info.get('total_mb', 0):.1f} MB`",
        f"- **Configured budget (`GPU_BUDGET_GB`):** `{settings.GPU_BUDGET_GB:.2f} GB`",
        f"- **PyTorch:** `{torch.__version__}`",
        "",
        "| Model | Policy | Dtype | PyTorch Resident (MB) | PyTorch Peak (MB) | Throughput | Notes |",
        "| --- | --- | --- | ---: | ---: | --- | --- |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['policy']} | {r['dtype']} | {r['alloc_mb']} | "
            f"{r['peak_mb']} | {r['throughput']} | {r['notes']} |"
        )
    lines.extend(
        [
            "",
            "## Windows & RTX 3050 4 GB Operational Notes",
            "",
            "- All Ollama calls and local `BAAI/bge-reranker-v2-m3` inference are serialized via `ResourceCoordinator`.",
            "- Docling runs on CPU (`DOCLING_DEVICE=cpu`, `DOCLING_ENABLE_OCR=false` by default) so layout analysis uses `0 MB` VRAM.",
            "- Set `FORCE_CPU=true` to run the reranker on CPU as a safe fallback.",
            "",
        ]
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


async def _run_all() -> None:
    device = "cuda" if torch.cuda.is_available() and not settings.FORCE_CPU else "cpu"
    gpu_info = get_gpu_memory_info()
    rows: list[dict[str, Any]] = []
    try:
        for label, fn in (
            ("ollama_embed", _bench_ollama_embed),
            ("ollama_chat", _bench_ollama_chat),
        ):
            try:
                print(f"Benchmarking {label} ...")
                rows.append(await fn())
            except Exception as exc:  # noqa: BLE001
                print(f"Skipped {label}: {exc}")
                rows.append(
                    {
                        "name": f"`{label}`",
                        "policy": "ollama",
                        "dtype": "-",
                        "alloc_mb": 0.0,
                        "peak_mb": 0.0,
                        "throughput": "n/a",
                        "notes": str(exc)[:100],
                    }
                )
        try:
            print(f"Benchmarking reranker on {device} ...")
            rows.append(_bench_reranker(device))
        except Exception as exc:  # noqa: BLE001
            print(f"Skipped reranker: {exc}")
            rows.append(
                {
                    "name": f"`{settings.RERANKER_MODEL_NAME}`",
                    "policy": "stage",
                    "dtype": device,
                    "alloc_mb": 0.0,
                    "peak_mb": 0.0,
                    "throughput": "n/a",
                    "notes": str(exc)[:100],
                }
            )
    finally:
        await ollama_client.aclose()
    out = _write_report(rows, gpu_info, device)
    print(f"Wrote {out}")


if __name__ == "__main__":
    asyncio.run(_run_all())
