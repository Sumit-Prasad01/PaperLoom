# AMARIS GPU VRAM Budget & Measured Benchmarks

- **Generated:** 2026-12-29 14:44 UTC
- **Device:** `NVIDIA GeForce RTX 3050 Laptop GPU`
- **CUDA available:** `True`
- **Total VRAM:** `4095.5 MB`
- **Configured budget (`GPU_BUDGET_GB`):** `3.30 GB`
- **PyTorch:** `2.15.0+cu132`

| Model | Policy | Dtype | PyTorch Resident (MB) | PyTorch Peak (MB) | Throughput | Notes |
| --- | --- | --- | ---: | ---: | --- | --- |
| `ollama:embeddinggemma-2:740m` | ollama-resident | GGUF Q8_0 | 0.0 | 0.0 | 2.9 texts/s | dim=768, batch=16, 5468 ms (Ollama process manages VRAM) |
| `ollama:qwen3.5:4b` | ollama-resident | GGUF Q4_K_M | 0.0 | 0.0 | 2.9 tok/s | 52 tok in 17946 ms (think=False) |
| `BAAI/bge-reranker-v2-m3` | stage-serialized | fp16 | 1083.0 | 1091.6 | 26.2 pairs/s | load ~7511 ms, batch=8 |

## Windows & RTX 3050 4 GB Operational Notes

- All Ollama calls and local `BAAI/bge-reranker-v2-m3` inference are serialized via `ResourceCoordinator`.
- Docling runs on CPU (`DOCLING_DEVICE=cpu`, `DOCLING_ENABLE_OCR=false` by default) so layout analysis uses `0 MB` VRAM.
- Set `FORCE_CPU=true` to run the reranker on CPU as a safe fallback.
