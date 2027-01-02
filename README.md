# PaperLoom

PaperLoom is a **PDF-only, local-first** research-paper workspace built for a single workstation (Windows/PowerShell + RTX 3050 4 GB VRAM). A signed-in user creates a workspace, uploads PDFs, indexes them into Qdrant using local Ollama embeddings (`embeddinggemma-2:740m`, 768d), and runs an in-process analysis pipeline powered by local Ollama (`qwen3.5:4b` multimodal) plus a GPU-serialized local cross-encoder (`BAAI/bge-reranker-v2-m3`, fp16). There are no external LLM, web-search, or scholarly API dependencies.

## Architecture (Option B — Single-Process API + In-Process Postgres Job Runner)

```mermaid
flowchart TB
  U[Researcher] --> S[Streamlit UI :8501]
  S -->|JWT Bearer + HttpOnly refresh cookie / SSE| F[FastAPI :8000 /api/v1]
  F --> PG[(PostgreSQL 17)]
  F --> R[(Redis 8.4, noeviction - auth/rate/version)]
  F --> JR[In-Process Job Loop FOR UPDATE SKIP LOCKED]
  JR --> PDF[Docling CPU / PyMuPDF fallback]
  PDF --> Q[(Qdrant 768d)]
  JR & QA --> RC[ResourceCoordinator GPU Lane]
  RC --> O[Ollama qwen3.5:4b + embeddinggemma-2:740m]
  RC --> CE[BAAI/bge-reranker-v2-m3 fp16]
  JR --> N[(Neo4j 5.26.35)]
  JR --> PG
  S -->|Ask question| F
  F --> QA[Hybrid GraphRAG QA + incremental SSE]
  QA --> Q & N & R & RC
```

## Key Features

- **Multi-user auth:** async `bcrypt` password hashing, short-lived `PyJWT` HS256 access tokens (30 min), single-use rotating refresh tokens in Redis + `HttpOnly; SameSite=Lax` cookie (`paperloom_refresh`), owner-checked session revocation, proxy-safe rate limiting (`TRUSTED_PROXIES`).
- **Single-process GPU serialization:** FastAPI runs the PostgreSQL `FOR UPDATE SKIP LOCKED` job loop in-process by default (`PAPERLOOM_DISABLE_JOB_RUNNER=1` disables it; `python -m src.paperloom.pipeline.job_runner --worker-only` runs standalone), so `ResourceCoordinator` truly serializes Ollama and `BAAI/bge-reranker-v2-m3` calls across ingest, analysis, and QA.
- **PDF parsing:** `src/paperloom/rag/pdf/` (`protocol.py`, `pymupdf_backend.py`, `docling_backend.py` with locked `converter.convert()`) + `pdf_parser.py` orchestration, pre-parse page limit check, escaped Markdown tables, figure cropping, and sequential `qwen3.5:4b` figure descriptions. *(Phase 4 adds PyMuPDF fast-path + Docling complexity/OCR escalation.)*
- **Retrieval & QA:** Qdrant dense (`embeddinggemma-2:740m` 768d, model-scoped collection with `doc_type` community isolation) + built-in `BM25Okapi` (Redis `chat_version` invalidated, `time.monotonic()` TTL) + RRF fusion + `BAAI/bge-reranker-v2-m3` (`policy="stage"`, released between pipeline stages) + GraphRAG (`networkx` weighted Personalized PageRank run once per query with logit-fused boosts, forwarded `query_type`/`alias_map`, cached Louvain community summaries, 4-way query router, budgeted context assembly; `F-05` fixed) + incremental Ollama NDJSON streaming with short-lived DB sessions (`F-15` fixed) and structured SSE `error` events (`F-14` fixed), inline `[n]` citations, and PDF page preview.
- **Verification & analysis pipeline (`pipeline/stages/` + `pipeline/paper_analysis.py` + `pipeline/analysis_runner.py`):** entity extraction + chat-wide canonicalization with chaining guard (`entity_aliases`), `qwen3.5:4b` synthesis (`paper_summary_text()` fallback, `comparison`/`cross_paper_gaps` reloaded on resume; `F-12` fixed), verifier-driven sentence-anchored surgical JSON-patch critic (`CRITIC_MAX_ATTEMPTS=1` default with rollback gate), BM25-prefiltered reranker faithfulness verification across all paper chunks (no `[:48]` cap, fail-closed `is_supported=None` triples; `F-06` fixed), chunked JSON-Schema-enforced triple extraction (9 crisp `VALID_RELATIONS` + cleaned `RELATION_ALIASES`), batched `UNWIND` Neo4j graph building (`paper_ids` + `aliases` + keyed `EVALUATED_ON {paper_id, metric}`), offline local reference cross-linking (`Jaccard` + year/author guards), chat-scoped gap detection (`gap_scoring.py`, case-sensitive `\bSimplE\b`), per-stage input fingerprints (`F-13` fixed), cumulative prefix-counted graph evolution snapshots (`F-01` fixed), comparison, cross-paper gaps, and literature review.
- **Security, API & UI hardening:** Slim column projections, `DISTINCT ON` job status queries, paginated `/analysis`, `/tables`, `/figures`, and `/references` routes (`F-16`), authenticated `GET /api/v1/models` with production `/health` metadata redaction (`F-31`), multipart part caps (`max_files=1, max_fields=1`), post-stream advisory upload lock with `BaseException` cleanup, unified registration error + `>72`-byte UTF-8 `bcrypt` guard, rate limits on `cancel`/`delete`/`figure`/`tables`/`figures`/`graph*` routes, PyVis `popup.textContent` XSS fix, `"N/A"` faithfulness display, stable widget keys, and hardened SSE error handling (`F-24`).
- **Server-side exports (`api/export_router.py` + `services/export_service.py`):** lazy exports for ZIP bundle, BibTeX, RIS, Markdown, DOCX, LaTeX, GraphML, and JSON + local `.bib`/`.csv` bibliography import (keeping `python-docx`/ZIP/src imports out of `frontend/`).

## Repository Map

| Path | Responsibility |
| --- | --- |
| `api/` | FastAPI app (`main.py`), shared deps (`deps.py`), schemas (`schemas.py`), routers (`auth`, `chat`, `export`, `graph`, `paper`, `health`). |
| `frontend/` | Thin Streamlit UI (`app.py`, `config.py`, `helpers.py`, `api_client.py` via `httpx`, `auth_ui.py`, `sidebar_ui.py`, `analysis_ui.py`, `graph_ui.py`, `export_ui.py`, `page_viewer.py`, `state.py`, `styles.py`). Zero `src/` or `requests` imports. |
| `src/paperloom/domain/` | `VALID_RELATIONS` + `RELATION_ALIASES`, `Chunk`/`RecursiveTextSplitter` (`text_chunks.py`), strict Pydantic v2 LLM schemas (`schemas.py`, `schemas_graph.py`, `schemas_pipeline.py`), versioned prompts (`prompts.py`). |
| `src/paperloom/infra/` | Managed `ThreadPoolExecutor` (`executors.py`), hybrid sync+async `ResourceCoordinator` (`resources.py`, `gpu_utils.py`), shared async `ollama_client.py` (`ollama_helpers.py`). |
| `src/paperloom/pipeline/` | `job_runner.py`, `ingest.py`, `stage_helpers.py`, `paper_analysis.py`, `analysis_runner.py`, and `stages/` (`common`, `entities`, `summary`, `critic`, `triples`, `gaps`, `gap_helpers`, `synthesis`). |
| `src/paperloom/rag/` | `pdf/` (`protocol`, `pymupdf_backend`, `pymupdf_layout`, `docling_backend`), `pdf_parser.py`, `chunking.py`, `vector_store.py` (`vs_cache`, `vs_async`), `retriever.py` (`bm25_index`, `retriever_graph`), `router.py`, `reranker.py`, `verifier.py`, `qa.py` (`qa_context`). |
| `src/paperloom/knowledge_graph/` | `canonicalize.py`, `gap_scoring.py` (`gap_heuristics`), `graphrag.py`, `store.py`, `writes.py`, `queries.py`, `graph_evolution_tracker.py`. |
| `src/paperloom/database/` | SQLAlchemy 2.0 `Mapped[]` models (`models.py`, `models_core.py`, `models_pipeline.py`), lazy engine (`engine.py`), and split repositories under `repos/` (`workspaces`, `papers`, `paper_artifacts`, `triples`, `jobs`, `snapshots`). |
| `src/paperloom/services/` | `auth_service.py`, `chat_service.py`, `paper_service.py`, `workspace_service.py`, `qa_service.py`, `redis_service.py`, `analysis_payload.py`, `export_service.py`. |
| `src/paperloom/utils/` | `exporters.py`, `bib_exporters.py`, `math_utils.py`, `prompt_guard.py`, `text_utils.py`, `logger.py`, `observability.py`, `hf_loader.py`, `custom_exception.py`. |
| `src/paperloom/tools/` | `local_references.py` (offline bibliography parser + sibling-paper cross-linker). |
| `alembic/` | Clean consolidated baseline schema (`0001_initial_schema.py`, including `entity_aliases`). |
| `evaluation/` | Offline/live harness (`parser`, `retrieval`, `answer`, `triples`, `summary`, `gaps`, `cost`, `all`) and `artifacts/corpus/` loader. |
| `scripts/` | `smoke_test.py`, `gpu_benchmark.py`, `reindex_embeddings.py`, `find_orphans.py`. |
| `tests/` | Unit & integration tests plus deterministic fakes (`tests/fakes.py`). |

## Prerequisites & Setup (Windows / PowerShell)

1. Install and start [Ollama](https://ollama.com/) and pull the local models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull embeddinggemma-2:740m
   ```
2. Ensure `BAAI/bge-reranker-v2-m3` is present in the Hugging Face cache (downloaded automatically on first live use unless `HF_HUB_OFFLINE=1`).
3. Copy `.env.example` to `.env`, set PostgreSQL/Neo4j credentials and a random `SECRET_KEY` (>= 32 chars). Never commit `.env`.
4. Install dependencies, start backing services, and run migrations:
   ```powershell
   uv sync --group dev
   docker compose up -d
   .\.venv\Scripts\alembic.exe upgrade head
   ```
   *(If upgrading an older local database created before the Phase 2 clean schema reset, run `docker compose down -v` first so schemas start clean. Note: `uv.lock` is gitignored per `dc04e33`, so CI uses `uv sync --group dev`; PyTorch CUDA wheels on Windows RTX 3050 are not yet pinned via a `uv` CUDA index — see `docs/FOLLOWUPS.md`.)*
5. Run API (includes in-process job runner) and Streamlit UI in separate terminals:
   ```powershell
   .\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000
   .\.venv\Scripts\streamlit.exe run frontend/app.py
   ```
   *(Optional standalone worker mode: set `PAPERLOOM_DISABLE_JOB_RUNNER=1` on the API and run `.\.venv\Scripts\python.exe -m src.paperloom.pipeline.job_runner --worker-only`.)*

## Checks, Evaluation & Benchmarks

```powershell
# Unit tests & coverage
.\.venv\Scripts\pytest.exe -m "not integration and not gpu" --cov

# Lint, format & type checks
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\mypy.exe src api frontend evaluation scripts

# Offline evaluation regression gate
.\.venv\Scripts\python.exe -m evaluation.regression_gate

# Live Neo4j integration test
.\.venv\Scripts\pytest.exe -m integration tests/integration/test_neo4j_graph_api.py

# End-to-end API smoke test
.\.venv\Scripts\python.exe scripts/smoke_test.py --cleanup
```

## Documentation

- [System-Architecture.md](System-Architecture.md) — detailed architecture, data model, security, and runtime flow.
- [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) — codebase review, 31 verified findings, Option B architecture, phased roadmap, and deferred feature suggestions.
- `docs/EVALUATION.md` and `docs/GPU_BUDGET.md` — currently absent in the working tree (last snapshots exist in Git `HEAD`; Phase 4 regenerates them from live runs).
