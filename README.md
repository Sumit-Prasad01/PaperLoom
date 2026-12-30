# AMARIS: Autonomous Multi-Agent Research Intelligence System

AMARIS is a **PDF-only, local-first** research-paper workspace built for a single workstation (Windows/PowerShell + RTX 3050 4 GB VRAM). A signed-in user creates a chat, uploads PDFs, indexes them into Qdrant using local Ollama embeddings (`embeddinggemma-2:740m`, 768d), and runs a plain-async analysis pipeline powered by local Ollama (`qwen3.5:4b` multimodal) plus a GPU-serialized local cross-encoder (`BAAI/bge-reranker-v2-m3`, fp16). There are no external LLM, web-search, or scholarly API dependencies.

## Architecture

```mermaid
flowchart TB
  U[Researcher] --> S[Streamlit UI :8501]
  S -->|JWT Bearer + HttpOnly refresh cookie / SSE| F[FastAPI :8000 /api/v1]
  F --> PG[(PostgreSQL 17)]
  F --> R[(Redis 8.4, noeviction)]
  F --> W[Durable Worker .venv]
  W --> PDF[Docling CPU / PyMuPDF fallback]
  PDF --> Q[(Qdrant 768d)]
  W --> RC[ResourceCoordinator GPU Lane]
  RC --> O[Ollama qwen3.5:4b + embeddinggemma-2:740m]
  RC --> CE[BAAI/bge-reranker-v2-m3 fp16]
  W --> N[(Neo4j 5.26.35)]
  W --> PG
  S -->|Ask question| F
  F --> QA[Hybrid GraphRAG QA + incremental SSE]
  QA --> Q & N & R & RC
```

## Key Features

- **Multi-user auth:** direct `bcrypt` password hashing, short-lived `PyJWT` HS256 access tokens (30 min), single-use rotating refresh tokens in Redis + `HttpOnly; SameSite=Lax` cookie, proxy-safe rate limiting (`TRUSTED_PROXIES`).
- **PDF parsing:** Docling on CPU (`DOCLING_ENABLE_OCR=false` default for born-digital papers; opt-in `RapidOcrOptions(backend="onnxruntime")` for scanned PDFs) with automatic PyMuPDF fallback, pre-parse page limit check, escaped Markdown tables, figure cropping, and sequential `qwen3.5:4b` figure descriptions.
- **Retrieval & QA:** Qdrant dense (`embeddinggemma-2:740m` 768d, model-scoped collection with `doc_type` community isolation) + built-in `BM25Okapi` (Redis `chat_version` invalidated) + RRF fusion + `BAAI/bge-reranker-v2-m3` + GraphRAG (`networkx` weighted Personalized PageRank + cached Louvain community summaries + 4-way query router + budgeted context assembly) + true incremental Ollama NDJSON streaming with inline `[n]` citations and PDF page preview.
- **Analysis pipeline (`pipeline/stages.py` + `pipeline/analysis_runner.py`):** entity extraction + canonicalization (`entity_aliases`), `qwen3.5:4b` synthesis, verifier-driven surgical JSON-patch critic (`CRITIC_MAX_ATTEMPTS=1` default with rollback gate), unified reranker faithfulness & full-chunk numeric checks, chunked JSON-Schema-enforced triple extraction (9 crisp `VALID_RELATIONS` + `RELATION_ALIASES`), typed Neo4j graph building (`paper_ids` + `aliases` + materialized `EVALUATED_ON {metric, score}`), offline local reference cross-linking, chat-scoped gap detection (`gap_scoring.py`: author-stated limitations + `Model`/`Method` missing edges, 2-tier domain check, zero-training heuristics, chat/ref novelty), year-ordered graph evolution snapshots, comparison (`ranking: List[str]`), cross-paper gaps, and literature review.
- **Exports:** content-hashed ZIP bundle (JSON, CSV, BibTeX, RIS, Markdown, DOCX, LaTeX, GraphML/JSON, evolution CSV, manifest) + local `.bib`/`.csv` import.

## Repository Map

| Path | Responsibility |
| --- | --- |
| `api/` | FastAPI app (`main.py`), shared deps (`deps.py`), bounded schemas (`schemas.py`), routers (`auth`, `chat`, `graph`, `paper`, `health`). |
| `frontend/` | Streamlit UI (`app.py`, `api_client.py`, `auth_ui.py`, `sidebar_ui.py`, `analysis_ui.py`, `graph_ui.py`, `export_ui.py`, `page_viewer.py`, `state.py`, `styles.py`). |
| `src/research_intelligence_system/domain/` | Canonical `VALID_RELATIONS` (9 relations + `RELATION_ALIASES`), `classify_section`, strict Pydantic v2 LLM schemas (`SummaryPatchOutput`, `TripleListOutput`), and versioned prompts (`PROMPT_VERSIONS` v3/v4). |
| `src/research_intelligence_system/infra/` | Unified `ResourceCoordinator` GPU lane and shared async `ollama_client`. |
| `src/research_intelligence_system/pipeline/` | `stages.py` (plain async stages), `ingest.py`, and `analysis_runner.py`. |
| `src/research_intelligence_system/rag/` | `pdf_backends.py`, `pdf_parser.py`, `chunking.py`, `vector_store.py`, `retriever.py`, `router.py`, `reranker.py`, `verifier.py`, `qa.py`. |
| `src/research_intelligence_system/knowledge_graph/` | `canonicalize.py`, `gap_scoring.py`, `graphrag.py`, `neo4j_service.py`, `graph_builder.py`, `graph_evolution_tracker.py`. |
| `src/research_intelligence_system/database/` | Consolidated SQLAlchemy 2.0 models (`jobs` + `job_stages`), lazy engine, scoped/batched repositories. |
| `src/research_intelligence_system/services/` | `auth_service.py`, `chat_service.py`, `redis_service.py`. |
| `src/research_intelligence_system/tools/` | `local_references.py` (offline bibliography parser + sibling-paper cross-linker). |
| `src/research_intelligence_system/worker.py` | Durable Redis + PostgreSQL worker with startup processing-queue drain & stranded-job recovery. |
| `alembic/` | Alembic migrations (`0001_initial_schema.py`, `0002_entity_aliases.py`). |
| `evaluation/` | Offline/live harness (`parser`, `retrieval`, `answer`, `triples`, `summary`, `gaps`, `cost`, `all`) and `artifacts/corpus/` loader. |
| `scripts/` | `smoke_test.py`, `gpu_benchmark.py`, `canonicalize_existing_graphs.py`, `reindex_embeddings.py`, `backfill_paper_id.py`, `find_orphans.py`. |
| `tests/` | Unit & integration tests plus deterministic fakes (`tests/fakes.py`). |

## Prerequisites & Setup (Windows / PowerShell)

1. Install and start [Ollama](https://ollama.com/) and pull the local models:
   ```powershell
   ollama pull qwen3.5:4b
   ollama pull embeddinggemma-2:740m
   ```
2. Ensure `BAAI/bge-reranker-v2-m3` is present in the Hugging Face cache (downloaded automatically on first live use unless `HF_HUB_OFFLINE=1`).
3. Copy `.env.example` to `.env`, set PostgreSQL/Neo4j credentials and a random `SECRET_KEY` (>= 32 chars). Never commit `.env`.
4. Start backing services and run migrations:
   ```powershell
   docker compose up -d
   .\.venv\Scripts\alembic.exe upgrade head
   ```
   *(If upgrading an older local database created before the clean baseline, wipe the Docker Postgres/Qdrant/Neo4j volumes first so schemas start clean.)*
5. Run API, worker, and Streamlit UI in separate terminals:
   ```powershell
   .\.venv\Scripts\uvicorn.exe api.main:app --host 0.0.0.0 --port 8000
   .\.venv\Scripts\python.exe -m src.research_intelligence_system.worker
   .\.venv\Scripts\streamlit.exe run frontend/app.py
   ```

## Checks, Evaluation & Benchmarks

```powershell
# Unit tests & coverage
.\.venv\Scripts\python.exe -m pytest -m "not integration and not gpu" --cov

# Lint & type checks
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m mypy src api

# Offline evaluation harness
.\.venv\Scripts\python.exe -m evaluation.run --suite all --mode fake --update-docs

# Live RTX 3050 GPU benchmark (writes docs/GPU_BUDGET.md)
.\.venv\Scripts\python.exe scripts/gpu_benchmark.py

# End-to-end API smoke test
.\.venv\Scripts\python.exe scripts/smoke_test.py --cleanup
```

## Documentation

- [System-Architecture.md](System-Architecture.md) — detailed architecture, data model, security, and runtime flow.
- [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md) — full codebase audit and restructuring record.
- [docs/EVALUATION.md](docs/EVALUATION.md) — evaluation results report.
- [docs/GPU_BUDGET.md](docs/GPU_BUDGET.md) — RTX 3050 4 GB VRAM measurements.
