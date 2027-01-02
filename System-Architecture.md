# PaperLoom System Architecture

## 1. Overview

PaperLoom is a **PDF-only, local-first** multi-user research paper intelligence platform running on Windows + RTX 3050 (4 GB VRAM), restructured in Phase 2 around the **Option B Lean Local Stack**:

- **Frontend:** Thin Streamlit UI (`frontend/`, `httpx` client + native `iter_lines()` SSE parser, HTML-escaped rendering, user-scoped `@st.cache_data` caches, zero `src/` or `requests` imports).
- **API & Job Runner (single process by default):** FastAPI (`api/main.py`, prefix `/api/v1`, UUID path validation, explicit CORS allowlists, graceful shutdown hooks, `X-Request-ID` correlation) hosting the in-process PostgreSQL `FOR UPDATE SKIP LOCKED` job loop (`src/paperloom/pipeline/job_runner.py`). Set `PAPERLOOM_DISABLE_JOB_RUNNER=1` to run `job_runner --worker-only` separately.
- **Inference:** Local **Ollama** (`qwen3.5:4b` multimodal for chat/structured/VLM + `embeddinggemma-2:740m` 768d embeddings) and local Hugging Face **`BAAI/bge-reranker-v2-m3`** (fp16 cross-encoder, `policy="stage"`, for reranking & faithfulness verification), serialized within one process through the hybrid sync+async `ResourceCoordinator` (`src/paperloom/infra/resources.py` + `gpu_utils.py`, `F-04` fixed).
- **Backing services (`docker-compose.yml`):** PostgreSQL 17 (consolidated Alembic baseline schema `0001_initial_schema.py`), Redis 8.4 (`--maxmemory-policy noeviction` — auth/blocklist/refresh/lockout/rate-limits/sessions/`chat_version` only; zero job queues or duplicate `chat_memory`), Qdrant (model-scoped 768d collection), and Neo4j `5.26.35-community`.
- **Offline scope:** Zero external LLM, web-search, or scholarly API calls. Reference linking runs offline across sibling uploaded PDFs (`src/paperloom/tools/local_references.py`).

## 2. Layer Architecture

```mermaid
flowchart TB
  UI[Streamlit frontend/ httpx] -->|Bearer JWT + HttpOnly cookie| API[FastAPI api/]
  API --> SVC[services/ auth, chat, paper, workspace, qa, redis, analysis_payload, export]
  API --> QA[rag/qa.py + qa_context.py + retriever.py]
  API --> JR[pipeline/job_runner.py SKIP LOCKED]
  JR --> ING[pipeline/ingest.py]
  JR --> RUN[pipeline/analysis_runner.py -> paper_analysis.py]
  RUN --> STG[pipeline/stages/*]
  ING --> PARSE[rag/pdf/* + pdf_parser.py]
  STG & QA & ING --> OLLAMA[infra/ollama_client.py + ollama_helpers.py]
  QA & STG --> VER[rag/verifier.py + reranker.py]
  OLLAMA & VER --> RC[infra/resources.py + gpu_utils.py ResourceCoordinator]
  RUN & QA --> KG[knowledge_graph/ store.py + writes.py + queries.py]
  ING & RUN & SVC --> DB[(PostgreSQL database/repos/*)]
  ING & QA --> QDRANT[(Qdrant)]
```

## 3. Data & Control Flow

1. **Auth (`services/auth_service.py`, `api/auth_router.py`, `api/health_router.py`):** Async `bcrypt` (`asyncio.to_thread`, `>72`-byte UTF-8 rejection in registration and verification) + `PyJWT` HS256 (`type == "access"` allowlist), unified registration duplicate error, 30 min access tokens, 7 day single-use rotating refresh tokens in Redis + `HttpOnly; SameSite=Lax` cookie (`paperloom_refresh`, `COOKIE_SECURE` required `True` in production with non-wildcard `FRONTEND_ORIGIN_URL`), `uuid.UUID`-validated atomic Lua owner-checked `DELETE /auth/session/{id}` (clears cookie only when `removed`), proxy-safe IP lockout via `TRUSTED_PROXIES`, rate limiting across auth/export/import/analyze/page/cancel/delete/figure/tables/figures/graph routes (prod `auth_*`, login lockout, and heavy scopes `paper_upload`/`paper_analyze`/`paper_cancel`/`paper_delete`/`paper_page`/`chat_message`/`export`/`bib_import` fail closed), `X-Request-ID` validation, CSP/HSTS headers, `llm_id` allow-listing (`ALLOWED_LLM_MODELS`), production `/health` + `/health/ready` metadata redaction, and authenticated `GET /api/v1/models` (`F-31`).
2. **Ingestion (`api/paper_router.py` -> `services/paper_service.py` -> Postgres `jobs` -> `pipeline/job_runner.py` -> `pipeline/ingest.py`):** `Content-Length` `413` fast-fail, `request.form(max_files=1, max_fields=1)` (`MultiPartException -> 400`), unlocked pre-stream quota fast-fail, streams upload with `%PDF-` magic-byte check and `MAX_MB` cap, acquires per-user advisory lock + SQL `SUM(file_size_bytes)` quota check **after** streaming (with `BaseException` file/rollback cleanup), SHA-256 hash, atomic `PaperAnalysis` reservation (`409` on duplicate, DB + file rollback if `create_job` fails), `realpath` + `commonpath` anchoring for PDF serving/ingest/figures (`F-30` fixed, strict image media-type allow-list). `rag/pdf/{protocol,pymupdf_backend,pymupdf_layout,docling_backend}.py` parses layout/tables/figures (single PDF open in `PyMuPDFParser.parse`) with `_DOCLING_LOCK` around `converter.convert()`, PyMuPDF fallback, and pre-parse page limit check. `ingest_pdf` always cleans up DB rows, files, and partial vectors on failure even when `paper_id` was pre-reserved (`F-02` fixed), persists `parser_used`, describes figures sequentially, parses references offline (token-Jaccard matching, plausible year bounds, `"Last, F."` author handling), and embeds chunks into `active_collection_name()` using deterministic `paperloom:` UUID5 point IDs.
3. **Analysis (`pipeline/analysis_runner.py` -> `paper_analysis.py` -> `stages/*`):** Paginates Qdrant chunks via public `scroll_chunks` (zero `_store.client` leaks). Runs plain async stages with native Ollama JSON Schema `format` (slim gap schemas + streamed `structured_chat` stall timeout) + strict Pydantic v2 validation, verifier-driven sentence-anchored surgical critic patching (`paper_summary_text()` fallback, `comparison`/`cross_paper_gaps` reloaded on resume; `F-12` fixed), chat-wide entity & triple canonicalization with union-find chaining guard (`entity_aliases` via Postgres `ON CONFLICT DO UPDATE`), BM25-prefiltered faithfulness verification across all chunks (no `[:48]` cap, fail-closed `is_supported=None` triples; `F-06` fixed), chunked triple extraction windows, `coordinator.release("reranker")` after `gap_detection`, `asyncio.to_thread`-offloaded `score_gaps` in `stages/gaps.py` (`gap_helpers.py`), per-stage input fingerprints (`F-13` fixed), `failed_stages` tracking, and atomic `GraphEvolutionTracker.rebuild_chat_snapshots(...)` counting cumulative paper prefixes and separating canonical `edge:src|REL|tgt` closure keys from `prose:` gaps (`F-01` fixed). Production responses redact raw exception details (`health`, `job_runner`, `paper_router`, `chat_service`, `analysis_ui`).
4. **Knowledge Graph (`knowledge_graph/store.py`, `writes.py`, `queries.py`, `canonicalize.py`, `gap_scoring.py`, `gap_heuristics.py`):** Startup `ensure_neo4j_schema()` creates unique `:Paper(paper_id)` constraint and composite `(chat_id, name)` / `(chat_id, external_id)` indexes. `create_paper_node` uses `ON CREATE SET p.chat_id = $chat_id` with tenant-guarded `ON MATCH SET`; `delete_paper_graph` requires non-empty `chat_id`. Writes use `UNWIND` batching with isolated per-triple fallback, `:Entity` fallback labels, `paper_ids`/`aliases` lists, and keyed `EVALUATED_ON {paper_id, metric}` edges so multi-metric `ACHIEVES` results never overwrite each other (`F-08` fixed). Read queries enforce `ALL(x IN nodes(path) WHERE x.chat_id = $chat_id)` via public `count_entity_graph` and `export_entity_triples`.
5. **Hybrid GraphRAG QA (`rag/retriever.py`, `bm25_index.py`, `retriever_graph.py`, `router.py`, `qa.py`, `qa_context.py`, `knowledge_graph/graphrag.py`):** Deterministic 4-way query router (receives `known_entities`/`alias_map` before routing) -> Qdrant dense search + built-in `BM25Okapi` (via `scroll_chunks`, Redis `chat_version` invalidated, `time.monotonic()` TTL) + RRF + `BAAI/bge-reranker-v2-m3` (`policy="stage"`) + single-pass weighted `networkx` PPR (`min(0.25, ppr_score * 0.20)` fused with clamped sigmoid-normalized reranker logits) & cached Louvain community summaries -> budgeted context assembly with `wrap_data()` framing -> incremental Ollama NDJSON streaming emitting `delta` chunks, structured `error` events (`"Stream error."`, never dumping/persisting partial answers; `F-14`), and final `sources` event using short-lived DB sessions around pre/post persistence on both streaming and non-streaming QA (`F-15` fixed, `F-05` fixed).
6. **Paginated API & Frontend (`api/paper_router.py`, `frontend/`):** `get_latest_jobs_for_chats` uses `postgresql.distinct_on(Job.chat_id)`, both `get_chat_figures_grouped` and `get_paper_figures` omit filesystem `image_path` in SQL, `/analysis` supports `include_details`/`limit`/`offset`, `/tables`, `/figures`, and `/references` paginate server-side (`F-16`), and `job_runner.py` / `ANALYSIS_STATUS_MAP` / `frontend/app.py` preserve `"partial"` analysis status. `frontend/graph_ui.py` regex-patches PyVis's `href` `popup.innerHTML` sink with `popup.textContent` and asserts none remains; `frontend/api_client.py` avoids caching `None` in `_ModelsCache` (cleared on login); `frontend/analysis_ui.py` renders `"N/A"` for missing faithfulness and generic error messages; `frontend/app.py` uses stable message-ID widget keys and `open_authed_stream` (`F-24`).
7. **Exports (`api/export_router.py`, `services/export_service.py`, `utils/exporters.py`, `utils/bib_exporters.py`):** Rate-limited lazy server-side generation for `zip`, `bibtex` (single-pass `_escape_bib`), `ris`, `markdown`, `docx` (XML control-char stripped), `latex`, `graphml` (XML control-char stripped), and `json`, plus capped `POST /chats/{id}/bibliography/import` with client-side 2 MB pre-check and `csv.Error` handling.

## 4. Database Schema (SQLAlchemy 2.0 `Mapped[]`, Alembic `0001_initial_schema.py`)

| Table | Purpose |
| --- | --- |
| `users`, `chats`, `messages` | Multi-user accounts, workspaces (dropped `allow_search`/`is_deleted`), chat history single source of truth (`query_type`, `sources`, `confidence`). |
| `paper_analyses`, `paper_tables`, `paper_figures`, `paper_references`, `knowledge_triples` | Parsed paper artifacts (`NOT NULL file_hash`, `file_size_bytes`, `parser_used`, `failed_stages`, dropped redundant `triples`/`references_raw` JSON columns), triples single source of truth (`verified_override`). |
| `entity_aliases` | Canonicalization merges unique on `(chat_id, entity_type, alias_name)`. |
| `paper_comparisons`, `literature_reviews` | Unique per `chat_id` upserts (`ranking`, `field_insight`). |
| `graph_snapshots` | Unique `(chat_id, paper_id)`, cumulative prefix counts, canonical `edge:` vs `prose:` gap keys, Definition 5 `velocity == closure_rate`. |
| `jobs`, `job_stages` | Durable Postgres job queue (`ix_jobs_claimable`, hostname-only `worker_id`, heartbeat-only stale recovery) and stage checkpoints. |

## 5. Runtime Durability & Remaining Planned Phases

- `job_runner.py` recovers stale `running` jobs purely by `heartbeat_at < cutoff` (never PID-filtered, `F-07` fixed).
- `infra/executors.py` centralizes the managed `ThreadPoolExecutor` and shuts it down cleanly alongside Ollama, Redis, SQLAlchemy, Qdrant, and Neo4j in `api/main.py` lifespan (`F-19`).
- Redis `chat_version:{chat_id}` increments on ingest, analysis, paper delete, and chat delete to invalidate caches cleanly.
- **Remaining roadmap items** (not yet implemented): Phase 4 (`F-11` PyMuPDF fast-path + Docling escalation + VRAM/latency tuning, `F-21` eval rigor, `F-25` test suite overhaul, `docs/EVALUATION.md` / `docs/GPU_BUDGET.md` regeneration). See [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md).
