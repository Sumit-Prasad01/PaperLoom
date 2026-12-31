# PaperLoom System Architecture

## 1. Overview

PaperLoom is a **PDF-only, local-first** multi-user research paper intelligence platform running on Windows + RTX 3050 (4 GB VRAM), restructured in Phase 2 around the **Option B Lean Local Stack**:

- **Frontend:** Thin Streamlit UI (`frontend/`, `httpx` client + native `iter_lines()` SSE parser, HTML-escaped rendering, user-scoped `@st.cache_data` caches, zero `src/` or `requests` imports).
- **API & Job Runner (single process by default):** FastAPI (`api/main.py`, prefix `/api/v1`, UUID path validation, explicit CORS allowlists, graceful shutdown hooks, `X-Request-ID` correlation) hosting the in-process PostgreSQL `FOR UPDATE SKIP LOCKED` job loop (`src/paperloom/pipeline/job_runner.py`). Set `PAPERLOOM_DISABLE_JOB_RUNNER=1` to run `job_runner --worker-only` separately.
- **Inference:** Local **Ollama** (`qwen3.5:4b` multimodal for chat/structured/VLM + `embeddinggemma-2:740m` 768d embeddings) and local Hugging Face **`BAAI/bge-reranker-v2-m3`** (fp16 cross-encoder for reranking & faithfulness verification), serialized within one process through the hybrid sync+async `ResourceCoordinator` (`src/paperloom/infra/resources.py`, `F-04` fixed).
- **Backing services (`docker-compose.yml`):** PostgreSQL 17 (consolidated Alembic baseline schema `0001_initial_schema.py`), Redis 8.4 (`--maxmemory-policy noeviction` — auth/blocklist/refresh/lockout/rate-limits/sessions/`chat_version` only; zero job queues or duplicate `chat_memory`), Qdrant (model-scoped 768d collection), and Neo4j `5.26.35-community`.
- **Offline scope:** Zero external LLM, web-search, or scholarly API calls. Reference linking runs offline across sibling uploaded PDFs (`src/paperloom/tools/local_references.py`).

## 2. Layer Architecture

```mermaid
flowchart TB
  UI[Streamlit frontend/ httpx] -->|Bearer JWT + HttpOnly cookie| API[FastAPI api/]
  API --> SVC[services/ auth, chat, redis, analysis_payload, export]
  API --> QA[rag/qa.py + retriever.py]
  API --> JR[pipeline/job_runner.py SKIP LOCKED]
  JR --> ING[pipeline/ingest.py]
  JR --> RUN[pipeline/analysis_runner.py -> paper_analysis.py]
  RUN --> STG[pipeline/stages/*]
  ING --> PARSE[rag/pdf/* + pdf_parser.py]
  STG & QA & ING --> OLLAMA[infra/ollama_client.py]
  QA & STG --> VER[rag/verifier.py + reranker.py]
  OLLAMA & VER --> RC[infra/resources.py ResourceCoordinator]
  RUN & QA --> KG[knowledge_graph/ store.py + queries.py]
  ING & RUN & SVC --> DB[(PostgreSQL database/repos/*)]
  ING & QA --> QDRANT[(Qdrant)]
```

## 3. Data & Control Flow

1. **Auth (`services/auth_service.py`, `api/auth_router.py`):** Async `bcrypt` (`asyncio.to_thread`) + `PyJWT` HS256 (`type == "access"` allowlist), 30 min access tokens, 7 day single-use rotating refresh tokens in Redis + `HttpOnly; SameSite=Lax` cookie (`paperloom_refresh`, `COOKIE_SECURE` configurable), authenticated owner-checked `DELETE /auth/session/{id}`, proxy-safe IP lockout via `TRUSTED_PROXIES`, transactional rate-limit pipeline fallback (prod `auth_*` fails closed).
2. **Ingestion (`api/paper_router.py` -> Postgres `jobs` -> `pipeline/job_runner.py` -> `pipeline/ingest.py`):** Streams upload with `%PDF-` magic-byte check, 50 MB / 20-file / 250 MB quotas, SHA-256 hash, `file_size_bytes`, atomic `PaperAnalysis` reservation (`409` on duplicate), exact-match `BASE_DIR`-anchored PDF serving (`F-30` fixed). `rag/pdf/{protocol,pymupdf_backend,docling_backend}.py` parses layout/tables/figures with `_DOCLING_LOCK` around `converter.convert()`, PyMuPDF fallback, and pre-parse page limit check. `ingest_pdf` always cleans up DB rows, files, and partial vectors on failure even when `paper_id` was pre-reserved (`F-02` fixed), persists `parser_used`, describes figures sequentially, parses references offline, and embeds chunks into `active_collection_name()` using deterministic `paperloom:` UUID5 point IDs.
3. **Analysis (`pipeline/analysis_runner.py` -> `paper_analysis.py` -> `stages/*`):** Paginates Qdrant chunks via public `scroll_chunks` (zero `_store.client` leaks). Runs plain async stages with native Ollama JSON Schema `format` + strict Pydantic v2 validation, verifier-driven surgical critic patching, entity & triple canonicalization (`entity_aliases` via Postgres `ON CONFLICT DO UPDATE`), chunked triple extraction windows, input-fingerprinted checkpoints in `jobs`/`job_stages`, `failed_stages` tracking, and atomic `GraphEvolutionTracker.rebuild_chat_snapshots(...)` counting cumulative paper prefixes and separating canonical `edge:src|REL|tgt` closure keys from `prose:` gaps (`F-01` fixed).
4. **Knowledge Graph (`knowledge_graph/store.py`, `queries.py`, `canonicalize.py`, `gap_scoring.py`):** Startup `ensure_neo4j_schema()` creates unique `:Paper(paper_id)` constraint and composite `(chat_id, name)` / `(chat_id, external_id)` indexes. Writes use `UNWIND` batching with isolated per-triple fallback, `:Entity` fallback labels, `paper_ids`/`aliases` lists, and keyed `EVALUATED_ON {paper_id, metric}` edges so multi-metric `ACHIEVES` results never overwrite each other (`F-08` fixed). Read queries enforce `ALL(x IN nodes(path) WHERE x.chat_id = $chat_id)` via public `count_entity_graph` and `export_entity_triples`.
5. **Hybrid GraphRAG QA (`rag/retriever.py`, `router.py`, `qa.py`, `knowledge_graph/graphrag.py`):** Deterministic 4-way query router -> Qdrant dense search + built-in `BM25Okapi` (via `scroll_chunks`, Redis `chat_version` invalidated) + RRF + `BAAI/bge-reranker-v2-m3` + weighted `networkx` PPR & cached Louvain community summaries -> budgeted context assembly with `wrap_data()` framing -> incremental Ollama NDJSON streaming emitting `delta` chunks and final `sources` event. *(Phase 3 finishes `F-05` live `query_type`/`alias_map` wiring and `F-06` verifier cap/fail-closed behavior.)*
6. **Exports (`api/export_router.py`, `services/export_service.py`):** Lazy server-side generation for `zip`, `bibtex`, `ris`, `markdown`, `docx`, `latex`, `graphml`, and `json`, plus `POST /chats/{id}/bibliography/import`.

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
- **Remaining roadmap items** (not yet implemented): Phase 3 (`F-05`, `F-06`, `F-12`–`F-16`, `F-20`, `F-24`) and Phase 4 (`F-11` PyMuPDF fast-path + Docling escalation + VRAM/latency tuning, `F-21` eval rigor, `F-25` test suite overhaul, `docs/EVALUATION.md` / `docs/GPU_BUDGET.md` regeneration). See [IMPROVEMENT_PLAN.md](IMPROVEMENT_PLAN.md).
