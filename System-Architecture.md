# AMARIS System Architecture

## 1. Overview

AMARIS is a **PDF-only, local-first** multi-user research paper intelligence platform running on Windows + RTX 3050 (4 GB VRAM):

- **Frontend:** Streamlit (`frontend/app.py`, native `iter_lines()` SSE parser, HTML-escaped rendering, user-scoped `@st.cache_data` caches).
- **API:** FastAPI (`api/main.py`, prefix `/api/v1`, UUID path validation, graceful shutdown hooks, `X-Request-ID` correlation).
- **Inference:** Local **Ollama** (`qwen3.5:4b` multimodal for chat/structured/VLM + `embeddinggemma-2:740m` 768d embeddings) and local Hugging Face **`BAAI/bge-reranker-v2-m3`** (fp16 cross-encoder for reranking & faithfulness verification), all serialized through `ResourceCoordinator` (`infra/resources.py`).
- **Backing services (`docker-compose.yml`):** PostgreSQL 17 (Alembic-managed), Redis 8.4 (`--maxmemory-policy noeviction`), Qdrant (model-scoped 768d collection), and Neo4j `5.26.35-community`.
- **Offline scope:** Zero external LLM, web-search, or scholarly API calls. Reference linking runs offline across sibling uploaded PDFs (`tools/local_references.py`).

## 2. Layer Architecture

```mermaid
flowchart TB
  UI[Streamlit frontend/] -->|Bearer JWT + HttpOnly cookie| API[FastAPI api/]
  API --> SVC[services/ auth, chat, redis]
  API --> QA[rag/qa.py + retriever.py]
  API --> WORKER[worker.py via Redis amaris:jobs]
  WORKER --> ING[pipeline/ingest.py]
  WORKER --> RUN[pipeline/analysis_runner.py]
  RUN --> STG[pipeline/stages.py]
  ING --> PARSE[rag/pdf_backends.py + pdf_parser.py]
  STG & QA & ING --> OLLAMA[infra/ollama_client.py]
  QA & STG --> VER[rag/verifier.py + reranker.py]
  OLLAMA & VER --> RC[infra/resources.py ResourceCoordinator]
  RUN & QA --> KG[knowledge_graph/ neo4j_service.py]
  ING & RUN & SVC --> DB[(PostgreSQL database/)]
  ING & QA --> QDRANT[(Qdrant)]
```

## 3. Data & Control Flow

1. **Auth (`services/auth_service.py`, `api/auth_router.py`):** Direct `bcrypt` + `PyJWT` HS256 (`type == "access"` allowlist), 30 min access tokens, 7 day single-use rotating refresh tokens in Redis + `HttpOnly; SameSite=Lax` cookie (`COOKIE_SECURE` configurable), proxy-safe IP lockout via `TRUSTED_PROXIES`.
2. **Ingestion (`api/paper_router.py` -> `worker.py` -> `pipeline/ingest.py`):** Streams upload with `%PDF-` magic-byte check, 50 MB / 20-file / 250 MB quotas, SHA-256 hash, atomic `PaperAnalysis` reservation (`409` on duplicate), `503` rollback on queue outage. Docling CPU (`DOCLING_ENABLE_OCR=false` default; opt-in `RapidOcrOptions(backend="onnxruntime")`) parses layout/tables/figures with PyMuPDF fallback and pre-parse page limit check. Figures are described sequentially (`concurrency=1`, SHA-256 cache), references parsed offline, chunks embedded sequentially (`batch=32`) with deterministic `uuid5(paper_id:chunk_id)` point IDs into `active_collection_name()`. Failure rolls back DB, Qdrant, PDF, and figure dir.
3. **Analysis (`pipeline/analysis_runner.py` -> `pipeline/stages.py`):** Paginated, sorted Qdrant scroll from `active_collection_name()`. Runs plain async stages with native Ollama JSON Schema `format` + strict Pydantic v2 validation (`domain/schemas.py`, `extra="forbid"` on `TripleListOutput`), verifier-driven surgical critic patching (`SummaryPatchOutput` with non-regressing faithfulness rollback, `CRITIC_MAX_ATTEMPTS=1` default), entity & triple canonicalization (`knowledge_graph/canonicalize.py` persisted to `entity_aliases`), chunked triple extraction windows (up to 3 priority windows), input-fingerprinted checkpoints in `jobs`/`job_stages`, short-lived `AsyncSessionLocal()` per write, raw-triple persistence before Stage 6 checkpoint success, sequential year-ordered `GraphEvolutionTracker` snapshots (excluding `:Paper` and `:ExternalPaper`), and cross-paper short-circuit when 0 papers succeeded.
4. **Knowledge Graph (`knowledge_graph/neo4j_service.py`, `canonicalize.py`, `gap_scoring.py`):** Parameterized Cypher with 9 crisp `VALID_RELATIONS` + `RELATION_ALIASES` and typed node-label merges via `alias_lookup`, `paper_ids` and `aliases` list tracking on shared nodes, structured `(s)-[:EVALUATED_ON {metric, score}]->(d:Dataset)` materialization from parsed `ACHIEVES` objects, `MATCH`-only local citation targets, safe orphan pruning on paper delete, depth-clamped `get_subgraph(1..3)`, and chat-scoped gap scoring (zero `artifacts/corpus/` coupling: 2-tier graph-first domain compatibility, zero-training direct 2-hop + bipartite 3-hop heuristics, and `embeddinggemma-2:740m` novelty strictly against the chat's `paper_references` and sibling paper summaries).
5. **Hybrid GraphRAG QA (`rag/retriever.py`, `rag/router.py`, `rag/qa.py`, `knowledge_graph/graphrag.py`):** Deterministic 4-way query router (`factual`, `comparative`, `thematic`, `summary_or_gap`) -> Qdrant dense search (`doc_type` isolated from `type="community"` summaries) + built-in `BM25Okapi` (TTL/LRU + Redis `chat_version` validated, pre-filtered `paper_ids`, skips communities) + `chunk_id`-keyed RRF + `BAAI/bge-reranker-v2-m3` + weighted `networkx` Personalized PageRank triples & cached Louvain community summaries -> budgeted water-filling context assembly with cross-bucket dedupe and `wrap_data()` framing -> true incremental Ollama NDJSON streaming emitting `delta` chunks and final `sources` event (with additive `query_type`). Degrades gracefully to chunk-only QA if Neo4j is unavailable.

## 4. Database Schema (Alembic: `0001_initial_schema.py` → `0002_entity_aliases.py`)

| Table | Purpose |
| --- | --- |
| `users`, `chats`, `messages` | Multi-user accounts, chats, message history + citation JSON (`Float` confidence). |
| `paper_analyses`, `paper_tables`, `paper_figures`, `paper_references`, `knowledge_triples` | Parsed paper artifacts (SHA-256 `file_hash`, unique `(chat_id, file_hash)`), extracted entities/summaries/faithfulness/gaps, triples with support flags. |
| `entity_aliases` | Inspectable, reversible canonicalization merges unique on `(chat_id, entity_type, alias_name)`. |
| `paper_comparisons`, `literature_reviews` | Unique per `chat_id` upserts (`ranking` JSON list, `field_insight`). |
| `graph_snapshots` | Unique `(chat_id, paper_id)`, `paper_label`, `gap_delta`, `gap_keys`, `gaps_detail`, Definition 5 `velocity == closure_rate`. |
| `jobs`, `job_stages` | Single durable job & checkpoint store (`fingerprint`, `model_name`, token counts, partial unique index on active `analyze` per chat). |

## 5. Worker Durability & Cache Invalidation

- `worker.py` drains orphaned `amaris:jobs:processing` entries and re-queues stranded DB `queued` jobs on startup.
- Redis `chat_version:{chat_id}` increments after ingest, analysis, paper delete, and chat delete so Qdrant search, BM25, and QA caches invalidate cleanly across processes.
- Both API (`lifespan`) and worker (`shutdown_worker`) cleanly close `ollama_client`, Redis, SQLAlchemy engine, Qdrant, Neo4j, and executor pools.
