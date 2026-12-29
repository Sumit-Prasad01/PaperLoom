"""Shared operational constants for AMARIS (PDF-only local Ollama stack)."""

from src.research_intelligence_system.config.settings import settings

# Upload & worker limits
BASE_DIR = "artifacts/data"
MAX_MB = 50
MAX_FILES_PER_CHAT = 20
MAX_USER_STORAGE_MB = 250
MAX_PDF_PAGES = 300
WORKER_CONCURRENCY = 1
JOB_STALE_SECONDS = 180
JOB_HEARTBEAT_SEC = 15

# Default selectable model derived from settings
LLM_OPTIONS = [settings.OLLAMA_MODEL]

# Frontend polling
POLL_INTERVAL = 2.0
MAX_POLLS = 120

# QA limits
RAG_TIMEOUT = 30
MIN_ANSWER = 30

# PDF parsing & chunking
MIN_CHARS = 40
MIN_PAGE_CHARS = 30
MIN_CHUNK_CHARS = 50
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Vector store (Ollama embeddinggemma-2:740m -> 768d)
COLLECTION_NAME = "research_papers"
EMBED_BATCH_SIZE = 32
VECTOR_DIM = 768
EMBEDDING_MODEL_NAME = settings.OLLAMA_EMBEDDING_MODEL

# Hybrid retriever
DENSE_FETCH_K = 20
BM25_FETCH_K = 20
FINAL_TOP_K = 5
RRF_K = 60

# Cross-encoder reranker (GPU-serialized fp16)
RERANKER_MODEL_NAME = settings.RERANKER_MODEL_NAME
RERANK_BATCH_SIZE = settings.RERANKER_BATCH_SIZE

# Auth (services/auth_service.py)
ALGORITHM = "HS256"
ACCESS_TTL = 30  # minutes
REFRESH_TTL = 60 * 24 * 7  # minutes (7 days)
SESSION_TTL = 60 * 15  # seconds (15 min single-use UI handoff if needed)
MIN_PASSWORD_LEN = 10
LOGIN_FAIL_LIMIT = 5
LOGIN_LOCKOUT_SECONDS = 900

# Chat service & Redis memory
MAX_HISTORY = 6
MAX_Q_CHARS = 800
MAX_MEMORY_MSGS = 10
MSG_TTL = 60 * 60 * 24  # 24 h
