from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Origins & environment
    FRONTEND_ORIGIN_URL: str = "http://localhost:8501"
    BACKEND_ORIGIN_URL: str = "http://127.0.0.1:8000/api/v1"
    ENVIRONMENT: str = "development"
    TRUSTED_PROXIES: str = ""  # comma-separated proxy IPs allowed to supply X-Forwarded-For

    # Backing services
    DATABASE_URL: str = ""
    QDRANT_URL: str = "http://127.0.0.1:6333"
    REDIS_URL: str = "redis://127.0.0.1:6379/0"
    NEO4J_URI: str = "bolt://127.0.0.1:7687"
    NEO4J_USER: str = "neo4j"
    NEO4J_PASSWORD: str = ""

    # Auth (multi-user JWT + rotating refresh + HttpOnly cookie)
    SECRET_KEY: str = ""
    COOKIE_SECURE: bool = False  # set True when served behind HTTPS

    # PDF parsing (Docling defaults to born-digital CPU mode; opt-in RapidOCR/ONNX)
    PDF_PARSER: str = "docling"  # docling | pymupdf
    DOCLING_DEVICE: str = "cpu"  # cpu keeps 0 MB VRAM on 4 GB GPU
    DOCLING_ENABLE_OCR: bool = False
    EXTRACT_FIGURES: bool = True
    ENABLE_FIGURE_VLM: bool = True
    VLM_MAX_FIGURES_PER_PAPER: int = 4

    # Local Ollama (sole LLM, VLM, and embedding provider)
    OLLAMA_BASE_URL: str = "http://127.0.0.1:11434"
    OLLAMA_MODEL: str = "qwen3.5:4b"
    OLLAMA_VLM_MODEL: str = "qwen3.5:4b"
    OLLAMA_EMBEDDING_MODEL: str = "embeddinggemma-2:740m"
    ALLOWED_LLM_MODELS: str = ""
    OLLAMA_THINK: bool = False
    OLLAMA_NUM_CTX: int = 8192
    OLLAMA_KEEP_ALIVE: str = "5m"
    OLLAMA_TIMEOUT_SECONDS: int = 180
    CRITIC_MODEL: str = ""
    CRITIC_MAX_ATTEMPTS: int = (
        1  # Verifier-driven surgical critic enabled (+3.6% faith, 1.46x latency)
    )

    # Vector store & retrieval
    EMBEDDING_MODEL_NAME: str = "embeddinggemma-2:740m"
    EMBEDDING_DIM: int = 768
    QDRANT_COLLECTION_PER_MODEL: bool = True
    CONTEXTUAL_CHUNK_HEADERS: bool = True
    ENABLE_MULTI_QUERY: bool = False
    ENABLE_MMR_DIVERSIFY: bool = True
    MMR_LAMBDA: float = 0.75
    ENABLE_GRAPHRAG_COMMUNITIES: bool = True
    GRAPHRAG_CONTEXT_CHAR_BUDGET: int = 12000
    GRAPHRAG_MAX_COMMUNITIES: int = 6
    GRAPHRAG_PPR_TOP_K: int = 15

    # Local cross-encoder reranker & faithfulness verifier (GPU-serialized via ResourceCoordinator)
    RERANKER_MODEL_NAME: str = "BAAI/bge-reranker-v2-m3"
    RERANKER_BATCH_SIZE: int = 8
    GPU_BUDGET_GB: float = 3.3
    FORCE_CPU: bool = False
    VERIFIER_SUMMARY_THRESHOLD: float = 0.50
    VERIFIER_TRIPLE_THRESHOLD: float = 0.55
    VERIFIER_GAP_THRESHOLD: float = 0.45
    GAP_WORKSPACE_NOVELTY_ENABLED: bool = True
    QA_CONFIDENCE_ABSTAIN_ENABLED: bool = False
    QA_ABSTENTION_THRESHOLD: float = 0.25

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT.strip().lower() == "production"

    @property
    def trusted_proxy_set(self) -> list[str]:
        return [ip.strip() for ip in (self.TRUSTED_PROXIES or "").split(",") if ip.strip()]

    @property
    def allowed_llm_models(self) -> frozenset[str]:
        configured = [m.strip() for m in (self.ALLOWED_LLM_MODELS or "").split(",") if m.strip()]
        if configured:
            return frozenset(configured)
        return frozenset(m.strip() for m in (self.OLLAMA_MODEL, self.OLLAMA_VLM_MODEL) if m.strip())


_WEAK_SECRET_MARKERS = (
    "replace-with",
    "change_me",
    "changeme",
    "your-secret",
    "secret-key-here",
)


def validate_startup_security(cfg: Settings | None = None) -> None:
    """Fail fast on weak SECRET_KEY or unsafe production cookie/CORS settings."""
    target = cfg or settings
    key = (target.SECRET_KEY or "").strip()
    lowered = key.lower()
    if len(key) < 32 or any(marker in lowered for marker in _WEAK_SECRET_MARKERS):
        raise RuntimeError(
            "Insecure SECRET_KEY: must be at least 32 characters and not a placeholder value."
        )
    if target.is_production:
        if not target.COOKIE_SECURE:
            raise RuntimeError("Insecure production config: COOKIE_SECURE must be True.")
        origin = (target.FRONTEND_ORIGIN_URL or "").strip()
        if not origin or origin == "*" or not origin.startswith("https://"):
            raise RuntimeError(
                "Insecure production config: FRONTEND_ORIGIN_URL must be a non-wildcard https:// origin."
            )


settings = Settings()
