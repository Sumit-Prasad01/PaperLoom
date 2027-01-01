"""Bounded Pydantic v2 API request/response schemas (PDF-only local Ollama)."""

from __future__ import annotations

from pydantic import BaseModel, EmailStr, Field, field_validator

from src.paperloom.config.settings import settings


def _validate_llm_id(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if cleaned not in settings.allowed_llm_models:
        raise ValueError(f"Unsupported model {cleaned!r}.")
    return cleaned


class RegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str | None = Field(default=None, max_length=2048)


class LogoutRequest(BaseModel):
    refresh_token: str | None = Field(default=None, max_length=2048)


class ChatCreateRequest(BaseModel):
    title: str = Field(default="New Chat", max_length=255)
    llm_id: str = Field(default_factory=lambda: settings.OLLAMA_MODEL, max_length=100)

    @field_validator("llm_id")
    @classmethod
    def _check_llm(cls, v: str) -> str:
        return _validate_llm_id(v) or settings.OLLAMA_MODEL


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    llm_id: str = Field(default_factory=lambda: settings.OLLAMA_MODEL, max_length=100)

    @field_validator("llm_id")
    @classmethod
    def _check_llm(cls, v: str) -> str:
        return _validate_llm_id(v) or settings.OLLAMA_MODEL


class ChatUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=255)
    llm_id: str | None = Field(default=None, max_length=100)

    @field_validator("llm_id")
    @classmethod
    def _check_llm(cls, v: str | None) -> str | None:
        return _validate_llm_id(v)


class GraphNode(BaseModel):
    id: str
    name: str
    type: str = "Entity"
    paper_id: str | None = None
    filename: str | None = None
    aliases: list[str] = Field(default_factory=list)


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    paper_id: str | None = None
    confidence: float | None = 1.0
    faithfulness_score: float | None = None
    metric: str | None = None
    score: float | None = None


class GraphResponse(BaseModel):
    nodes: list[GraphNode] = Field(default_factory=list)
    edges: list[GraphEdge] = Field(default_factory=list)
    total_nodes: int = 0
    total_edges: int = 0
    truncated: bool = False
    limit: int = 300


class EvolutionPoint(BaseModel):
    order: int
    year: int = 0
    paper_id: str | None = None
    paper_label: str | None = None
    nodes: int = 0
    edges: int = 0
    gaps: int = 0
    node_delta: int = 0
    edge_delta: int = 0
    gaps_closed: int = 0
    gaps_opened: int = 0
    closure_rate: float = 0.0
    velocity: float = 0.0


class VelocityStats(BaseModel):
    avg_velocity: float = 0.0
    peak_velocity: float = 0.0
    peak_at_order: int = 0
    trend: str = "insufficient_data"
    total_closed: int = 0
    total_opened: int = 0
    net_gap_change: int = 0


class GraphEvolutionResponse(BaseModel):
    curve: list[EvolutionPoint] = Field(default_factory=list)
    velocity_stats: VelocityStats
    snapshot_count: int = 0


class PersistentGapItem(BaseModel):
    gap: str
    appearances: int
    persistence: str
    evidence_score: float | None = None
    novelty_score: float | None = None
    supporting_papers: list[str] = Field(default_factory=list)


class PersistentGapsResponse(BaseModel):
    gaps: list[PersistentGapItem] = Field(default_factory=list)
    snapshot_count: int = 0
    min_appearances: int = 2
