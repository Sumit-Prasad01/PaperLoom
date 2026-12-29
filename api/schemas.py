"""Bounded Pydantic v2 API request/response schemas (PDF-only local Ollama)."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, EmailStr, Field

from src.research_intelligence_system.config.settings import settings


class RegisterRequest(BaseModel):
    email: EmailStr
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: Optional[str] = Field(default=None, max_length=2048)


class LogoutRequest(BaseModel):
    refresh_token: Optional[str] = Field(default=None, max_length=2048)


class ChatCreateRequest(BaseModel):
    title: str = Field(default="New Chat", max_length=255)
    llm_id: str = Field(default_factory=lambda: settings.OLLAMA_MODEL, max_length=100)


class ChatMessageRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    llm_id: str = Field(default_factory=lambda: settings.OLLAMA_MODEL, max_length=100)


class ChatUpdateRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=255)
    llm_id: Optional[str] = Field(default=None, max_length=100)


class GraphNode(BaseModel):
    id: str
    name: str
    type: str = "Entity"
    paper_id: Optional[str] = None
    filename: Optional[str] = None


class GraphEdge(BaseModel):
    source: str
    target: str
    relation: str
    paper_id: Optional[str] = None
    confidence: Optional[float] = 1.0
    faithfulness_score: Optional[float] = None


class GraphResponse(BaseModel):
    nodes: List[GraphNode] = Field(default_factory=list)
    edges: List[GraphEdge] = Field(default_factory=list)
    total_nodes: int = 0
    total_edges: int = 0
    truncated: bool = False
    limit: int = 300


class EvolutionPoint(BaseModel):
    order: int
    year: int = 0
    paper_id: Optional[str] = None
    paper_label: Optional[str] = None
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
    curve: List[EvolutionPoint] = Field(default_factory=list)
    velocity_stats: VelocityStats
    snapshot_count: int = 0


class PersistentGapItem(BaseModel):
    gap: str
    appearances: int
    persistence: str
    evidence_score: Optional[float] = None
    novelty_score: Optional[float] = None
    supporting_papers: List[str] = Field(default_factory=list)


class PersistentGapsResponse(BaseModel):
    gaps: List[PersistentGapItem] = Field(default_factory=list)
    snapshot_count: int = 0
    min_appearances: int = 2
