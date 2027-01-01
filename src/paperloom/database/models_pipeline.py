"""Pipeline, graph, synthesis, and job-queue SQLAlchemy 2.0 Mapped[] models."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.paperloom.database.models_core import Base, _utcnow


class KnowledgeTriple(Base):
    """Single source of truth for extracted knowledge triples (+ verified_override hook)."""

    __tablename__ = "knowledge_triples"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False
    )
    subject: Mapped[str] = mapped_column(String(255), nullable=False)
    relation: Mapped[str] = mapped_column(String(100), nullable=False)
    object: Mapped[str] = mapped_column(String(255), nullable=False)
    confidence: Mapped[float] = mapped_column(
        Float, default=1.0, server_default=text("1.0"), nullable=False
    )
    faithfulness_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    is_supported: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    verified_override: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    rejected_reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )

    __table_args__ = (
        Index("ix_triple_paper_supported", "paper_id", "is_supported"),
        Index("ix_triple_chat", "chat_id"),
    )


class PaperComparison(Base):
    __tablename__ = "paper_comparisons"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    comparison_table: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, server_default=text("'{}'::json"), nullable=False
    )
    ranking: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    evolution_trends: Mapped[str | None] = mapped_column(Text, nullable=True)
    positioning: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        server_default=text("now()"),
        nullable=False,
    )


class LiteratureReview(Base):
    __tablename__ = "literature_reviews"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    themes: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    review_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    research_gaps_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    future_directions: Mapped[str | None] = mapped_column(Text, nullable=True)
    cross_paper_gaps: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    cross_paper_novelty: Mapped[float | None] = mapped_column(Float, nullable=True)
    field_insight: Mapped[str | None] = mapped_column(Text, nullable=True)
    overall_quality: Mapped[float | None] = mapped_column(Float, nullable=True)
    bibliography: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=_utcnow,
        onupdate=_utcnow,
        server_default=text("now()"),
        nullable=False,
    )


class GraphSnapshot(Base):
    __tablename__ = "graph_snapshots"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False
    )
    paper_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    paper_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    paper_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    snapshot_order: Mapped[int] = mapped_column(Integer, nullable=False)
    node_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    edge_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    gap_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    node_delta: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    edge_delta: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    gap_delta: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    gaps_closed: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    gaps_opened: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    closure_rate: Mapped[float] = mapped_column(
        Float, default=0.0, server_default=text("0.0"), nullable=False
    )
    velocity: Mapped[float] = mapped_column(
        Float, default=0.0, server_default=text("0.0"), nullable=False
    )
    gap_keys: Mapped[list[str]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    gaps_detail: Mapped[list[dict[str, Any]]] = mapped_column(
        JSON, default=list, server_default=text("'[]'::json"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )

    __table_args__ = (
        UniqueConstraint("chat_id", "paper_id", name="uq_snapshot_chat_paper"),
        Index("ix_snapshot_chat_order", "chat_id", "snapshot_order"),
    )


class Job(Base):
    """Single durable Postgres job queue table (claimed via FOR UPDATE SKIP LOCKED)."""

    __tablename__ = "jobs"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False
    )
    paper_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="SET NULL"), nullable=True
    )
    job_type: Mapped[str] = mapped_column(String(20), nullable=False)  # ingest | analyze
    status: Mapped[str] = mapped_column(
        String(20), default="queued", server_default=text("'queued'"), nullable=False
    )
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, server_default=text("'{}'::json"), nullable=False
    )
    result: Mapped[dict[str, Any]] = mapped_column(
        JSON, default=dict, server_default=text("'{}'::json"), nullable=False
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    attempts: Mapped[int] = mapped_column(
        Integer, default=0, server_default=text("0"), nullable=False
    )
    max_attempts: Mapped[int] = mapped_column(
        Integer, default=3, server_default=text("3"), nullable=False
    )
    cancel_requested: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=text("false"), nullable=False
    )
    worker_id: Mapped[str | None] = mapped_column(String(100), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heartbeat_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    stages: Mapped[list[JobStage]] = relationship(
        "JobStage",
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="JobStage.started_at",
    )

    __table_args__ = (
        Index("ix_jobs_chat_type_created", "chat_id", "job_type", "created_at"),
        Index("ix_jobs_claimable", "status", "created_at"),
        Index(
            "ix_jobs_active_analyze_chat",
            "chat_id",
            unique=True,
            postgresql_where=text("job_type = 'analyze' AND status IN ('queued', 'running')"),
        ),
    )


class JobStage(Base):
    """Per-stage checkpoint + telemetry."""

    __tablename__ = "job_stages"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False
    )
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False
    )
    paper_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=True
    )
    stage_name: Mapped[str] = mapped_column(String(64), nullable=False)
    fingerprint: Mapped[str | None] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        String(20), default="running", server_default=text("'running'"), nullable=False
    )
    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(100), nullable=True)
    input_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    total_tokens: Mapped[int | None] = mapped_column(Integer, nullable=True)
    output_pointer: Mapped[str | None] = mapped_column(String(255), nullable=True)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)

    job: Mapped[Job] = relationship("Job", back_populates="stages")

    __table_args__ = (
        Index("ix_job_stages_chat_stage_status", "chat_id", "stage_name", "status"),
        Index("ix_job_stages_job_id", "job_id"),
    )


class EntityAlias(Base):
    """Inspectable, reversible entity canonicalization decisions."""

    __tablename__ = "entity_aliases"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False
    )
    entity_type: Mapped[str] = mapped_column(String(40), nullable=False)
    alias_name: Mapped[str] = mapped_column(String(255), nullable=False)
    canonical_name: Mapped[str] = mapped_column(String(255), nullable=False)
    confidence: Mapped[float] = mapped_column(
        Float, default=1.0, server_default=text("1.0"), nullable=False
    )
    method: Mapped[str] = mapped_column(
        String(40), default="exact_norm", server_default=text("'exact_norm'"), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, server_default=text("now()"), nullable=False
    )

    __table_args__ = (
        UniqueConstraint(
            "chat_id", "entity_type", "alias_name", name="uq_entity_alias_chat_type_alias"
        ),
        Index("ix_entity_aliases_chat_canonical", "chat_id", "canonical_name"),
    )
