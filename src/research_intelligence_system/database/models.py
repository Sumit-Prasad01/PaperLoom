"""Consolidated SQLAlchemy 2.0 schema (single source of truth, zero duplicate indexes)."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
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
from sqlalchemy.orm import DeclarativeBase, relationship


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    email = Column(String(255), unique=True, nullable=False, index=True)
    username = Column(String(100), unique=True, nullable=False)
    hashed_password = Column(String(255), nullable=False)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    chats = relationship("Chat", back_populates="user", cascade="all, delete-orphan")


class Chat(Base):
    __tablename__ = "chats"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    title = Column(String(255), default="New Chat", nullable=False)
    llm_id = Column(String(100), default="qwen3.5:4b", nullable=False)
    allow_search = Column(Boolean, default=False, nullable=False)
    is_deleted = Column(Boolean, default=False, nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    user = relationship("User", back_populates="chats")
    messages = relationship(
        "Message",
        back_populates="chat",
        cascade="all, delete-orphan",
        order_by="Message.created_at",
    )

    __table_args__ = (Index("ix_chat_user_deleted", "user_id", "is_deleted"),)


class Message(Base):
    __tablename__ = "messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(20), nullable=False)
    content = Column(Text, nullable=False)
    confidence = Column(Float, nullable=True)
    source = Column(String(20), nullable=True)
    sources = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    chat = relationship("Chat", back_populates="messages")

    __table_args__ = (Index("ix_message_chat_created", "chat_id", "created_at"),)


class PaperAnalysis(Base):
    __tablename__ = "paper_analyses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    filename = Column(String(255), nullable=False)
    file_hash = Column(String(64), nullable=True)  # SHA-256 hex digest
    paper_year = Column(Integer, nullable=True)
    analysis_status = Column(String(20), default="pending", nullable=False)
    error_message = Column(Text, nullable=True)
    entities = Column(JSON, default=dict)
    summaries = Column(JSON, default=dict)
    refined_summary = Column(Text, nullable=True)
    quality_score = Column(Float, nullable=True)
    critic_validated = Column(Boolean, default=False)
    missing_entities = Column(JSON, default=list)
    faithfulness_score = Column(Float, nullable=True)
    hallucination_score = Column(Float, nullable=True)
    hallucinated_sentences = Column(JSON, default=list)
    summary_sentence_support = Column(JSON, default=list)
    triples = Column(JSON, default=list)
    missing_edges = Column(JSON, default=list)
    research_gaps = Column(JSON, default=list)
    future_directions = Column(JSON, default=list)
    novelty_score = Column(Float, nullable=True)
    references_raw = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)

    __table_args__ = (
        Index("ix_paper_chat_status", "chat_id", "analysis_status"),
        UniqueConstraint("chat_id", "file_hash", name="uq_paper_chat_hash"),
    )


class PaperTable(Base):
    __tablename__ = "paper_tables"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    page = Column(Integer, nullable=False, default=0)
    caption = Column(Text, default="", nullable=False)
    rows = Column(JSON, default=list, nullable=False)
    markdown = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_paper_table_paper_chat", "paper_id", "chat_id"),)


class PaperFigure(Base):
    __tablename__ = "paper_figures"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    page = Column(Integer, nullable=False, default=0)
    caption = Column(Text, default="", nullable=False)
    image_path = Column(Text, default="", nullable=False)
    width = Column(Integer, nullable=False, default=0)
    height = Column(Integer, nullable=False, default=0)
    ocr_text = Column(Text, default="", nullable=False)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_paper_figure_paper_chat", "paper_id", "chat_id"),)


class PaperReference(Base):
    __tablename__ = "paper_references"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    raw_text = Column(Text, nullable=False, default="")
    title = Column(Text, nullable=False, default="")
    authors = Column(JSON, default=list, nullable=False)
    year = Column(Integer, nullable=True)
    doi = Column(String(255), nullable=True)
    arxiv_id = Column(String(64), nullable=True)
    linked_paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="SET NULL"), nullable=True
    )
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (Index("ix_paper_ref_paper_chat", "paper_id", "chat_id"),)


class KnowledgeTriple(Base):
    __tablename__ = "knowledge_triples"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    subject = Column(String(255), nullable=False)
    relation = Column(String(100), nullable=False)
    object = Column(String(255), nullable=False)
    confidence = Column(Float, default=1.0, nullable=False)
    faithfulness_score = Column(Float, nullable=True)
    is_supported = Column(Boolean, nullable=True)
    rejected_reason = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        Index("ix_triple_paper_supported", "paper_id", "is_supported"),
        Index("ix_triple_chat", "chat_id"),
    )


class PaperComparison(Base):
    __tablename__ = "paper_comparisons"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(
        UUID(as_uuid=True),
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    comparison_table = Column(JSON, default=dict)
    ranking = Column(JSON, default=list)
    evolution_trends = Column(Text, nullable=True)
    positioning = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)


class LiteratureReview(Base):
    __tablename__ = "literature_reviews"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(
        UUID(as_uuid=True),
        ForeignKey("chats.id", ondelete="CASCADE"),
        nullable=False,
        unique=True,
    )
    themes = Column(JSON, default=list)
    review_text = Column(Text, nullable=True)
    research_gaps_summary = Column(Text, nullable=True)
    future_directions = Column(Text, nullable=True)
    cross_paper_gaps = Column(JSON, default=list)
    cross_paper_novelty = Column(Float, nullable=True)
    field_insight = Column(Text, nullable=True)
    overall_quality = Column(Float, nullable=True)
    bibliography = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False)


class GraphSnapshot(Base):
    __tablename__ = "graph_snapshots"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=False
    )
    paper_year = Column(Integer, nullable=True)
    paper_label = Column(String(255), nullable=True)
    snapshot_order = Column(Integer, nullable=False)
    node_count = Column(Integer, default=0, nullable=False)
    edge_count = Column(Integer, default=0, nullable=False)
    gap_count = Column(Integer, default=0, nullable=False)
    node_delta = Column(Integer, default=0, nullable=False)
    edge_delta = Column(Integer, default=0, nullable=False)
    gap_delta = Column(Integer, default=0, nullable=False)
    gaps_closed = Column(Integer, default=0, nullable=False)
    gaps_opened = Column(Integer, default=0, nullable=False)
    closure_rate = Column(Float, default=0.0, nullable=False)
    velocity = Column(Float, default=0.0, nullable=False)
    gap_keys = Column(JSON, default=list)
    gaps_detail = Column(JSON, default=list)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint("chat_id", "paper_id", name="uq_snapshot_chat_paper"),
        Index("ix_snapshot_chat_order", "chat_id", "snapshot_order"),
    )


class Job(Base):
    """Single durable source of truth for ingest & analyze jobs (replaces dual analysis_runs)."""

    __tablename__ = "jobs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="SET NULL"), nullable=True
    )
    job_type = Column(String(20), nullable=False)  # ingest | analyze
    status = Column(String(20), nullable=False, default="queued")
    payload = Column(JSON, default=dict)
    result = Column(JSON, default=dict)
    error = Column(Text, nullable=True)
    attempts = Column(Integer, nullable=False, default=0)
    max_attempts = Column(Integer, nullable=False, default=3)
    cancel_requested = Column(Boolean, nullable=False, default=False)
    worker_id = Column(String(100), nullable=True)
    duration_ms = Column(Integer, nullable=True)
    heartbeat_at = Column(DateTime(timezone=True), nullable=True)
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    started_at = Column(DateTime(timezone=True), nullable=True)
    finished_at = Column(DateTime(timezone=True), nullable=True)

    stages = relationship(
        "JobStage",
        back_populates="job",
        cascade="all, delete-orphan",
        order_by="JobStage.started_at",
    )

    __table_args__ = (
        Index("ix_jobs_chat_type_created", "chat_id", "job_type", "created_at"),
        Index(
            "ix_jobs_active_analyze_chat",
            "chat_id",
            unique=True,
            postgresql_where=text("job_type = 'analyze' AND status IN ('queued', 'running')"),
        ),
    )


class JobStage(Base):
    """Per-stage checkpoint + telemetry (consolidates former AnalysisStageRun)."""

    __tablename__ = "job_stages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    job_id = Column(UUID(as_uuid=True), ForeignKey("jobs.id", ondelete="CASCADE"), nullable=False)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    paper_id = Column(
        UUID(as_uuid=True), ForeignKey("paper_analyses.id", ondelete="CASCADE"), nullable=True
    )
    stage_name = Column(String(64), nullable=False)
    fingerprint = Column(String(64), nullable=True)  # sha256(paper_ids + model + prompt_version)
    status = Column(String(20), nullable=False, default="running")
    started_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)
    finished_at = Column(DateTime(timezone=True), nullable=True)
    duration_ms = Column(Integer, nullable=True)
    model_name = Column(String(100), nullable=True)
    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    total_tokens = Column(Integer, nullable=True)
    output_pointer = Column(String(255), nullable=True)
    error = Column(Text, nullable=True)

    job = relationship("Job", back_populates="stages")

    __table_args__ = (
        Index("ix_job_stages_chat_stage_status", "chat_id", "stage_name", "status"),
        Index("ix_job_stages_job_id", "job_id"),
    )


class EntityAlias(Base):
    """Inspectable, reversible entity canonicalization decisions (Phase 18)."""

    __tablename__ = "entity_aliases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    chat_id = Column(UUID(as_uuid=True), ForeignKey("chats.id", ondelete="CASCADE"), nullable=False)
    entity_type = Column(String(40), nullable=False)
    alias_name = Column(String(255), nullable=False)
    canonical_name = Column(String(255), nullable=False)
    confidence = Column(Float, nullable=False, default=1.0)
    method = Column(String(40), nullable=False, default="exact_norm")
    created_at = Column(DateTime(timezone=True), default=_utcnow, nullable=False)

    __table_args__ = (
        UniqueConstraint(
            "chat_id", "entity_type", "alias_name", name="uq_entity_alias_chat_type_alias"
        ),
        Index("ix_entity_aliases_chat_canonical", "chat_id", "canonical_name"),
    )
