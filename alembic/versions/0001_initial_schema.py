"""PaperLoom clean initial schema (SQLAlchemy 2.0 Mapped[], single source of truth)."""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column("email", sa.String(length=255), nullable=False),
        sa.Column("username", sa.String(length=100), nullable=False),
        sa.Column("hashed_password", sa.String(length=255), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("email"),
        sa.UniqueConstraint("username"),
    )
    op.create_index("ix_users_email", "users", ["email"], unique=True)

    op.create_table(
        "chats",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "user_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("users.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "title", sa.String(length=255), server_default=sa.text("'New Chat'"), nullable=False
        ),
        sa.Column(
            "llm_id", sa.String(length=100), server_default=sa.text("'qwen3.5:4b'"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_chat_user_updated", "chats", ["user_id", "updated_at"], unique=False)

    op.create_table(
        "messages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("role", sa.String(length=20), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=True),
        sa.Column("source", sa.String(length=20), nullable=True),
        sa.Column("query_type", sa.String(length=32), nullable=True),
        sa.Column("sources", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_message_chat_created", "messages", ["chat_id", "created_at"], unique=False)

    op.create_table(
        "paper_analyses",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("filename", sa.String(length=255), nullable=False),
        sa.Column("file_hash", sa.String(length=64), nullable=False),
        sa.Column("file_size_bytes", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("parser_used", sa.String(length=32), nullable=True),
        sa.Column("paper_year", sa.Integer(), nullable=True),
        sa.Column(
            "analysis_status",
            sa.String(length=20),
            server_default=sa.text("'pending'"),
            nullable=False,
        ),
        sa.Column("failed_stages", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("entities", sa.JSON(), server_default=sa.text("'{}'::json"), nullable=False),
        sa.Column("summaries", sa.JSON(), server_default=sa.text("'{}'::json"), nullable=False),
        sa.Column("refined_summary", sa.Text(), nullable=True),
        sa.Column("quality_score", sa.Float(), nullable=True),
        sa.Column(
            "critic_validated", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column(
            "missing_entities", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False
        ),
        sa.Column("faithfulness_score", sa.Float(), nullable=True),
        sa.Column("hallucination_score", sa.Float(), nullable=True),
        sa.Column(
            "hallucinated_sentences",
            sa.JSON(),
            server_default=sa.text("'[]'::json"),
            nullable=False,
        ),
        sa.Column(
            "summary_sentence_support",
            sa.JSON(),
            server_default=sa.text("'[]'::json"),
            nullable=False,
        ),
        sa.Column("missing_edges", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("research_gaps", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column(
            "future_directions", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False
        ),
        sa.Column("novelty_score", sa.Float(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("chat_id", "file_hash", name="uq_paper_chat_hash"),
    )
    op.create_index("ix_paper_chat_status", "paper_analyses", ["chat_id", "analysis_status"])

    op.create_table(
        "paper_tables",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("page", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("caption", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("rows", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("markdown", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_paper_table_paper_chat", "paper_tables", ["paper_id", "chat_id"])

    op.create_table(
        "paper_figures",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("page", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("caption", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("image_path", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("width", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("height", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("ocr_text", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_paper_figure_paper_chat", "paper_figures", ["paper_id", "chat_id"])

    op.create_table(
        "paper_references",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("raw_text", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("title", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("authors", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("year", sa.Integer(), nullable=True),
        sa.Column("doi", sa.String(length=255), nullable=True),
        sa.Column("arxiv_id", sa.String(length=64), nullable=True),
        sa.Column(
            "linked_paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_paper_ref_paper_chat", "paper_references", ["paper_id", "chat_id"])

    op.create_table(
        "knowledge_triples",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("subject", sa.String(length=255), nullable=False),
        sa.Column("relation", sa.String(length=100), nullable=False),
        sa.Column("object", sa.String(length=255), nullable=False),
        sa.Column("confidence", sa.Float(), server_default=sa.text("1.0"), nullable=False),
        sa.Column("faithfulness_score", sa.Float(), nullable=True),
        sa.Column("is_supported", sa.Boolean(), nullable=True),
        sa.Column("verified_override", sa.Boolean(), nullable=True),
        sa.Column("rejected_reason", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )
    op.create_index("ix_triple_paper_supported", "knowledge_triples", ["paper_id", "is_supported"])
    op.create_index("ix_triple_chat", "knowledge_triples", ["chat_id"])

    op.create_table(
        "paper_comparisons",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column(
            "comparison_table", sa.JSON(), server_default=sa.text("'{}'::json"), nullable=False
        ),
        sa.Column("ranking", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("evolution_trends", sa.Text(), nullable=True),
        sa.Column("positioning", sa.Text(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )

    op.create_table(
        "literature_reviews",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("themes", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("review_text", sa.Text(), nullable=True),
        sa.Column("research_gaps_summary", sa.Text(), nullable=True),
        sa.Column("future_directions", sa.Text(), nullable=True),
        sa.Column(
            "cross_paper_gaps", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False
        ),
        sa.Column("cross_paper_novelty", sa.Float(), nullable=True),
        sa.Column("field_insight", sa.Text(), nullable=True),
        sa.Column("overall_quality", sa.Float(), nullable=True),
        sa.Column("bibliography", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
    )

    op.create_table(
        "graph_snapshots",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("paper_year", sa.Integer(), nullable=True),
        sa.Column("paper_label", sa.String(length=255), nullable=True),
        sa.Column("snapshot_order", sa.Integer(), nullable=False),
        sa.Column("node_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("edge_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("gap_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("node_delta", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("edge_delta", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("gap_delta", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("gaps_closed", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("gaps_opened", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("closure_rate", sa.Float(), server_default=sa.text("0.0"), nullable=False),
        sa.Column("velocity", sa.Float(), server_default=sa.text("0.0"), nullable=False),
        sa.Column("gap_keys", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column("gaps_detail", sa.JSON(), server_default=sa.text("'[]'::json"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint("chat_id", "paper_id", name="uq_snapshot_chat_paper"),
    )
    op.create_index("ix_snapshot_chat_order", "graph_snapshots", ["chat_id", "snapshot_order"])

    op.create_table(
        "jobs",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="SET NULL"),
            nullable=True,
        ),
        sa.Column("job_type", sa.String(length=20), nullable=False),
        sa.Column(
            "status", sa.String(length=20), server_default=sa.text("'queued'"), nullable=False
        ),
        sa.Column("payload", sa.JSON(), server_default=sa.text("'{}'::json"), nullable=False),
        sa.Column("result", sa.JSON(), server_default=sa.text("'{}'::json"), nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default=sa.text("3"), nullable=False),
        sa.Column(
            "cancel_requested", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column("worker_id", sa.String(length=100), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("heartbeat_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_jobs_chat_type_created", "jobs", ["chat_id", "job_type", "created_at"])
    op.create_index("ix_jobs_claimable", "jobs", ["status", "created_at"])
    op.create_index(
        "ix_jobs_active_analyze_chat",
        "jobs",
        ["chat_id"],
        unique=True,
        postgresql_where=sa.text("job_type = 'analyze' AND status IN ('queued', 'running')"),
    )

    op.create_table(
        "job_stages",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "job_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("jobs.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "paper_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("paper_analyses.id", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("stage_name", sa.String(length=64), nullable=False),
        sa.Column("fingerprint", sa.String(length=64), nullable=True),
        sa.Column(
            "status", sa.String(length=20), server_default=sa.text("'running'"), nullable=False
        ),
        sa.Column(
            "started_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("duration_ms", sa.Integer(), nullable=True),
        sa.Column("model_name", sa.String(length=100), nullable=True),
        sa.Column("input_tokens", sa.Integer(), nullable=True),
        sa.Column("output_tokens", sa.Integer(), nullable=True),
        sa.Column("total_tokens", sa.Integer(), nullable=True),
        sa.Column("output_pointer", sa.String(length=255), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
    )
    op.create_index(
        "ix_job_stages_chat_stage_status", "job_stages", ["chat_id", "stage_name", "status"]
    )
    op.create_index("ix_job_stages_job_id", "job_stages", ["job_id"])

    op.create_table(
        "entity_aliases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True, nullable=False),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("entity_type", sa.String(length=40), nullable=False),
        sa.Column("alias_name", sa.String(length=255), nullable=False),
        sa.Column("canonical_name", sa.String(length=255), nullable=False),
        sa.Column("confidence", sa.Float(), server_default=sa.text("1.0"), nullable=False),
        sa.Column(
            "method", sa.String(length=40), server_default=sa.text("'exact_norm'"), nullable=False
        ),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.UniqueConstraint(
            "chat_id", "entity_type", "alias_name", name="uq_entity_alias_chat_type_alias"
        ),
    )
    op.create_index(
        "ix_entity_aliases_chat_canonical", "entity_aliases", ["chat_id", "canonical_name"]
    )


def downgrade() -> None:
    op.drop_table("entity_aliases")
    op.drop_table("job_stages")
    op.drop_table("jobs")
    op.drop_table("graph_snapshots")
    op.drop_table("literature_reviews")
    op.drop_table("paper_comparisons")
    op.drop_table("knowledge_triples")
    op.drop_table("paper_references")
    op.drop_table("paper_figures")
    op.drop_table("paper_tables")
    op.drop_table("paper_analyses")
    op.drop_table("messages")
    op.drop_table("chats")
    op.drop_table("users")
