"""Add entity_aliases table for reversible Phase 18 canonicalization decisions."""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

revision: str = "0002_entity_aliases"
down_revision: str | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "entity_aliases",
        sa.Column("id", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column(
            "chat_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("chats.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("entity_type", sa.String(40), nullable=False),
        sa.Column("alias_name", sa.String(255), nullable=False),
        sa.Column("canonical_name", sa.String(255), nullable=False),
        sa.Column("confidence", sa.Float(), nullable=False, server_default="1.0"),
        sa.Column("method", sa.String(40), nullable=False, server_default="exact_norm"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.UniqueConstraint(
            "chat_id", "entity_type", "alias_name", name="uq_entity_alias_chat_type_alias"
        ),
    )
    op.create_index(
        "ix_entity_aliases_chat_canonical", "entity_aliases", ["chat_id", "canonical_name"]
    )


def downgrade() -> None:
    op.drop_index("ix_entity_aliases_chat_canonical", table_name="entity_aliases")
    op.drop_table("entity_aliases")
