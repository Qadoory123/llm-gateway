"""Exact cache entries and semantic shadow decisions.

Revision ID: 0003
Revises: 0002
"""
import sqlalchemy as sa
from alembic import op

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "cache_entries",
        sa.Column("key_hash", sa.String(64), primary_key=True),
        sa.Column("scope", sa.String(80), nullable=False),
        sa.Column("alias", sa.String(80), nullable=False),
        sa.Column("policy_version", sa.Integer(), nullable=False),
        sa.Column("context_hash", sa.String(64), nullable=False),
        sa.Column("embedding_json", sa.Text(), nullable=True),
        sa.Column("embedder", sa.String(80), nullable=False),
        sa.Column("response_json", sa.Text(), nullable=False),
        sa.Column("served_provider", sa.String(80), nullable=False),
        sa.Column("served_model", sa.String(120), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=False),
        sa.Column("completion_tokens", sa.Integer(), nullable=False),
        sa.Column("hits", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_cache_entries_scope", "cache_entries", ["scope"])
    op.create_index("ix_cache_entries_alias", "cache_entries", ["alias"])
    op.create_table(
        "semantic_shadow",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("scope", sa.String(80), nullable=False),
        sa.Column("alias", sa.String(80), nullable=False),
        sa.Column("similarity", sa.Float(), nullable=False),
        sa.Column("threshold", sa.Float(), nullable=False),
        sa.Column("would_hit", sa.Boolean(), nullable=False),
        sa.Column("embedder", sa.String(80), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_semantic_shadow_scope", "semantic_shadow", ["scope"])
    op.create_index("ix_semantic_shadow_alias", "semantic_shadow", ["alias"])


def downgrade() -> None:
    op.drop_index("ix_semantic_shadow_alias", table_name="semantic_shadow")
    op.drop_index("ix_semantic_shadow_scope", table_name="semantic_shadow")
    op.drop_table("semantic_shadow")
    op.drop_index("ix_cache_entries_alias", table_name="cache_entries")
    op.drop_index("ix_cache_entries_scope", table_name="cache_entries")
    op.drop_table("cache_entries")
