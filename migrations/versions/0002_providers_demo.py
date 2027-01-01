"""Billing mode, attempt detail and demo budget tables.

Revision ID: 0002
Revises: 0001
"""
import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("requests", sa.Column(
        "billing_mode", sa.String(20), nullable=False,
        server_default="tenant"))
    op.add_column("provider_attempts", sa.Column(
        "status_code", sa.Integer(), nullable=True))
    op.add_column("provider_attempts", sa.Column(
        "latency_ms", sa.Integer(), nullable=True))
    op.add_column("provider_attempts", sa.Column(
        "ttft_ms", sa.Integer(), nullable=True))
    op.create_table(
        "demo_usage",
        sa.Column("day", sa.String(10), primary_key=True),
        sa.Column("provider", sa.String(80), primary_key=True),
        sa.Column("requests", sa.Integer(), nullable=False),
    )
    op.create_table(
        "demo_visitors",
        sa.Column("day", sa.String(10), primary_key=True),
        sa.Column("visitor_hash", sa.String(64), primary_key=True),
        sa.Column("requests", sa.Integer(), nullable=False),
    )
    op.create_table(
        "gateway_settings",
        sa.Column("key", sa.String(80), primary_key=True),
        sa.Column("value", sa.String(200), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("gateway_settings")
    op.drop_table("demo_visitors")
    op.drop_table("demo_usage")
    op.drop_column("provider_attempts", "ttft_ms")
    op.drop_column("provider_attempts", "latency_ms")
    op.drop_column("provider_attempts", "status_code")
    op.drop_column("requests", "billing_mode")
