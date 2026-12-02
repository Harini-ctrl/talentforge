"""outreach_runs and the sends ledger.

Revision ID: 0005_outreach
Revises: 0004_interviews_and_warnings
Create Date: 2026-11-30
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0005_outreach"
down_revision: str | None = "0004_interviews_and_warnings"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def _stamps() -> list[sa.Column[sa.DateTime]]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "outreach_runs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("screening_run_id", sa.String(32),
                  sa.ForeignKey("screening_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("thread_id", sa.String(80), nullable=False, unique=True),
        sa.Column("status", sa.String(24), nullable=False, server_default="running"),
        sa.Column("candidate_ids", postgresql.JSONB(), nullable=False),
        sa.Column("minutes", sa.Integer(), nullable=False, server_default="45"),
        sa.Column("board", postgresql.JSONB()),
        sa.Column("free_slots", postgresql.JSONB()),
        sa.Column("decision", postgresql.JSONB()),
        sa.Column("results", postgresql.JSONB()),
        sa.Column("error", sa.Text()),
        *_stamps(),
    )
    op.create_index("ix_outreach_runs_job", "outreach_runs", ["job_id"])
    op.create_table(
        "sends",
        sa.Column("idempotency_key", sa.String(160), primary_key=True),
        sa.Column("outreach_id", sa.String(32),
                  sa.ForeignKey("outreach_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("candidate_id", sa.String(64),
                  sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("recipient", sa.String(320), nullable=False),
        sa.Column("start_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("end_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("status", sa.String(16), nullable=False, server_default="pending"),
        sa.Column("reference", sa.String(300)),
        sa.Column("error", sa.Text()),
        *_stamps(),
    )
    op.create_index("ix_sends_job", "sends", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_sends_job", table_name="sends")
    op.drop_table("sends")
    op.drop_index("ix_outreach_runs_job", table_name="outreach_runs")
    op.drop_table("outreach_runs")
