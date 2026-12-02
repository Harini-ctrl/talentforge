"""screening_runs: one row per run of the screening graph.

Revision ID: 0003_screening_runs
Revises: 0002_ranking_v2
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003_screening_runs"
down_revision: str | None = "0002_ranking_v2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "screening_runs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("thread_id", sa.String(80), nullable=False, unique=True),
        sa.Column("status", sa.String(24), nullable=False),
        sa.Column("candidate_ids", postgresql.JSONB(), nullable=False),
        sa.Column("scorecard", postgresql.JSONB(), nullable=False),
        sa.Column("board", postgresql.JSONB()),
        sa.Column("problems", postgresql.JSONB()),
        sa.Column("decision", postgresql.JSONB()),
        sa.Column("error", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
    )
    op.create_index("ix_screening_runs_job", "screening_runs", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_screening_runs_job", table_name="screening_runs")
    op.drop_table("screening_runs")
