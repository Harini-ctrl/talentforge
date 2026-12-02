"""jobs.warnings (from reading the description) and interview_plans.

Revision ID: 0004_interviews_and_warnings
Revises: 0003_screening_runs
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004_interviews_and_warnings"
down_revision: str | None = "0003_screening_runs"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("jobs", sa.Column("warnings", postgresql.JSONB()))
    op.create_table(
        "interview_plans",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  nullable=False),
        sa.Column("run_id", sa.String(32),
                  sa.ForeignKey("screening_runs.id", ondelete="CASCADE"), nullable=False),
        sa.Column("candidate_id", sa.String(64),
                  sa.ForeignKey("candidates.id", ondelete="CASCADE"), nullable=False),
        sa.Column("model", sa.String(120), nullable=False),
        sa.Column("plan", postgresql.JSONB(), nullable=False),
        sa.Column("problems", postgresql.JSONB()),
        sa.Column("dropped", postgresql.JSONB()),
        sa.Column("tool_calls", postgresql.JSONB()),
        sa.Column("edited", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
    )
    op.create_index("ix_interview_plans_run_candidate", "interview_plans",
                    ["run_id", "candidate_id"])


def downgrade() -> None:
    op.drop_index("ix_interview_plans_run_candidate", table_name="interview_plans")
    op.drop_table("interview_plans")
    op.drop_column("jobs", "warnings")
