"""Initial schema: candidates, jobs, job_candidates, llm_usage.

Revision ID: 0001_initial
Revises:
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def timestamps() -> list[sa.Column[object]]:
    return [
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
    ]


def upgrade() -> None:
    op.create_table(
        "candidates",
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("full_name", sa.String(200), nullable=False),
        sa.Column("email", sa.String(320)),
        sa.Column("phone", sa.String(40)),
        sa.Column("city", sa.String(100)),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("source_file", sa.String(300)),
        *timestamps(),
    )
    op.create_table(
        "jobs",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("title", sa.String(200), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("scorecard", postgresql.JSONB()),
        sa.Column("status", sa.String(20), nullable=False),
        *timestamps(),
    )
    op.create_table(
        "job_candidates",
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="CASCADE"),
                  primary_key=True),
        sa.Column("candidate_id", sa.String(64),
                  sa.ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True),
        sa.Column("stage", sa.String(20), nullable=False),
        sa.Column("rank", sa.Integer()),
        sa.Column("dense_rank", sa.Integer()),
        sa.Column("jev_fit", sa.Float()),
        sa.Column("jev_confidence", sa.Float()),
        sa.Column("blend_score", sa.Float()),
        *timestamps(),
    )
    op.create_index("ix_job_candidates_job_stage", "job_candidates", ["job_id", "stage"])
    op.create_table(
        "llm_usage",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(),
                  nullable=False),
        sa.Column("job_id", sa.String(32), sa.ForeignKey("jobs.id", ondelete="SET NULL")),
        sa.Column("operation", sa.String(40), nullable=False),
        sa.Column("model", sa.String(120), nullable=False),
        sa.Column("calls", sa.Integer(), nullable=False),
        sa.Column("failures", sa.Integer(), nullable=False),
        sa.Column("input_tokens", sa.Integer(), nullable=False),
        sa.Column("output_tokens", sa.Integer(), nullable=False),
        sa.Column("cost_usd", sa.Numeric(12, 6), nullable=False),
        sa.Column("latency_ms", sa.Integer()),
    )
    op.create_index("ix_llm_usage_job", "llm_usage", ["job_id"])


def downgrade() -> None:
    op.drop_index("ix_llm_usage_job", table_name="llm_usage")
    op.drop_table("llm_usage")
    op.drop_index("ix_job_candidates_job_stage", table_name="job_candidates")
    op.drop_table("job_candidates")
    op.drop_table("jobs")
    op.drop_table("candidates")
