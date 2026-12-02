"""Ranking v2 columns on job_candidates: final score, must-have coverage, years, experience match.

Revision ID: 0002_ranking_v2
Revises: 0001_initial
Create Date: 2026-11-29
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002_ranking_v2"
down_revision: str | None = "0001_initial"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

COLUMNS = ("score", "must_coverage", "years", "experience_match")


def upgrade() -> None:
    for name in COLUMNS:
        op.add_column("job_candidates", sa.Column(name, sa.Float()))
    op.add_column("job_candidates", sa.Column("missing", postgresql.JSONB()))


def downgrade() -> None:
    op.drop_column("job_candidates", "missing")
    for name in reversed(COLUMNS):
        op.drop_column("job_candidates", name)
