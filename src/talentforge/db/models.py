"""Tables. Postgres holds the structured data, including contact details; Qdrant holds only
PII-masked resume chunks. LangGraph creates its own checkpoint tables (see db/checkpoints.py)."""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def new_id() -> str:
    return uuid.uuid4().hex


class Base(DeclarativeBase):
    pass


class Timestamps:
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class Candidate(Timestamps, Base):
    """A person in the talent pool. `id` matches the candidate_id on their Qdrant chunks."""

    __tablename__ = "candidates"

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    full_name: Mapped[str] = mapped_column(String(200))
    email: Mapped[str | None] = mapped_column(String(320))
    phone: Mapped[str | None] = mapped_column(String(40))
    city: Mapped[str | None] = mapped_column(String(100))
    title: Mapped[str] = mapped_column(String(200), default="")
    source_file: Mapped[str | None] = mapped_column(String(300))

    jobs: Mapped[list[JobCandidate]] = relationship(back_populates="candidate")


class Job(Timestamps, Base):
    """An open role. `scorecard` is the JD Analyst's output, edited by the recruiter."""

    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    title: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text)
    scorecard: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(String(20), default="draft")  # draft, active, closed
    warnings: Mapped[list[str] | None] = mapped_column(JSONB)  # from reading the description

    candidates: Mapped[list[JobCandidate]] = relationship(
        back_populates="job", cascade="all, delete-orphan"
    )


class JobCandidate(Timestamps, Base):
    """A candidate's place in one job's pipeline, with the discovery scores that put them there."""

    __tablename__ = "job_candidates"

    job_id: Mapped[str] = mapped_column(
        ForeignKey("jobs.id", ondelete="CASCADE"), primary_key=True
    )
    candidate_id: Mapped[str] = mapped_column(
        ForeignKey("candidates.id", ondelete="CASCADE"), primary_key=True
    )
    # discovered, shortlisted, screened, rejected, invited
    stage: Mapped[str] = mapped_column(String(20), default="discovered")
    rank: Mapped[int | None] = mapped_column(Integer)
    dense_rank: Mapped[int | None] = mapped_column(Integer)
    jev_fit: Mapped[float | None] = mapped_column(Float)
    jev_confidence: Mapped[float | None] = mapped_column(Float)
    blend_score: Mapped[float | None] = mapped_column(Float)
    score: Mapped[float | None] = mapped_column(Float)
    must_coverage: Mapped[float | None] = mapped_column(Float)
    years: Mapped[float | None] = mapped_column(Float)
    experience_match: Mapped[float | None] = mapped_column(Float)
    missing: Mapped[list[str] | None] = mapped_column(JSONB)  # must-haves Jev did not find

    job: Mapped[Job] = relationship(back_populates="candidates")
    candidate: Mapped[Candidate] = relationship(back_populates="jobs")

    __table_args__ = (Index("ix_job_candidates_job_stage", "job_id", "stage"),)


class ScreeningRun(Timestamps, Base):
    """One run of the screening graph. The graph's own state lives in LangGraph's checkpoint
    tables under `thread_id`; this row is what the UI lists and shows."""

    __tablename__ = "screening_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    thread_id: Mapped[str] = mapped_column(String(80), unique=True)
    # running, awaiting_approval, approved, failed
    status: Mapped[str] = mapped_column(String(24), default="running")
    candidate_ids: Mapped[list[str]] = mapped_column(JSONB)
    scorecard: Mapped[dict[str, Any]] = mapped_column(JSONB)
    board: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    problems: Mapped[list[str] | None] = mapped_column(JSONB)
    decision: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_screening_runs_job", "job_id"),)


class InterviewPlanRow(Timestamps, Base):
    """Interview questions for one approved candidate of one screening run (latest is shown)."""

    __tablename__ = "interview_plans"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    run_id: Mapped[str] = mapped_column(ForeignKey("screening_runs.id", ondelete="CASCADE"))
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"))
    model: Mapped[str] = mapped_column(String(120))
    plan: Mapped[dict[str, Any]] = mapped_column(JSONB)          # summary + questions
    problems: Mapped[list[str] | None] = mapped_column(JSONB)    # what the checks changed
    dropped: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    tool_calls: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    edited: Mapped[bool] = mapped_column(default=False)

    __table_args__ = (Index("ix_interview_plans_run_candidate", "run_id", "candidate_id"),)


class OutreachRun(Timestamps, Base):
    """One run of the outreach graph for approved candidates: drafts, then the second approval.
    The graph's own state lives in LangGraph's checkpoint tables under `thread_id`."""

    __tablename__ = "outreach_runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    screening_run_id: Mapped[str] = mapped_column(
        ForeignKey("screening_runs.id", ondelete="CASCADE")
    )
    thread_id: Mapped[str] = mapped_column(String(80), unique=True)
    # running, awaiting_approval, done, failed
    status: Mapped[str] = mapped_column(String(24), default="running")
    candidate_ids: Mapped[list[str]] = mapped_column(JSONB)
    minutes: Mapped[int] = mapped_column(Integer, default=45)
    board: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    free_slots: Mapped[list[str] | None] = mapped_column(JSONB)
    decision: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    results: Mapped[list[dict[str, Any]] | None] = mapped_column(JSONB)
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_outreach_runs_job", "job_id"),)


class SendRow(Timestamps, Base):
    """The sends ledger: one row per invite, keyed by an idempotency key, so a retry or a replay
    never emails the same person twice. It is also the interview calendar (start_at, end_at)."""

    __tablename__ = "sends"

    idempotency_key: Mapped[str] = mapped_column(String(160), primary_key=True)
    outreach_id: Mapped[str] = mapped_column(ForeignKey("outreach_runs.id", ondelete="CASCADE"))
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id", ondelete="CASCADE"))
    candidate_id: Mapped[str] = mapped_column(ForeignKey("candidates.id", ondelete="CASCADE"))
    recipient: Mapped[str] = mapped_column(String(320))
    start_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    end_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    # pending, dry_run, sent, failed
    status: Mapped[str] = mapped_column(String(16), default="pending")
    reference: Mapped[str | None] = mapped_column(String(300))
    error: Mapped[str | None] = mapped_column(Text)

    __table_args__ = (Index("ix_sends_job", "job_id"),)


class LlmUsage(Base):
    """One row per model operation: what ran, for which job, and what it cost."""

    __tablename__ = "llm_usage"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    job_id: Mapped[str | None] = mapped_column(ForeignKey("jobs.id", ondelete="SET NULL"))
    operation: Mapped[str] = mapped_column(String(40))  # jd_analyst, discovery, screening, ...
    model: Mapped[str] = mapped_column(String(120))
    calls: Mapped[int] = mapped_column(Integer, default=1)
    failures: Mapped[int] = mapped_column(Integer, default=0)
    input_tokens: Mapped[int] = mapped_column(Integer, default=0)
    output_tokens: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[Decimal] = mapped_column(Numeric(12, 6), default=Decimal("0"))
    latency_ms: Mapped[int | None] = mapped_column(Integer)

    __table_args__ = (Index("ix_llm_usage_job", "job_id"),)


class AuditEvent(Base):
    """One row per policy decision on an API action: who, what, on which job, allowed or not."""

    __tablename__ = "audit_events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    user_name: Mapped[str] = mapped_column(String(80))
    role: Mapped[str] = mapped_column(String(16))
    action: Mapped[str] = mapped_column(String(40))
    risk: Mapped[str] = mapped_column(String(16))
    outcome: Mapped[str] = mapped_column(String(16))  # allow or deny
    reason: Mapped[str | None] = mapped_column(Text)
    job_id: Mapped[str | None] = mapped_column(String(32))  # no FK: the log outlives deleted jobs
    target: Mapped[str] = mapped_column(String(300))  # method and path
    client: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict[str, Any] | None] = mapped_column(JSONB)  # redacted summary of the body

    __table_args__ = (Index("ix_audit_events_created", "created_at"),
                      Index("ix_audit_events_user", "user_name"))
