"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from talentforge.agents.interviewer import InterviewPlan
from talentforge.agents.jd_analyst import Scorecard


class DiscoverRequest(BaseModel):
    """A search for candidates."""

    query: str = Field(min_length=3, max_length=2000, description="The role or job requirements")
    limit: int = Field(default=10, ge=1, le=50, description="How many candidates to return")


class EvidenceOut(BaseModel):
    """A masked resume passage that Jev judged."""

    chunk_id: str
    section: str
    job: str
    text: str


class CandidateOut(BaseModel):
    """One candidate in the final order.

    `dense_rank` is the position before Jev; `jev_fit` is Jev's expected fit from 0 to 4, or None
    when the candidate was not rescored or the call failed.
    """

    candidate_id: str
    title: str
    rank: int
    dense_rank: int
    jev_fit: float | None
    jev_confidence: float | None
    blend_score: float | None
    evidence: list[EvidenceOut]


class DiscoverResponse(BaseModel):
    """The ranked candidates and what the search used."""

    query: str
    candidates: list[CandidateOut]
    jev_calls: int
    jev_failures: int
    jev_input_tokens: int
    jev_cost_usd: float
    elapsed_ms: float


class CreateJobRequest(BaseModel):
    """A new job from a pasted job description."""

    description: str = Field(min_length=30, max_length=20000)
    title: str | None = Field(default=None, max_length=200)


class SearchRequest(BaseModel):
    """A search with the scorecard as it is on screen (it may not be saved)."""

    scorecard: Scorecard
    limit: int = Field(default=20, ge=1, le=50)


class SaveRequest(BaseModel):
    """Save the scorecard, and the results of one search if `search_id` is given."""

    scorecard: Scorecard
    search_id: str | None = Field(default=None, max_length=64)


class JobCandidateOut(BaseModel):
    """A stored candidate in a job's pipeline."""

    candidate_id: str
    full_name: str
    title: str
    city: str | None
    stage: str
    rank: int | None
    dense_rank: int | None
    score: float | None
    jev_fit: float | None
    must_coverage: float | None
    years: float | None
    experience_note: str
    missing: list[str]


class MustCheckOut(BaseModel):
    name: str
    weight: int
    probability: float | None
    met: bool | None


class ScoredCandidateOut(BaseModel):
    """One candidate from a scorecard search, with everything the score was built from."""

    candidate_id: str
    full_name: str = ""  # from Postgres; the search itself only sees masked text
    city: str | None = None
    title: str
    rank: int
    dense_rank: int
    score: float
    must_coverage: float | None
    must_checks: list[MustCheckOut]
    jev_fit: float | None
    years: float | None
    years_source: str
    experience_match: float
    experience_note: str
    evidence: list[EvidenceOut]


class RankingOut(BaseModel):
    query: str
    candidates: list[ScoredCandidateOut]
    no_strong_match: bool
    jev_calls: int
    jev_failures: int
    jev_input_tokens: int
    jev_cost_usd: float
    elapsed_ms: float


class JobSummaryOut(BaseModel):
    id: str
    title: str
    status: str
    created_at: datetime
    candidates: int
    cost_usd: float


class JobDetail(BaseModel):
    id: str
    title: str
    status: str
    description: str
    scorecard: Scorecard | None
    search_query: str | None
    cost_usd: float
    created_at: datetime
    no_strong_match: bool
    warnings: list[str]
    candidates: list[JobCandidateOut]


class SearchResponse(BaseModel):
    search_id: str
    search: RankingOut


class StartScreeningRequest(BaseModel):
    candidate_ids: list[str] = Field(min_length=1, max_length=10)


class DecisionRequest(BaseModel):
    approved: list[str] = Field(default_factory=list, max_length=10)
    rejected: list[str] = Field(default_factory=list, max_length=10)
    note: str = Field(default="", max_length=500)


class PassageOut(BaseModel):
    chunk_id: str
    section: str
    text: str


class RequirementResultOut(BaseModel):
    """One requirement for one candidate: the route, Jev's answers and the cited passages."""

    name: str
    weight: int
    must_have: bool
    status: str  # scored, needs_review, no_evidence
    reason: str
    score: float | None
    sufficient: float | None
    confidence: float | None
    cited_chunk_ids: list[str]
    passages: list[PassageOut]
    review: Literal["improved", "unchanged"] | None = None  # the Reviewer agent's recheck
    review_query: str | None = None
    review_why: str | None = None


class BoardRowOut(BaseModel):
    candidate_id: str
    full_name: str
    title: str
    rank: int
    years: float | None
    experience_note: str
    requirement_score: float
    experience_match: float
    final: float
    missing_must_haves: list[str]
    needs_review: list[str]
    strengths: list[str]
    requirements: list[RequirementResultOut]


class ScreeningRunOut(BaseModel):
    id: str
    job_id: str
    status: str  # running, awaiting_approval, approved, failed
    candidate_ids: list[str]
    created_at: datetime
    updated_at: datetime
    problems: list[str]
    decision: dict[str, Any] | None
    error: str | None
    board: list[BoardRowOut]


class ScreeningRunSummary(BaseModel):
    id: str
    status: str
    created_at: datetime
    candidates: int


class PlanInterviewRequest(BaseModel):
    candidate_id: str = Field(min_length=1, max_length=64)


class InterviewPlanOut(BaseModel):
    id: str
    run_id: str
    candidate_id: str
    full_name: str
    model: str
    edited: bool
    created_at: datetime
    updated_at: datetime
    plan: InterviewPlan
    problems: list[str]
    dropped: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]


class StartOutreachRequest(BaseModel):
    candidate_ids: list[str] = Field(min_length=1, max_length=10)
    minutes: int = 45


class InviteEdit(BaseModel):
    """The recruiter's choice for one candidate. Empty fields keep the draft."""

    candidate_id: str = Field(min_length=1, max_length=64)
    subject: str = Field(default="", max_length=150)
    message: str = Field(default="", max_length=3000)
    slot: str = Field(default="", max_length=40)


class OutreachDecisionRequest(BaseModel):
    send: list[InviteEdit] = Field(default_factory=list, max_length=10)
    note: str = Field(default="", max_length=500)


class InviteDraftOut(BaseModel):
    candidate_id: str
    full_name: str
    email: str | None
    subject: str
    message: str
    footer: str
    slot: str
    source: str
    flags: list[str]
    fixed: list[str]
    tone: float | None


class OutreachRunOut(BaseModel):
    id: str
    job_id: str
    screening_run_id: str
    status: str  # running, awaiting_approval, done, failed
    minutes: int
    candidate_ids: list[str]
    created_at: datetime
    updated_at: datetime
    error: str | None
    free_slots: list[str]
    drafts: list[InviteDraftOut]
    decision: dict[str, Any] | None
    results: list[dict[str, Any]]
    dry_run: bool


class HealthResponse(BaseModel):
    """Service status and what is indexed."""

    status: str
    collection: str
    chunks: int
    candidates: int | None
    jev_model: str
    rescore_top: int


class LoginRequest(BaseModel):
    """A username and password from the sign-in page."""

    username: str = Field(min_length=1, max_length=80)
    password: str = Field(min_length=1, max_length=256)


class LoginResponse(BaseModel):
    """A session token for the signed-in person; send it as "Authorization: Bearer <token>"."""

    token: str
    user: str
    role: str
    expires_at: int
