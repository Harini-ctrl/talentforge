"""Jobs: create from a job description, search, and save when the recruiter says so.

Every model call is written to the llm_usage ledger, so a job's total cost can be shown.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from decimal import Decimal

from langchain_core.retrievers import BaseRetriever
from qdrant_client import QdrantClient
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from talentforge import progress
from talentforge.agents.jd_analyst import JDAnalyst, Scorecard, unclear_reason
from talentforge.config import get_settings
from talentforge.db.models import Candidate, Job, JobCandidate, LlmUsage
from talentforge.retrieval.ranking import Decider, RankingResult, rank_candidates

logger = logging.getLogger(__name__)


class JobNotFound(LookupError):
    pass


@dataclass(frozen=True)
class JobSummary:
    job: Job
    candidates: int
    cost_usd: float


def get_job(session: Session, job_id: str) -> Job:
    job = session.get(Job, job_id)
    if job is None:
        raise JobNotFound(job_id)
    return job


def job_cost(session: Session, job_id: str) -> float:
    """Everything the models cost for this job so far."""
    total = session.scalar(
        select(func.coalesce(func.sum(LlmUsage.cost_usd), 0)).where(LlmUsage.job_id == job_id)
    )
    return float(total or 0)


def list_jobs(session: Session) -> list[JobSummary]:
    """All jobs, newest first, with candidate counts and cost."""
    counts = dict(
        session.execute(
            select(JobCandidate.job_id, func.count()).group_by(JobCandidate.job_id)
        ).all()
    )
    costs = dict(
        session.execute(
            select(LlmUsage.job_id, func.sum(LlmUsage.cost_usd)).group_by(LlmUsage.job_id)
        ).all()
    )
    jobs = session.scalars(select(Job).order_by(Job.created_at.desc())).all()
    return [
        JobSummary(job, int(counts.get(job.id, 0)), float(costs.get(job.id) or 0)) for job in jobs
    ]


def create_job(
    session: Session, analyst: JDAnalyst, description: str, title: str | None = None
) -> Job:
    """Run the JD Analyst and save the job with its scorecard and the usage row."""
    analysis = analyst.analyse(description)
    card = analysis.scorecard
    job = Job(
        title=(title or card.role_title).strip()[:200],
        description=description.strip(),
        scorecard=card.model_dump(),
        status="active",
        warnings=list(analysis.warnings),
    )
    session.add(job)
    session.flush()
    check = analysis.injection_check
    if check is not None and not check.cached:
        session.add(
            LlmUsage(
                job_id=job.id,
                operation="jd_injection_check",
                model=get_settings().jev_model,
                calls=1,
                failures=0 if check.answers is not None else 1,
                input_tokens=check.input_tokens,
                output_tokens=0,
                cost_usd=Decimal(str(round(check.cost_usd, 6))),
                latency_ms=round(check.latency_ms),
            )
        )
    for u in analysis.usage:
        session.add(
            LlmUsage(
                job_id=job.id,
                operation="jd_analyst",
                model=u.model,
                calls=1,
                failures=0,
                input_tokens=u.input_tokens,
                output_tokens=u.output_tokens,
                cost_usd=Decimal(str(round(u.cost_usd, 6))),
                latency_ms=round(analysis.latency_ms),
            )
        )
    logger.info("job %s created: %s", job.id, job.title)
    return job


def search_for_job(
    session: Session,
    retriever: BaseRetriever,
    client: QdrantClient,
    decider: Decider,
    job_id: str,
    card: Scorecard,
    limit: int = 20,
) -> RankingResult:
    """Rank candidates for this scorecard (which may be an unsaved edit). Stores no results.

    Only the cost is recorded, because the model calls were made whether or not the recruiter
    keeps the results. Refuses to search when the scorecard is too thin to mean anything.
    """
    job = get_job(session, job_id)
    reason = unclear_reason(card)
    if reason:
        raise ValueError(reason)
    progress.emit(job_id, "search", "dense", "Dense search in Qdrant, then one Jev check per top "
                  "candidate (must-haves, skill fit); experience is worked out in code")
    result = rank_candidates(card, retriever, client, decider, limit=limit)
    progress.emit(job_id, "search", "done",
                  f"Ranked {len(result.candidates)} candidates with {result.jev_calls} Jev calls "
                  f"(${result.jev_cost_usd:.4f})", "done")
    session.add(
        LlmUsage(
            job_id=job.id,
            operation="discovery",
            model=get_settings().jev_model,
            calls=result.jev_calls,
            failures=result.jev_failures,
            input_tokens=result.jev_input_tokens,
            output_tokens=0,
            cost_usd=Decimal(str(round(result.jev_cost_usd, 6))),
            latency_ms=round(result.elapsed_ms),
        )
    )
    return result


def save_job(
    session: Session, job_id: str, card: Scorecard, result: RankingResult | None = None
) -> Job:
    """The recruiter's Save: the scorecard, and the candidates from a search if one is given.

    Candidates already moved on (shortlisted, rejected, ...) keep their stage; 'discovered' rows
    that are not in the saved search are removed.
    """
    job = get_job(session, job_id)
    job.scorecard = card.model_dump()
    if card.role_title.strip():
        job.title = card.role_title.strip()[:200]
    if result is None:
        return job

    found_ids = [c.candidate_id for c in result.candidates]
    known = set(session.scalars(select(Candidate.id).where(Candidate.id.in_(found_ids))).all())
    missing_ids = [cid for cid in found_ids if cid not in known]
    if missing_ids:
        logger.warning("%d search results are not in the candidates table: %s",
                       len(missing_ids), missing_ids[:5])
    rows = [
        {
            "job_id": job.id,
            "candidate_id": c.candidate_id,
            "stage": "discovered",
            "rank": c.rank,
            "dense_rank": c.dense_rank,
            "jev_fit": c.jev_fit,
            "jev_confidence": None,
            "blend_score": None,
            "score": c.score,
            "must_coverage": c.must_coverage,
            "years": c.years,
            "experience_match": c.experience_match,
            "missing": [m.name for m in c.must_checks if m.met is False],
        }
        for c in result.candidates
        if c.candidate_id in known
    ]
    session.execute(
        delete(JobCandidate).where(
            JobCandidate.job_id == job.id,
            JobCandidate.stage == "discovered",
            JobCandidate.candidate_id.notin_([r["candidate_id"] for r in rows] or [""]),
        )
    )
    if rows:
        stmt = insert(JobCandidate).values(rows)
        updated = ("rank", "dense_rank", "jev_fit", "jev_confidence", "blend_score", "score",
                   "must_coverage", "years", "experience_match", "missing")
        session.execute(
            stmt.on_conflict_do_update(
                index_elements=[JobCandidate.job_id, JobCandidate.candidate_id],
                set_={k: stmt.excluded[k] for k in updated} | {"updated_at": func.now()},
            )
        )
    logger.info("job %s saved with %d candidates", job.id, len(rows))
    return job


def job_pipeline(session: Session, job_id: str) -> list[tuple[JobCandidate, Candidate]]:
    """The job's stored candidates in rank order, with their details."""
    return [
        (jc, cand)
        for jc, cand in session.execute(
            select(JobCandidate, Candidate)
            .join(Candidate, Candidate.id == JobCandidate.candidate_id)
            .where(JobCandidate.job_id == job_id)
            .order_by(JobCandidate.rank.asc().nulls_last())
        ).all()
    ]
