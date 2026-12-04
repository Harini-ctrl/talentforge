"""HTTP routes for jobs: create from a JD, search (unsaved), save when the recruiter chooses."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from talentforge import jobs, progress
from talentforge.agents.jd_analyst import Scorecard, scorecard_warnings, search_query
from talentforge.api.audit import authorize
from talentforge.api.schemas import (
    CreateJobRequest,
    JobCandidateOut,
    JobDetail,
    JobSummaryOut,
    RankingOut,
    SaveRequest,
    SearchRequest,
    SearchResponse,
)
from talentforge.config import get_settings
from talentforge.db import Candidate, Job, get_sessionmaker
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.retrieval.experience import range_note
from talentforge.retrieval.ranking import RankingResult

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/jobs")


def db_session() -> Iterator[Session]:
    """One session per request: commit on success, roll back on any error."""
    with get_sessionmaker().begin() as session:
        yield session


SessionDep = Annotated[Session, Depends(db_session)]


def detail(session: Session, job: Job) -> JobDetail:
    card = Scorecard.model_validate(job.scorecard) if job.scorecard else None
    low = card.min_years if card else None
    high = card.max_years if card else None
    pipeline = jobs.job_pipeline(session, job.id)
    top = pipeline[0][0].score if pipeline else None
    return JobDetail(
        id=job.id,
        title=job.title,
        status=job.status,
        description=job.description,
        scorecard=card,
        search_query=search_query(card) if card else None,
        cost_usd=jobs.job_cost(session, job.id),
        created_at=job.created_at,
        no_strong_match=top is not None and top < get_settings().abstain_below,
        warnings=list(job.warnings or []) + (scorecard_warnings(card) if card else []),
        candidates=[
            JobCandidateOut(
                candidate_id=jc.candidate_id,
                full_name=c.full_name,
                title=c.title,
                city=c.city,
                stage=jc.stage,
                rank=jc.rank,
                dense_rank=jc.dense_rank,
                score=jc.score,
                jev_fit=jc.jev_fit,
                must_coverage=jc.must_coverage,
                years=jc.years,
                experience_note=range_note(jc.years, low, high),
                missing=list(jc.missing or []),
            )
            for jc, c in pipeline
        ],
    )


def found(session: Session, job_id: str) -> Job:
    try:
        return jobs.get_job(session, job_id)
    except jobs.JobNotFound:
        raise HTTPException(status_code=404, detail="Job not found") from None


@router.get("", response_model=list[JobSummaryOut],
             dependencies=[authorize("job.read")])
def list_jobs(session: SessionDep) -> list[JobSummaryOut]:
    return [
        JobSummaryOut(id=s.job.id, title=s.job.title, status=s.job.status,
                      created_at=s.job.created_at, candidates=s.candidates, cost_usd=s.cost_usd)
        for s in jobs.list_jobs(session)
    ]


@router.post("", response_model=JobDetail, status_code=201,
             dependencies=[authorize("job.create")])
def create_job(
    body: CreateJobRequest, request: Request, session: SessionDep
) -> JobDetail:
    """Run the JD Analyst on the description and save the job."""
    try:
        job = jobs.create_job(session, request.app.state.jd_analyst, body.description, body.title)
    except Exception as exc:
        logger.exception("JD Analyst failed")
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(
            status_code=503, detail="Could not read the job description. Please try again."
        ) from exc
    session.flush()
    session.refresh(job)
    return detail(session, job)


@router.get("/{job_id}", response_model=JobDetail,
             dependencies=[authorize("job.read")])
def get_job(job_id: str, session: SessionDep) -> JobDetail:
    return detail(session, found(session, job_id))


@router.get("/{job_id}/activity", dependencies=[authorize("job.activity", record=False)])
def activity(job_id: str, since: int = 0) -> dict[str, Any]:
    """What the agents are doing for this job right now (the UI polls this while a step runs)."""
    return {"events": progress.events(job_id, since), "latest": progress.latest_seq()}


def ranking_out(result: RankingResult, session: Session | None = None) -> RankingOut:
    """The ranking for the UI, with each person's name and city added from Postgres (the
    ranking itself ran on PII-masked text, so it has no names)."""
    data = asdict(result)
    ids = [c.candidate_id for c in result.candidates]
    people: dict[str, tuple[str, str | None]] = {}
    if session is not None and ids:
        people = {cid: (name, city) for cid, name, city in session.execute(
            select(Candidate.id, Candidate.full_name, Candidate.city)
            .where(Candidate.id.in_(ids))).all()}
    for cand, scored in zip(data["candidates"], result.candidates, strict=True):
        for check, original in zip(cand["must_checks"], scored.must_checks, strict=True):
            check["met"] = original.met
        cand["full_name"], cand["city"] = people.get(scored.candidate_id, ("", None))
    return RankingOut.model_validate(data)


@router.post("/{job_id}/search", response_model=SearchResponse,
             dependencies=[authorize("job.search")])
def search(
    job_id: str, body: SearchRequest, request: Request, session: SessionDep
) -> SearchResponse:
    """Search with the scorecard on screen (saved or not). Nothing is stored except the cost."""
    found(session, job_id)
    state = request.app.state
    try:
        result = jobs.search_for_job(
            session, state.dense_retriever, state.client, state.jev, job_id, body.scorecard,
            limit=body.limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("search failed for job %s", job_id)
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(status_code=503, detail="Search failed. Please try again.") from exc
    search_id = state.search_cache.put(job_id, body.scorecard, result)
    return SearchResponse(search_id=search_id, search=ranking_out(result, session))


@router.post("/{job_id}/save", response_model=JobDetail,
             dependencies=[authorize("job.save")])
def save(job_id: str, body: SaveRequest, request: Request, session: SessionDep) -> JobDetail:
    """The recruiter's Save: the scorecard, plus the results of one search if a search_id is given.

    The search must be the one made with this exact scorecard, so saved results always match the
    saved scorecard.
    """
    found(session, job_id)
    result = None
    if body.search_id is not None:
        cached = request.app.state.search_cache.get(body.search_id, job_id)
        if cached is None:
            raise HTTPException(
                status_code=409, detail="These results have expired. Search again, then save."
            )
        if cached.scorecard != body.scorecard:
            raise HTTPException(
                status_code=409,
                detail="The scorecard changed after this search. Search again, or save the "
                "scorecard only.",
            )
        result = cached.result
    job = jobs.save_job(session, job_id, body.scorecard, result)
    session.flush()
    session.refresh(job)
    return detail(session, job)
