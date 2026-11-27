"""Job and candidate endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from talentforge.db.models import CandidateRow, JobRow
from talentforge.db.session import get_session
from talentforge.domain.schemas import (
    CandidateCreate,
    CandidateRead,
    JobCreate,
    JobRead,
)

router = APIRouter(prefix="/jobs", tags=["jobs"])

SessionDep = Annotated[Session, Depends(get_session)]


def _get_job_or_404(session: Session, job_id: str) -> JobRow:
    job = session.get(JobRow, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found")
    return job


@router.post("", response_model=JobRead, status_code=status.HTTP_201_CREATED)
def create_job(payload: JobCreate, session: SessionDep) -> JobRow:
    job = JobRow(
        title=payload.title,
        description=payload.description,
        scorecard=payload.scorecard.model_dump(mode="json"),
    )
    session.add(job)
    session.commit()
    return job


@router.get("", response_model=list[JobRead])
def list_jobs(session: SessionDep) -> list[JobRow]:
    return list(session.scalars(select(JobRow).order_by(JobRow.created_at.desc())))


@router.get("/{job_id}", response_model=JobRead)
def get_job(job_id: str, session: SessionDep) -> JobRow:
    return _get_job_or_404(session, job_id)


@router.post(
    "/{job_id}/candidates",
    response_model=CandidateRead,
    status_code=status.HTTP_201_CREATED,
)
def add_candidate(job_id: str, payload: CandidateCreate, session: SessionDep) -> CandidateRow:
    _get_job_or_404(session, job_id)
    candidate = CandidateRow(
        job_id=job_id,
        name=payload.name,
        email=str(payload.email) if payload.email else None,
        phone=payload.phone,
        github_username=payload.github_username,
        resume_text=payload.resume_text,
    )
    session.add(candidate)
    session.commit()
    return candidate


@router.get("/{job_id}/candidates", response_model=list[CandidateRead])
def list_candidates(job_id: str, session: SessionDep) -> list[CandidateRow]:
    _get_job_or_404(session, job_id)
    stmt = (
        select(CandidateRow)
        .where(CandidateRow.job_id == job_id)
        .order_by(CandidateRow.created_at)
    )
    return list(session.scalars(stmt))
