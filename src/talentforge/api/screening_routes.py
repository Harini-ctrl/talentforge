"""HTTP routes for screening runs: start, show, resume and the recruiter's approval."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from talentforge.api.audit import authorize
from talentforge.api.schemas import (
    BoardRowOut,
    DecisionRequest,
    ScreeningRunOut,
    ScreeningRunSummary,
    StartScreeningRequest,
)
from talentforge.db import Candidate, Job, ScreeningRun, get_sessionmaker
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.screening import service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def db_session() -> Iterator[Session]:
    with get_sessionmaker()() as session:
        yield session


SessionDep = Annotated[Session, Depends(db_session)]


def run_out(session: Session, run: ScreeningRun) -> ScreeningRunOut:
    board: list[dict[str, Any]] = run.board or []
    ids = [row["candidate_id"] for row in board]
    names = dict(session.execute(
        select(Candidate.id, Candidate.full_name).where(Candidate.id.in_(ids))
    ).all()) if ids else {}
    return ScreeningRunOut(
        id=run.id,
        job_id=run.job_id,
        status=run.status,
        candidate_ids=list(run.candidate_ids),
        created_at=run.created_at,
        updated_at=run.updated_at,
        problems=list(run.problems or []),
        decision=run.decision,
        error=run.error,
        board=[BoardRowOut.model_validate(row | {"full_name": names.get(row["candidate_id"], "")})
               for row in board],
    )


def load(session: Session, run_id: str) -> ScreeningRun:
    run = session.get(ScreeningRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Screening run not found")
    return run


def guarded(action: Any) -> None:
    """Turn service errors into clear HTTP errors; never leak internals."""
    try:
        action()
    except service.ScreeningError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("screening request failed")
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(
            status_code=503,
            detail="Screening stopped before it finished. Its progress is saved; try Resume.",
        ) from exc


@router.post("/jobs/{job_id}/screenings", response_model=ScreeningRunOut, status_code=201,
             dependencies=[authorize("screening.start")])
def start(
    job_id: str, body: StartScreeningRequest, request: Request, session: SessionDep
) -> ScreeningRunOut:
    """Screen these saved candidates; returns when the run is waiting for approval."""
    if session.get(Job, job_id) is None:
        raise HTTPException(status_code=404, detail="Job not found")
    holder: dict[str, str] = {}

    def go() -> None:
        holder["id"] = service.start_run(request.app.state.screening, job_id, body.candidate_ids)

    guarded(go)
    session.expire_all()
    return run_out(session, load(session, holder["id"]))


@router.get("/jobs/{job_id}/screenings", response_model=list[ScreeningRunSummary],
             dependencies=[authorize("screening.read")])
def list_runs(job_id: str, session: SessionDep) -> list[ScreeningRunSummary]:
    runs = session.scalars(
        select(ScreeningRun).where(ScreeningRun.job_id == job_id)
        .order_by(ScreeningRun.created_at.desc())
    ).all()
    return [ScreeningRunSummary(id=r.id, status=r.status, created_at=r.created_at,
                                candidates=len(r.candidate_ids)) for r in runs]


@router.get("/screenings/{run_id}", response_model=ScreeningRunOut,
             dependencies=[authorize("screening.read")])
def get_run(run_id: str, session: SessionDep) -> ScreeningRunOut:
    return run_out(session, load(session, run_id))


@router.post("/screenings/{run_id}/decision", response_model=ScreeningRunOut,
             dependencies=[authorize("screening.decide")])
def decision(
    run_id: str, body: DecisionRequest, request: Request, session: SessionDep
) -> ScreeningRunOut:
    """The recruiter's approval: resumes the paused graph, which then finishes."""
    load(session, run_id)
    guarded(lambda: service.decide(request.app.state.screening, run_id, body.approved,
                                   body.rejected, body.note))
    session.expire_all()
    return run_out(session, load(session, run_id))


@router.post("/screenings/{run_id}/resume", response_model=ScreeningRunOut,
             dependencies=[authorize("screening.resume")])
def resume(run_id: str, request: Request, session: SessionDep) -> ScreeningRunOut:
    """Continue a run that stopped early, from its last saved step."""
    load(session, run_id)
    guarded(lambda: service.resume_run(request.app.state.screening, run_id))
    session.expire_all()
    return run_out(session, load(session, run_id))
