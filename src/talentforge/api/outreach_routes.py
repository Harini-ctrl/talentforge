"""HTTP routes for outreach runs: start, show, resume and the recruiter's second approval."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from talentforge.api.audit import authorize
from talentforge.api.schemas import (
    InviteDraftOut,
    OutreachDecisionRequest,
    OutreachRunOut,
    StartOutreachRequest,
)
from talentforge.db import Candidate, OutreachRun, ScreeningRun, get_sessionmaker
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.outreach import service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def db_session() -> Iterator[Session]:
    with get_sessionmaker()() as session:
        yield session


SessionDep = Annotated[Session, Depends(db_session)]


def run_out(session: Session, run: OutreachRun, dry_run: bool) -> OutreachRunOut:
    board = run.board or []
    ids = [row["candidate_id"] for row in board]
    names: dict[str, tuple[str, str | None]] = {}
    if ids:
        for c in session.scalars(select(Candidate).where(Candidate.id.in_(ids))):
            names[c.id] = (c.full_name, c.email)
    return OutreachRunOut(
        id=run.id, job_id=run.job_id, screening_run_id=run.screening_run_id, status=run.status,
        minutes=run.minutes, candidate_ids=list(run.candidate_ids), created_at=run.created_at,
        updated_at=run.updated_at, error=run.error, free_slots=list(run.free_slots or []),
        drafts=[InviteDraftOut(
            candidate_id=row["candidate_id"],
            full_name=names.get(row["candidate_id"], ("", None))[0],
            email=names.get(row["candidate_id"], ("", None))[1],
            subject=row["subject"], message=row["message"], footer=row["footer"],
            slot=row["slot"], source=row["source"], flags=list(row.get("flags", [])),
            fixed=list(row.get("fixed", [])), tone=(row.get("review") or {}).get("tone"),
        ) for row in board],
        decision=run.decision, results=list(run.results or []), dry_run=dry_run,
    )


def load(session: Session, run_id: str) -> OutreachRun:
    run = session.get(OutreachRun, run_id)
    if run is None:
        raise HTTPException(status_code=404, detail="Outreach run not found")
    return run


def guarded(action: Callable[[], None]) -> None:
    """Turn service errors into clear HTTP errors; never leak internals."""
    try:
        action()
    except service.OutreachError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:  # a rule inside the graph (already invited, no free time)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("outreach request failed")
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(
            status_code=503,
            detail="Outreach stopped before it finished. Its progress is saved; try Resume.",
        ) from exc


@router.post("/screenings/{screening_id}/outreach", response_model=OutreachRunOut,
             status_code=201,
             dependencies=[authorize("outreach.start")])
def start(screening_id: str, body: StartOutreachRequest, request: Request,
          session: SessionDep) -> OutreachRunOut:
    """Write invites for these approved candidates; returns when waiting for approval."""
    if session.get(ScreeningRun, screening_id) is None:
        raise HTTPException(status_code=404, detail="Screening run not found")
    holder: dict[str, str] = {}
    deps = request.app.state.outreach

    def go() -> None:
        holder["id"] = service.start_run(deps, screening_id, body.candidate_ids, body.minutes,
                                         deps.settings.jev_model)

    guarded(go)
    session.expire_all()
    return run_out(session, load(session, holder["id"]), deps.sender.dry_run)


@router.get("/screenings/{screening_id}/outreach", response_model=list[OutreachRunOut],
             dependencies=[authorize("outreach.read")])
def list_runs(screening_id: str, request: Request, session: SessionDep) -> list[OutreachRunOut]:
    runs = session.scalars(
        select(OutreachRun).where(OutreachRun.screening_run_id == screening_id)
        .order_by(OutreachRun.created_at.desc())).all()
    dry = request.app.state.outreach.sender.dry_run
    return [run_out(session, r, dry) for r in runs]


@router.get("/outreach/{run_id}", response_model=OutreachRunOut,
             dependencies=[authorize("outreach.read")])
def get_run(run_id: str, request: Request, session: SessionDep) -> OutreachRunOut:
    return run_out(session, load(session, run_id), request.app.state.outreach.sender.dry_run)


@router.post("/outreach/{run_id}/decision", response_model=OutreachRunOut,
             dependencies=[authorize("outreach.decide")])
def decision(run_id: str, body: OutreachDecisionRequest, request: Request,
             session: SessionDep) -> OutreachRunOut:
    """The second approval: resumes the paused graph, which then sends (a dry run for now)."""
    load(session, run_id)
    deps = request.app.state.outreach
    send = [item.model_dump() for item in body.send]
    guarded(lambda: service.decide(deps, run_id, send, body.note, deps.settings.jev_model))
    session.expire_all()
    return run_out(session, load(session, run_id), deps.sender.dry_run)


@router.post("/outreach/{run_id}/resume", response_model=OutreachRunOut,
             dependencies=[authorize("outreach.resume")])
def resume(run_id: str, request: Request, session: SessionDep) -> OutreachRunOut:
    """Continue a run that stopped before the approval pause."""
    load(session, run_id)
    deps = request.app.state.outreach
    guarded(lambda: service.resume_run(deps, run_id, deps.settings.jev_model))
    session.expire_all()
    return run_out(session, load(session, run_id), deps.sender.dry_run)
