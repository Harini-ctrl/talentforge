"""HTTP routes for interview plans."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from talentforge import interviews
from talentforge.agents.interviewer import InterviewPlan
from talentforge.api.audit import authorize
from talentforge.api.schemas import InterviewPlanOut, PlanInterviewRequest
from talentforge.db import Candidate, InterviewPlanRow, get_sessionmaker
from talentforge.errors import CREDITS_MESSAGE, is_credits_error

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")


def db_session() -> Iterator[Session]:
    """One session per request: commit on success, roll back on any error."""
    with get_sessionmaker().begin() as session:
        yield session


SessionDep = Annotated[Session, Depends(db_session)]


def plan_out(session: Session, row: InterviewPlanRow) -> InterviewPlanOut:
    person = session.get(Candidate, row.candidate_id)
    return InterviewPlanOut(
        id=row.id, run_id=row.run_id, candidate_id=row.candidate_id,
        full_name=person.full_name if person else "", model=row.model, edited=row.edited,
        created_at=row.created_at, updated_at=row.updated_at,
        plan=InterviewPlan.model_validate(row.plan), problems=list(row.problems or []),
        dropped=list(row.dropped or []), tool_calls=list(row.tool_calls or []),
    )


@router.post("/screenings/{run_id}/interviews", response_model=InterviewPlanOut, status_code=201,
             dependencies=[authorize("interview.create")])
def create(
    run_id: str, body: PlanInterviewRequest, request: Request, session: SessionDep
) -> InterviewPlanOut:
    """Write interview questions for one approved candidate (about 30 seconds)."""
    try:
        row = interviews.create_plan(session, request.app.state.interviewer, run_id,
                                     body.candidate_id)
    except interviews.InterviewError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("interview plan failed for %s in run %s", body.candidate_id, run_id)
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(
            status_code=503, detail="Could not write the interview plan. Please try again."
        ) from exc
    session.refresh(row)
    return plan_out(session, row)


@router.get("/screenings/{run_id}/interviews", response_model=list[InterviewPlanOut],
             dependencies=[authorize("interview.read")])
def list_plans(run_id: str, session: SessionDep) -> list[InterviewPlanOut]:
    return [plan_out(session, row) for row in interviews.latest_plans(session, run_id)]


@router.put("/interviews/{plan_id}", response_model=InterviewPlanOut,
             dependencies=[authorize("interview.save")])
def save(plan_id: str, plan: InterviewPlan, session: SessionDep) -> InterviewPlanOut:
    """Save the recruiter's edits to the questions."""
    try:
        row = interviews.save_edits(session, plan_id, plan)
    except interviews.InterviewError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    session.refresh(row)
    return plan_out(session, row)
