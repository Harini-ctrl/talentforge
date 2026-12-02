"""Interview plans for approved candidates: generate, store, edit.

Only candidates approved in an approved screening run can get a plan (the MCP server checks the
same thing again on every tool call). Each plan's cost goes to the llm_usage ledger.
"""

from __future__ import annotations

import logging
from decimal import Decimal
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from talentforge import progress
from talentforge.agents.interviewer import Interviewer, InterviewPlan, run_coroutine
from talentforge.db.models import InterviewPlanRow, LlmUsage, ScreeningRun

logger = logging.getLogger(__name__)


class InterviewError(ValueError):
    """A request that cannot be carried out (run not approved, candidate not approved, ...)."""


def _approved_row(
    session: Session, run_id: str, candidate_id: str
) -> tuple[ScreeningRun, dict[str, Any]]:
    run = session.get(ScreeningRun, run_id)
    if run is None:
        raise InterviewError("Screening run not found.")
    if run.status != "approved":
        raise InterviewError("Approve the shortlist before planning interviews.")
    if candidate_id not in (run.decision or {}).get("approved", []):
        raise InterviewError("Only approved candidates get interview plans.")
    row = next((r for r in run.board or [] if r["candidate_id"] == candidate_id), None)
    if row is None:
        raise InterviewError("No screening result for that candidate.")
    return run, row


def create_plan(
    session: Session, interviewer: Interviewer, run_id: str, candidate_id: str
) -> InterviewPlanRow:
    """Run the Interview agent and store its plan. The session is committed by the caller."""
    run, row = _approved_row(session, run_id, candidate_id)
    role = str(run.scorecard.get("role_title", ""))
    job_id = run.job_id

    def on_event(node: str, text: str) -> None:
        progress.emit(job_id, "interview", node, text)

    try:
        result = run_coroutine(interviewer.plan(run_id, candidate_id, role, row, on_event))
    except Exception as exc:
        progress.emit(job_id, "interview", "error",
                      f"Interview agent stopped: {type(exc).__name__}", "error")
        raise
    progress.emit(job_id, "interview", "done",
                  f"Interview plan ready: {len(result.checked.plan.questions)} questions, "
                  f"{len(result.tool_calls)} tool calls, ${result.cost_usd:.4f}", "done")
    checked = result.checked
    plan = InterviewPlanRow(
        job_id=run.job_id,
        run_id=run_id,
        candidate_id=candidate_id,
        model=result.model,
        plan=checked.plan.model_dump(),
        problems=checked.problems + [f"{a['model']} failed first: {a['error']}"
                                     for a in result.attempts],
        dropped=checked.dropped,
        tool_calls=result.tool_calls + [{"tool": b["tool"], "topic": f"blocked: {b['reason']}"}
                                        for b in result.blocked],
    )
    session.add(plan)
    session.add(LlmUsage(
        job_id=run.job_id,
        operation="interview",
        model=result.model,
        calls=result.llm_calls,
        failures=len(result.attempts),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        cost_usd=Decimal(str(round(result.cost_usd, 6))),
        latency_ms=round(result.seconds * 1000),
    ))
    session.flush()
    return plan


def latest_plans(session: Session, run_id: str) -> list[InterviewPlanRow]:
    """The newest plan for each candidate of the run."""
    rows = session.scalars(
        select(InterviewPlanRow).where(InterviewPlanRow.run_id == run_id)
        .order_by(InterviewPlanRow.created_at.desc())
    ).all()
    newest: dict[str, InterviewPlanRow] = {}
    for row in rows:
        newest.setdefault(row.candidate_id, row)
    return list(newest.values())


def save_edits(session: Session, plan_id: str, plan: InterviewPlan) -> InterviewPlanRow:
    """The recruiter's edits replace the questions; the plan is marked as edited."""
    row = session.get(InterviewPlanRow, plan_id)
    if row is None:
        raise InterviewError("Interview plan not found.")
    row.plan = plan.model_dump()
    row.edited = True
    session.flush()
    return row
