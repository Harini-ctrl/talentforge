"""Start, resume and decide screening runs.

The run row is committed before the graph starts, so a crash mid-run leaves a 'running' row whose
LangGraph thread can be resumed from its last checkpoint. The graph runs outside any database
transaction; each step's state is saved by the Postgres checkpointer.
"""

from __future__ import annotations

import logging
import uuid
from decimal import Decimal
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from sqlalchemy import select

from talentforge import progress
from talentforge.agents.jd_analyst import Scorecard
from talentforge.db.checkpoints import checkpointer
from talentforge.db.models import Candidate, Job, JobCandidate, LlmUsage, ScreeningRun
from talentforge.db.session import get_sessionmaker
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.observability import merge, observe
from talentforge.screening.graph import ScreeningDeps, build_graph

logger = logging.getLogger(__name__)

MAX_SHORTLIST = 10
APPROVAL_NODE = "approval"


class ScreeningError(ValueError):
    """A request that cannot be carried out (wrong state, unknown candidates, ...)."""


def _config(run: ScreeningRun) -> RunnableConfig:
    return {"configurable": {"thread_id": run.thread_id}}


def _record_usage(run_id: str, model: str, board: list[dict[str, Any]],
                  review_usage: list[dict[str, Any]] | None = None,
                  prices: dict[str, tuple[float, float]] | None = None) -> None:
    reqs = [r for row in board for r in row.get("requirements", [])]
    called = [r for r in reqs if r.get("jev_called")]
    with get_sessionmaker().begin() as session:
        run = session.get(ScreeningRun, run_id)
        if run is None:
            return
        for u in review_usage or []:  # the Reviewer agent's model call
            price_in, price_out = (prices or {}).get(u["model"], (0.0, 0.0))
            cost = u["input_tokens"] * price_in / 1e6 + u["output_tokens"] * price_out / 1e6
            session.add(LlmUsage(
                job_id=run.job_id, operation="screening_review", model=u["model"],
                input_tokens=u["input_tokens"], output_tokens=u["output_tokens"],
                cost_usd=Decimal(str(round(cost, 6)))))
        session.add(LlmUsage(
            job_id=run.job_id,
            operation="screening",
            model=model,
            calls=sum(int(r.get("jev_calls") or 1) for r in called),
            failures=sum(
                1 for r in called if r.get("score") is None and r.get("sufficient") is None
            ),
            input_tokens=sum(int(r.get("input_tokens") or 0) for r in called),
            output_tokens=0,
            cost_usd=Decimal(str(round(sum(float(r.get("cost_usd") or 0) for r in called), 6))),
        ))


def _trace_input(graph_input: Any) -> dict[str, Any]:
    """What this run was asked to do, for the trace (not the raw LangGraph input)."""
    if graph_input is None:
        return {"action": "resume from the last checkpoint"}
    if isinstance(graph_input, Command):
        d = graph_input.resume if isinstance(graph_input.resume, dict) else {}
        return {"action": "recruiter decision", "approved": d.get("approved", []),
                "rejected": d.get("rejected", []), "note": d.get("note", "")}
    card = graph_input.get("scorecard") or {}
    return {"action": "screen candidates", "role": card.get("role_title"),
            "candidates": graph_input.get("candidate_ids", []),
            "requirements": [r.get("name") for r in card.get("requirements", [])]}


def _trace_output(state: Any) -> dict[str, Any]:
    """The ranked result or the decision, for the trace (not the whole graph state)."""
    values = state.values
    if APPROVAL_NODE in state.next:
        return {"status": "paused: waiting for the recruiter's approval",
                "ranking": [{"rank": b.get("rank"), "candidate": b.get("candidate_id"),
                             "score": b.get("final"),
                             "missing_must_haves": b.get("missing_must_haves", []),
                             "needs_review": b.get("needs_review", []),
                             "strengths": b.get("strengths", [])}
                            for b in values.get("board") or []],
                "validation_problems": values.get("problems") or []}
    if not state.next and values.get("decision") is not None:
        d = values["decision"]
        return {"status": "finished: shortlist saved", "approved": d.get("approved", []),
                "rejected": d.get("rejected", [])}
    return {"status": "stopped before the approval step", "next": list(state.next)}


def _drive(deps: ScreeningDeps, run_id: str, graph_input: Any) -> None:
    """Run the graph until it pauses or ends, then copy the result onto the run row."""
    with get_sessionmaker()() as session:
        run = session.get(ScreeningRun, run_id)
        if run is None:
            raise ScreeningError("Screening run not found.")
        config = _config(run)
        was_waiting = run.status == "awaiting_approval"
        job_id = run.job_id
    try:
        with checkpointer() as saver:
            graph = build_graph(deps, saver)
            names = candidate_names(job_id)
            with observe("Screening", input=_trace_input(graph_input), session_id=job_id,
                         tags=["screening"], kind="agent") as obs:
                run_config = merge(config, {**obs.config, "run_name": "screening graph"})
                progress.emit(job_id, "screening", "start", "Screening graph started"
                              if graph_input is not None
                              else "Resuming the screening graph from its last checkpoint")
                for update in graph.stream(graph_input, run_config, stream_mode="updates"):
                    for node, text, kind in progress.describe_update("screening", update, names):
                        progress.emit(job_id, "screening", node, text, kind)
                state = graph.get_state(config)
                obs.output = _trace_output(state)
    except Exception as exc:
        logger.exception("screening run %s failed", run_id)
        progress.emit(job_id, "screening", "error", "Screening stopped: "
                      + (CREDITS_MESSAGE if is_credits_error(exc) else type(exc).__name__)
                      + ". Progress is saved; Resume continues from the last step.", "error")
        with get_sessionmaker().begin() as session:
            failed = session.get(ScreeningRun, run_id)
            if failed is not None:
                failed.status = "failed"
                failed.error = (CREDITS_MESSAGE if is_credits_error(exc)
                                else f"{type(exc).__name__}: {str(exc)[:300]}")
        raise
    values = state.values
    with get_sessionmaker().begin() as session:
        run = session.get(ScreeningRun, run_id)
        if run is None:
            return
        run.board = values.get("board")
        run.problems = values.get("problems") or []
        run.error = None
        if APPROVAL_NODE in state.next:
            run.status = "awaiting_approval"
        elif not state.next and values.get("decision") is not None:
            run.status = "approved"
            run.decision = values["decision"]
            _apply_decision(session, run.job_id, values["decision"])
        else:
            run.status = "running"
    if APPROVAL_NODE not in state.next and not state.next and values.get("decision") is not None:
        d = values["decision"]
        progress.emit(job_id, "screening", "done", f"Shortlist saved: {len(d.get('approved', []))} "
                      f"approved, {len(d.get('rejected', []))} rejected", "done")
    if run.status == "awaiting_approval" and not was_waiting and values.get("board"):
        _record_usage(run_id, deps.settings.jev_model, values["board"],
                      values.get("review_usage"), deps.settings.model_prices)


def candidate_names(job_id: str) -> dict[str, str]:
    """Candidate id -> name for the job's saved candidates (for progress messages only)."""
    with get_sessionmaker()() as session:
        return dict(session.execute(
            select(Candidate.id, Candidate.full_name)
            .join(JobCandidate, JobCandidate.candidate_id == Candidate.id)
            .where(JobCandidate.job_id == job_id)
        ).all())


def _apply_decision(session: Any, job_id: str, decision: dict[str, Any]) -> None:
    """Approved -> 'shortlisted', rejected -> 'rejected' in the job's pipeline."""
    for stage, ids in (("shortlisted", decision.get("approved", [])),
                       ("rejected", decision.get("rejected", []))):
        if not ids:
            continue
        for row in session.scalars(
            select(JobCandidate).where(
                JobCandidate.job_id == job_id, JobCandidate.candidate_id.in_(ids)
            )
        ):
            row.stage = stage


def start_run(deps: ScreeningDeps, job_id: str, candidate_ids: list[str]) -> str:
    """Create a run for the job's saved candidates and drive it to the approval pause."""
    ids = list(dict.fromkeys(candidate_ids))
    if not 1 <= len(ids) <= MAX_SHORTLIST:
        raise ScreeningError(f"Pick between 1 and {MAX_SHORTLIST} candidates to screen.")
    with get_sessionmaker().begin() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise ScreeningError("Job not found.")
        if not job.scorecard:
            raise ScreeningError("This job has no scorecard.")
        saved = set(session.scalars(
            select(JobCandidate.candidate_id).where(JobCandidate.job_id == job_id)
        ).all())
        unknown = [c for c in ids if c not in saved]
        if unknown:  # only the job's own saved candidates can be screened
            raise ScreeningError("Only candidates saved for this job can be screened. "
                                 "Save the search first.")
        card = Scorecard.model_validate(job.scorecard)
        run = ScreeningRun(job_id=job_id, thread_id=f"screen-{uuid.uuid4().hex}", status="running",
                           candidate_ids=ids, scorecard=card.model_dump())
        session.add(run)
        session.flush()
        run_id = run.id
    logger.info("screening run %s started for job %s: %d candidates", run_id, job_id, len(ids))
    _drive(deps, run_id, {"job_id": job_id, "scorecard": card.model_dump(), "candidate_ids": ids})
    return run_id


def resume_run(deps: ScreeningDeps, run_id: str) -> None:
    """Continue a run that stopped before the approval pause (a crash or a failed step)."""
    with get_sessionmaker()() as session:
        run = session.get(ScreeningRun, run_id)
        if run is None:
            raise ScreeningError("Screening run not found.")
        if run.status not in ("running", "failed"):
            raise ScreeningError(f"This run is {run.status.replace('_', ' ')}; nothing to resume.")
    _drive(deps, run_id, None)


def decide(
    deps: ScreeningDeps, run_id: str, approved: list[str], rejected: list[str], note: str = ""
) -> None:
    """Resume the paused run with the recruiter's decision."""
    with get_sessionmaker()() as session:
        run = session.get(ScreeningRun, run_id)
        if run is None:
            raise ScreeningError("Screening run not found.")
        if run.status != "awaiting_approval":
            state = run.status.replace("_", " ")
            raise ScreeningError(f"This run is {state}, not waiting for you.")
        allowed = set(run.candidate_ids)
    if not set(approved) | set(rejected) <= allowed:
        raise ScreeningError("The decision names candidates that were not in this screening.")
    if set(approved) & set(rejected):
        raise ScreeningError("A candidate cannot be both approved and rejected.")
    _drive(deps, run_id, Command(resume={"approved": approved, "rejected": rejected, "note": note}))
