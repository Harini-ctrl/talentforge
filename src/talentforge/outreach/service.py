"""Start, resume and decide outreach runs (same pattern as screening/service.py).

The run row is committed before the graph starts. The graph runs outside any database transaction;
the Postgres checkpointer saves each step, so a paused run survives a restart.
"""

from __future__ import annotations

import logging
import uuid
from collections import defaultdict
from datetime import datetime
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from sqlalchemy import select

from talentforge import progress
from talentforge.db import (
    Candidate,
    InterviewPlanRow,
    JobCandidate,
    LlmUsage,
    OutreachRun,
    ScreeningRun,
    get_sessionmaker,
)
from talentforge.db.checkpoints import checkpointer
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.observability import merge, observe
from talentforge.outreach import gateway
from talentforge.outreach.graph import OutreachDeps, Person, build_outreach

logger = logging.getLogger(__name__)
APPROVAL_NODE = "approval"
MAX_INVITES = 10
MINUTES = (30, 45, 60)


class OutreachError(ValueError):
    """A request that cannot be carried out (wrong state, candidate not approved, ...)."""


def _config(run: OutreachRun) -> RunnableConfig:
    return {"configurable": {"thread_id": run.thread_id, "max_concurrency": 4}}


def load_people(screening_run_id: str, candidate_ids: list[str]) -> dict[str, Person]:
    """Approved candidates of one screening run, with their contact details from Postgres."""
    with get_sessionmaker()() as session:
        run = session.get(ScreeningRun, screening_run_id)
        if run is None:
            raise OutreachError("Screening run not found.")
        if run.status != "approved":
            raise OutreachError("Approve the shortlist before inviting anyone.")
        approved = set((run.decision or {}).get("approved", []))
        if not candidate_ids or not set(candidate_ids) <= approved:
            raise OutreachError("Only candidates approved in this screening can be invited.")
        kinds = {r["name"]: r.get("kind", "skill") for r in run.scorecard["requirements"]}
        out: dict[str, Person] = {}
        for row in run.board or []:
            cid = row["candidate_id"]
            if cid not in candidate_ids:
                continue
            person = session.get(Candidate, cid)
            plans = session.scalars(select(InterviewPlanRow).where(
                InterviewPlanRow.run_id == screening_run_id,
                InterviewPlanRow.candidate_id == cid)).all()
            out[cid] = Person(
                candidate_id=cid,
                name=person.full_name if person else "",
                email=person.email if person else None,
                strengths=[n for n in row.get("strengths", []) if kinds.get(n) == "skill"][:2],
                flagged=list(row.get("missing_must_haves", [])) + list(row.get("needs_review", [])),
                internal=[t for p in plans for q in p.plan.get("questions", [])
                          for t in (q.get("question", ""), q.get("why", ""),
                                    q.get("listen_for", "")) if t],
            )
        return out


def _record_usage(run_id: str, board: list[dict[str, Any]], prices: dict[str, tuple[float, float]],
                  jev_model: str) -> None:
    """One ledger row per model used for drafting, and one for Jev's reviews."""
    per_model: dict[str, dict[str, float]] = defaultdict(
        lambda: {"calls": 0, "in": 0, "out": 0, "cost": 0.0})
    jev = {"calls": 0, "in": 0, "cost": 0.0, "failures": 0}
    for row in board:
        for u in row.get("usage", []):
            m = per_model[u["model"]]
            m["calls"] += 1
            m["in"] += u["input_tokens"]
            m["out"] += u["output_tokens"]
            m["cost"] += float(u.get("cost_usd") or 0.0)
        j = row.get("jev") or {}
        jev["calls"] += int(j.get("calls", 0))
        jev["in"] += int(j.get("input_tokens", 0))
        jev["cost"] += float(j.get("cost_usd", 0.0))
        jev["failures"] += 0 if j.get("answered", True) else 1
    with get_sessionmaker().begin() as session:
        run = session.get(OutreachRun, run_id)
        if run is None:
            return
        for model, m in per_model.items():
            session.add(LlmUsage(
                job_id=run.job_id, operation="outreach", model=model, calls=int(m["calls"]),
                input_tokens=int(m["in"]), output_tokens=int(m["out"]),
                cost_usd=Decimal(str(round(m["cost"], 6)))))
        session.add(LlmUsage(
            job_id=run.job_id, operation="outreach_review", model=jev_model,
            calls=int(jev["calls"]), failures=int(jev["failures"]), input_tokens=int(jev["in"]),
            cost_usd=Decimal(str(round(jev["cost"], 6)))))


def _trace_input(graph_input: Any) -> dict[str, Any]:
    """What this run was asked to do, for the trace (not the raw LangGraph input)."""
    if graph_input is None:
        return {"action": "resume from the last checkpoint"}
    if isinstance(graph_input, Command):
        d = graph_input.resume if isinstance(graph_input.resume, dict) else {}
        return {"action": "recruiter decision",
                "send": [{"candidate": x.get("candidate_id"), "time": x.get("slot") or "as drafted",
                          "edited": bool(x.get("message") or x.get("subject"))}
                         for x in d.get("send", [])],
                "note": d.get("note", "")}
    return {"action": "write invites", "role": graph_input.get("role"),
            "candidates": graph_input.get("candidate_ids", []),
            "interview_minutes": graph_input.get("minutes")}


def _trace_output(state: Any) -> dict[str, Any]:
    """The drafts or the send results, for the trace (not the whole graph state)."""
    values = state.values
    if APPROVAL_NODE in state.next:
        return {"status": "paused: waiting for the recruiter's approval",
                "drafts": [{"candidate": b.get("candidate_id"), "time": b.get("slot"),
                            "subject": b.get("subject"), "written_by": b.get("source"),
                            "flags": b.get("flags", [])} for b in values.get("board") or []]}
    if not state.next and values.get("results") is not None:
        d = values.get("decision") or {}
        return {"status": "finished",
                "sent": [{"candidate": r.get("candidate_id"), "result": r.get("status"),
                          "reason": r.get("reason", "")} for r in values["results"]],
                "blocked": [{"candidate": b.get("candidate_id"), "reasons": b.get("reasons")}
                            for b in d.get("blocked", [])],
                "left_out": d.get("skipped", [])}
    return {"status": "stopped before the approval step", "next": list(state.next)}


def _drive(deps: OutreachDeps, run_id: str, graph_input: Any, jev_model: str) -> None:
    """Run the graph until it pauses or ends, then copy the result onto the run row."""
    with get_sessionmaker()() as session:
        run = session.get(OutreachRun, run_id)
        if run is None:
            raise OutreachError("Outreach run not found.")
        config, was_waiting = _config(run), run.status == "awaiting_approval"
        screening_id, ids, job_id = run.screening_run_id, list(run.candidate_ids), run.job_id
    try:
        people = load_people(screening_id, ids)
        names = {c: p.name for c, p in people.items()}
        with checkpointer() as saver:
            graph = build_outreach(deps, saver, people)
            with observe("Outreach", input=_trace_input(graph_input), session_id=job_id,
                         tags=["outreach"], kind="agent") as obs:
                run_config = merge(config, {**obs.config, "run_name": "outreach graph"})
                progress.emit(job_id, "outreach", "start", "Outreach graph started"
                              if graph_input is not None
                              else "Resuming the outreach graph from its last checkpoint")
                for update in graph.stream(graph_input, run_config, stream_mode="updates"):
                    for node, text, kind in progress.describe_update("outreach", update, names):
                        progress.emit(job_id, "outreach", node, text, kind)
                state = graph.get_state(config)
                obs.output = _trace_output(state)
    except Exception as exc:
        logger.exception("outreach run %s failed", run_id)
        progress.emit(job_id, "outreach", "error", "Outreach stopped: "
                      + (CREDITS_MESSAGE if is_credits_error(exc) else type(exc).__name__)
                      + ". Progress is saved; Resume continues from the last step.", "error")
        with get_sessionmaker().begin() as session:
            failed = session.get(OutreachRun, run_id)
            if failed is not None:
                failed.status = "failed"
                failed.error = (CREDITS_MESSAGE if is_credits_error(exc)
                                else f"{type(exc).__name__}: {str(exc)[:300]}")
        raise
    values = state.values
    with get_sessionmaker().begin() as session:
        run = session.get(OutreachRun, run_id)
        if run is None:
            return
        run.board, run.free_slots, run.error = values.get("board"), values.get("free_slots"), None
        if APPROVAL_NODE in state.next:
            run.status = "awaiting_approval"
        elif not state.next and values.get("results") is not None:
            run.status, run.results = "done", values["results"]
            run.decision = values.get("decision")
            _mark_invited(session, run.job_id, values["results"])
        else:
            run.status = "running"
        status, board = run.status, values.get("board")
    if status == "awaiting_approval" and not was_waiting and board:
        _record_usage(run_id, board, deps.settings.model_prices, deps.settings.jev_model)


def _mark_invited(session: Any, job_id: str, results: list[dict[str, Any]]) -> None:
    """A really sent invite moves the candidate to 'invited' (a dry run changes nothing)."""
    sent = [r["candidate_id"] for r in results if r.get("status") == "sent"]
    if not sent:
        return
    for row in session.scalars(select(JobCandidate).where(
            JobCandidate.job_id == job_id, JobCandidate.candidate_id.in_(sent))):
        row.stage = "invited"


def start_run(deps: OutreachDeps, screening_run_id: str, candidate_ids: list[str],
              minutes: int, jev_model: str) -> str:
    """Create an outreach run for approved candidates and drive it to the approval pause."""
    ids = list(dict.fromkeys(candidate_ids))
    if not 1 <= len(ids) <= MAX_INVITES:
        raise OutreachError(f"Pick between 1 and {MAX_INVITES} candidates to invite.")
    if minutes not in MINUTES:
        raise OutreachError(f"The interview length must be one of {MINUTES} minutes.")
    people = load_people(screening_run_id, ids)
    missing = [c for c, p in people.items() if not p.email]
    if missing or len(people) != len(ids):
        raise OutreachError(f"No email address on file for: {missing or 'unknown candidates'}.")
    with get_sessionmaker().begin() as session:
        screening = session.get(ScreeningRun, screening_run_id)
        if screening is None:
            raise OutreachError("Screening run not found.")
        already = gateway.invited_candidates(screening.job_id) & set(ids)
        if already:
            raise OutreachError(f"Already invited for this job: {sorted(already)}.")
        run = OutreachRun(job_id=screening.job_id, screening_run_id=screening_run_id,
                          thread_id=f"outreach-{uuid.uuid4().hex}", status="running",
                          candidate_ids=ids, minutes=minutes)
        session.add(run)
        session.flush()
        run_id, job_id = run.id, screening.job_id
        role = str(screening.scorecard.get("role_title", ""))
    today = datetime.now(ZoneInfo(deps.settings.interview_timezone)).date().isoformat()
    logger.info("outreach run %s started for job %s: %d candidates", run_id, job_id, len(ids))
    _drive(deps, run_id, {"outreach_id": run_id, "job_id": job_id, "role": role,
                          "candidate_ids": ids, "minutes": minutes, "first_day": today}, jev_model)
    return run_id


def resume_run(deps: OutreachDeps, run_id: str, jev_model: str) -> None:
    """Continue a run that stopped before the approval pause."""
    with get_sessionmaker()() as session:
        run = session.get(OutreachRun, run_id)
        if run is None:
            raise OutreachError("Outreach run not found.")
        if run.status not in ("running", "failed"):
            raise OutreachError(f"This run is {run.status.replace('_', ' ')}; nothing to resume.")
    _drive(deps, run_id, None, jev_model)


def decide(deps: OutreachDeps, run_id: str, send: list[dict[str, Any]], note: str,
           jev_model: str) -> None:
    """Resume the paused run with the recruiter's decision; the graph then sends."""
    with get_sessionmaker()() as session:
        run = session.get(OutreachRun, run_id)
        if run is None:
            raise OutreachError("Outreach run not found.")
        if run.status != "awaiting_approval":
            raise OutreachError(f"This run is {run.status.replace('_', ' ')}, not waiting for you.")
        allowed = set(run.candidate_ids)
    if not {str(x.get("candidate_id")) for x in send} <= allowed:
        raise OutreachError("The decision names candidates that are not in this outreach.")
    _drive(deps, run_id, Command(resume={"send": send, "note": note}), jev_model)
