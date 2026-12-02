"""The outreach graph (LangGraph): draft an invite for each approved candidate, then pause for the
recruiter's second approval, then send through the gateway. Measured in notebook section 18.

    START -> prepare --Send x N--> draft_worker (parallel, retried) -> collect
          -> approval (interrupt) -> send -> END

prepare picks one interview time per candidate in code (best match first). draft_worker writes the
invite (cheap model, checks in code, Jev review). approval calls interrupt(), so the run is saved
by the checkpointer and waits; the recruiter may edit the text, move the time or leave people out.
Edits are checked again in code (fail closed). send is idempotent: the sends ledger stops repeats.
Candidates' emails are read from `people` (loaded from Postgres) at send time, never from state.
"""

from __future__ import annotations

import logging
import operator
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Annotated, Any, TypedDict, cast
from zoneinfo import ZoneInfo

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import RetryPolicy, Send, interrupt

from talentforge.config import Settings
from talentforge.errors import is_credits_error
from talentforge.outreach import gateway
from talentforge.outreach.calendar import build_ics
from talentforge.outreach.checks import InviteDraft, edit_problems
from talentforge.outreach.drafting import CandidateFacts, InviteDrafter
from talentforge.outreach.gateway import InviteRow, Sender
from talentforge.outreach.message import InviteContext, build_message, footer, render
from talentforge.outreach.slots import free_slots

logger = logging.getLogger(__name__)
INTERRUPT_KIND = "approve_invites"
MAX_SUBJECT, MAX_MESSAGE = 150, 3000


@dataclass(frozen=True)
class Person:
    """An approved candidate, as loaded from Postgres for one outreach run."""

    candidate_id: str
    name: str
    email: str | None
    strengths: list[str]
    flagged: list[str]
    internal: list[str] = field(default_factory=list)  # interview plan text: never in an email

    @property
    def first_name(self) -> str:
        return self.name.split()[0] if self.name.strip() else "there"


@dataclass
class OutreachDeps:
    settings: Settings
    drafter: InviteDrafter
    sender: Sender


class OutreachState(TypedDict, total=False):
    outreach_id: str
    job_id: str
    role: str
    candidate_ids: list[str]
    minutes: int
    first_day: str
    slots: dict[str, str]
    free_slots: list[str]
    drafts: Annotated[list[dict[str, Any]], operator.add]
    board: list[dict[str, Any]]
    decision: dict[str, Any]
    results: list[dict[str, Any]]


def build_outreach(
    deps: OutreachDeps, checkpointer: BaseCheckpointSaver[Any], people: dict[str, Person]
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """The compiled outreach graph for the given approved candidates."""
    s = deps.settings
    tz = ZoneInfo(s.interview_timezone)
    recruiter = (s.recruiter_name, s.recruiter_email)

    def context(state: OutreachState) -> InviteContext:
        return InviteContext(role=state["role"], company=s.company_name,
                             minutes=state["minutes"], link=s.interview_link, recruiter=recruiter)

    def plan_texts(ids: list[str] | None = None) -> list[str]:
        return [t for p in people.values() if ids is None or p.candidate_id in ids
                for t in p.internal]

    def prepare(state: OutreachState) -> dict[str, Any]:
        ids = list(dict.fromkeys(state["candidate_ids"]))
        if not ids or any(c not in people for c in ids):
            raise ValueError("Only candidates approved in screening can be invited.")
        again = gateway.invited_candidates(state["job_id"]) & set(ids)
        if again:
            raise ValueError(f"Already invited for this job: {sorted(again)}")
        free = free_slots(date.fromisoformat(state["first_day"]), state["minutes"],
                          gateway.booked(), datetime.now(tz), tz)
        if len(free) < len(ids):
            raise ValueError(f"Only {len(free)} free interview times for {len(ids)} candidates.")
        return {"candidate_ids": ids, "free_slots": [t.isoformat() for t in free],
                "slots": {c: t.isoformat() for c, t in zip(ids, free, strict=False)}}

    def fan_out(state: OutreachState) -> list[Send]:
        return [Send("draft_worker", {"candidate_id": c, "slot": state["slots"][c],
                                      "role": state["role"], "minutes": state["minutes"]})
                for c in state["candidate_ids"]]

    def draft_worker(inp: dict[str, Any]) -> dict[str, Any]:
        p = people[inp["candidate_id"]]
        ctx = InviteContext(role=inp["role"], company=s.company_name, minutes=inp["minutes"],
                            link=s.interview_link, recruiter=recruiter)
        facts = CandidateFacts(p.candidate_id, p.strengths, p.flagged)
        slot = datetime.fromisoformat(inp["slot"])
        return {"drafts": [deps.drafter.write(ctx, facts, p.internal, slot)]}

    def collect(state: OutreachState) -> dict[str, Any]:
        ctx = context(state)
        drafts = {d["candidate_id"]: d for d in state["drafts"]}
        board = []
        for c in state["candidate_ids"]:
            d = drafts[c]
            slot = datetime.fromisoformat(state["slots"][c])
            subject, message = render(InviteDraft(subject=d["subject"], body=d["body"]),
                                      people[c].first_name)
            board.append(d | {"subject": subject, "message": message, "slot": state["slots"][c],
                              "footer": footer(ctx, slot)})
        return {"board": board}

    def approval(state: OutreachState) -> dict[str, Any]:
        """Second human approval: nothing is sent until the recruiter says what to send."""
        answer = interrupt({"kind": INTERRUPT_KIND, "outreach_id": state["outreach_id"],
                            "job_id": state["job_id"], "candidates": state["candidate_ids"],
                            "free_slots": state["free_slots"]})
        chosen = answer if isinstance(answer, dict) else {}
        rows = {b["candidate_id"]: b for b in state["board"]}
        send_list: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        taken: set[str] = set()
        for item in chosen.get("send", []):
            c = item.get("candidate_id")
            if c not in rows or c in {x["candidate_id"] for x in send_list + blocked}:
                continue
            slot = str(item.get("slot") or rows[c]["slot"])
            subject = str(item.get("subject") or rows[c]["subject"]).strip()[:MAX_SUBJECT]
            message = str(item.get("message") or rows[c]["message"]).strip()[:MAX_MESSAGE]
            why = edit_problems(subject, message, plan_texts())
            if slot not in state["free_slots"] or slot in taken:
                why.append("That time is not free.")
            if why:
                blocked.append({"candidate_id": c, "reasons": why})
                continue
            taken.add(slot)
            send_list.append({"candidate_id": c, "subject": subject, "message": message,
                              "slot": slot})
        handled = {x["candidate_id"] for x in send_list + blocked}
        return {"decision": {"send": send_list, "blocked": blocked,
                             "skipped": [c for c in state["candidate_ids"] if c not in handled],
                             "note": str(chosen.get("note", ""))[:500]}}

    def send(state: OutreachState) -> dict[str, Any]:
        """Through the gateway, one idempotency key per invite. Safe to retry or replay."""
        ctx, results = context(state), []
        for item in state["decision"]["send"]:
            c, start = item["candidate_id"], datetime.fromisoformat(item["slot"])
            p, key = people[c], f"invite:{state['outreach_id']}:{c}"
            end = start + timedelta(minutes=ctx.minutes)
            if any(a < end and start < b for a, b in gateway.booked(exclude_key=key)):
                results.append({"candidate_id": c, "status": "denied",
                                "reason": "that time was taken in the meantime"})
                continue
            if not p.email:
                results.append({"candidate_id": c, "status": "denied", "reason": "no email"})
                continue
            ics = build_ics(
                uid=f"{key}@talentforge", start=start, minutes=ctx.minutes,
                summary=f"Interview: {ctx.role} at {ctx.company}",
                description=f"Interview for the {ctx.role} role at {ctx.company}. "
                            f"Join: {ctx.link}",
                location=ctx.link, organizer=recruiter, attendee=(p.name, p.email))
            msg = build_message(key=key, sender=recruiter, to=(p.name, p.email),
                                subject=item["subject"],
                                body=f"{item['message']}\n\n{footer(ctx, start)}", ics=ics)
            row = InviteRow(key, state["outreach_id"], state["job_id"], c, p.email, start, end)
            results.append({"candidate_id": c} | gateway.send_once(deps.sender, row, msg))
        return {"results": results}

    graph = StateGraph(OutreachState)
    graph.add_node("prepare", prepare)
    graph.add_node(
        "draft_worker", cast(Any, draft_worker),
        retry_policy=RetryPolicy(max_attempts=2, retry_on=lambda e: not is_credits_error(e)),
    )
    graph.add_node("collect", collect)
    graph.add_node("approval", approval)
    # retried freely: the sends ledger stops a repeat from emailing twice
    graph.add_node("send", send, retry_policy=RetryPolicy(max_attempts=3))
    graph.add_edge(START, "prepare")
    graph.add_conditional_edges("prepare", fan_out, ["draft_worker"])
    graph.add_edge("draft_worker", "collect")
    graph.add_edge("collect", "approval")
    graph.add_edge("approval", "send")
    graph.add_edge("send", END)
    return graph.compile(checkpointer=checkpointer)
