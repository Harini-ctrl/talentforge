"""Live progress of the agents, so the UI can show what the AI is doing while a step runs.

The graphs are run with `graph.stream(stream_mode="updates")`; each finished node or parallel
worker becomes one event here, and the Interview agent adds one per tool call. Events live in
memory, per job, for a short time (they are a live view, not a record; the record is in Postgres,
Langfuse and the audit log). The UI polls GET /api/jobs/{job_id}/activity while a step runs.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import asdict, dataclass
from threading import Lock
from typing import Any

MAX_EVENTS_PER_JOB = 300
KEEP_SECONDS = 3600


@dataclass(frozen=True)
class Event:
    seq: int
    at: float  # unix time
    stage: str  # screening, outreach, interview, search
    node: str  # graph node or agent step
    text: str
    kind: str = "step"  # step, wait (human-in-the-loop pause), done, error


_events: dict[str, deque[Event]] = defaultdict(lambda: deque(maxlen=MAX_EVENTS_PER_JOB))
_lock = Lock()
_seq = 0


def emit(job_id: str | None, stage: str, node: str, text: str, kind: str = "step") -> None:
    """Record one event for the job. Never raises: progress must not break a run."""
    global _seq
    if not job_id:
        return
    try:
        with _lock:
            _seq += 1
            _events[job_id].append(Event(_seq, time.time(), stage, node, text[:300], kind))
    except Exception:  # pragma: no cover - defensive
        pass


def events(job_id: str, since: int = 0) -> list[dict[str, Any]]:
    """Events for the job newer than `since` (a seq number), oldest first."""
    cutoff = time.time() - KEEP_SECONDS
    with _lock:
        return [asdict(e) for e in _events.get(job_id, ()) if e.seq > since and e.at >= cutoff]


def latest_seq() -> int:
    with _lock:
        return _seq


def _name(people: dict[str, str] | None, candidate_id: str) -> str:
    return (people or {}).get(candidate_id) or candidate_id


def describe_update(stage: str, update: dict[str, Any],
                    people: dict[str, str] | None = None) -> list[tuple[str, str, str]]:
    """(node, text, kind) for one `stream_mode="updates"` chunk of the screening or outreach graph.

    Unknown nodes still produce a plain "<node> finished" line, so new nodes show up without code
    changes here.
    """
    out: list[tuple[str, str, str]] = []
    for node, value in update.items():
        value = value if isinstance(value, dict) else {}
        if node == "__interrupt__":
            what = "the shortlist" if stage == "screening" else "the invites"
            out.append(("approval", f"Paused: waiting for your approval of {what}", "wait"))
        elif node == "coordinator":
            n = len(value.get("candidate_ids") or [])
            out.append((node, f"Coordinator handed {n} candidates to parallel screening workers",
                        "step"))
        elif node == "screen_worker":
            for s in value.get("screens") or []:
                reqs = s.get("requirements") or []
                found = sum(1 for r in reqs if r.get("status") == "scored")
                who = _name(people, str(s.get("candidate_id", "")))
                out.append((node, f"Screened {who}: proof found for {found} of {len(reqs)} "
                                  "requirements", "step"))
        elif node == "review":
            notes = value.get("review_notes") or []
            if not notes and not value.get("retry_tasks"):
                out.append((node, "Reviewer checked every result: nothing to send back", "step"))
            for n in notes:
                who = _name(people, str(n.get("candidate_id", "")))
                if "outcome" in n:
                    verdict = ("found proof on the second search" if n["outcome"] == "improved"
                               else "still no clear proof; kept for you to review")
                    out.append((node, f"Reviewer: {n['requirement']} for {who}: {verdict}",
                                "step"))
                else:
                    out.append((node, f"Reviewer sent {n['requirement']} for {who} back to a "
                                      f"worker: search for '{n['phrase']}'", "step"))
        elif node == "recheck_worker":
            for rc in value.get("rechecks") or []:
                who = _name(people, str(rc.get("candidate_id", "")))
                status = str((rc.get("result") or {}).get("status", "")).replace("_", " ")
                out.append((node, f"Worker re-checked {rc['name']} for {who}: {status}", "step"))
        elif node == "validate":
            problems = value.get("problems") or []
            text = ("Validator: every candidate screened and every citation checked"
                    if not problems else f"Validator found {len(problems)} problem(s)")
            out.append((node, text, "step"))
        elif node == "rank":
            out.append((node, f"Ranked {len(value.get('board') or [])} candidates", "step"))
        elif node == "prepare":
            n = len(value.get("candidate_ids") or [])
            out.append((node, f"Picked interview times in code for {n} candidates; drafting "
                              "invites in parallel", "step"))
        elif node == "draft_worker":
            for d in value.get("drafts") or []:
                who = _name(people, str(d.get("candidate_id", "")))
                source = d.get("source", "model")
                flags = len(d.get("flags") or [])
                note = f", {flags} flag(s) for you" if flags else ""
                out.append((node, f"Drafted the invite for {who} ({source}), checked in code and "
                                  f"reviewed by Jev{note}", "step"))
        elif node == "collect":
            out.append((node, f"Collected {len(value.get('board') or [])} drafts", "step"))
        elif node == "approval":
            out.append((node, "Your decision was received; continuing", "step"))
        elif node == "send":
            results = value.get("results") or []
            counts: dict[str, int] = {}
            for r in results:
                counts[r.get("status", "?")] = counts.get(r.get("status", "?"), 0) + 1
            summary = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in counts.items())
            out.append((node, f"Send gateway: {summary or 'nothing to send'}", "done"))
        else:
            out.append((node, f"{node.replace('_', ' ')} finished", "step"))
    return out
