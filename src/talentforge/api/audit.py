"""Authorisation and the audit log for API actions.

Each route declares its action with `authorize("screening.decide")`. The dependency signs the user
in, finds the job the request is about, asks the policy engine, and writes one audit row with the
outcome before the route runs. If the audit row cannot be written, the request is refused (fail
closed). A denied action answers 403 (role), 402 (cost cap) or 429 (rate limit).
"""

from __future__ import annotations

import json
import logging
from collections import Counter
from datetime import UTC, datetime, timedelta
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import select

from talentforge import policy
from talentforge.api.auth import Principal, client_address, require_auth
from talentforge.config import get_settings
from talentforge.db import (
    AuditEvent,
    InterviewPlanRow,
    OutreachRun,
    ScreeningRun,
    get_sessionmaker,
)
from talentforge.jobs import job_cost
from talentforge.security import redact_deep

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/audit")

MAX_TEXT = 120
_TABLES: dict[str, Any] = {"screening": ScreeningRun, "interview": InterviewPlanRow,
                           "outreach": OutreachRun}


def summarize(body: Any) -> Any:
    """A small, redacted picture of a request body: lists become counts, long text is cut."""
    def small(value: Any) -> Any:
        if isinstance(value, list):
            return len(value)
        if isinstance(value, dict):
            return "{...}"
        if isinstance(value, str):
            return value[:MAX_TEXT]
        return value

    if isinstance(body, dict):
        return redact_deep({k: small(v) for k, v in body.items()})
    return None


async def _body(request: Request) -> Any:
    if request.method not in ("POST", "PUT", "PATCH"):
        return None
    try:
        raw = await request.body()  # cached by Starlette, so the route can still read it
        return json.loads(raw) if raw else None
    except (ValueError, UnicodeDecodeError):
        return None


def _job_id(source: str | None, params: dict[str, str]) -> str | None:
    """The job the request is about; None if it has none or the ID is unknown."""
    if "job_id" in params:
        return params["job_id"]
    if source is None or source == "job":
        return None
    if "screening_id" in params:
        source, key = "screening", params["screening_id"]
    else:
        found = params.get("run_id") or params.get("plan_id")
        if found is None:
            return None
        key = found
    with get_sessionmaker()() as session:
        row = session.get(_TABLES[source], key)
        return row.job_id if row is not None else None


def _check_and_record(principal: Principal, action: str, params: dict[str, str], target: str,
                      client: str, details: Any, record: bool = True) -> policy.Decision:
    settings = get_settings()
    rule = policy.RULES.get(action)
    job_id = _job_id(rule.source if rule else None, params)
    spent = None
    if job_id is not None and rule is not None and rule.risk == "paid":
        with get_sessionmaker()() as session:
            spent = job_cost(session, job_id)
    decision = policy.decide(principal.name, principal.role, action, settings, job_cost_usd=spent)
    if not record and decision.allowed:  # frequent read-only polls; denials are always logged
        return decision
    with get_sessionmaker().begin() as session:
        session.add(AuditEvent(
            user_name=principal.name, role=principal.role, action=action, risk=decision.risk,
            outcome=decision.outcome, reason=decision.reason or None, job_id=job_id,
            target=target[:300], client=client[:64], details=details,
        ))
    return decision


def authorize(action: str, *, record: bool = True) -> Any:
    """Route dependency: allow the action or raise, and log the decision (allowed polls of
    `record=False` routes are not logged, to keep the audit log readable)."""
    async def check(request: Request,
                    principal: Annotated[Principal, Depends(require_auth)]) -> Principal:
        details = summarize(await _body(request))
        target = f"{request.method} {request.url.path}"
        try:
            decision = await run_in_threadpool(
                _check_and_record, principal, action, dict(request.path_params), target,
                client_address(request), details, record,
            )
        except Exception as exc:
            logger.exception("audit log write failed for %s; refusing", action)
            raise HTTPException(status_code=503, detail="The audit log is unavailable, so the "
                                "action was refused. Try again shortly.") from exc
        if not decision.allowed:
            logger.warning("denied %s for %s: %s", action, principal.name, decision.reason)
            raise HTTPException(status_code=decision.status,
                                detail=f"Not allowed: {decision.reason}.")
        return principal

    check.action = action  # type: ignore[attr-defined]  # lets the release gate find it
    return Depends(check)


def record_sign_in(username: str, client: str, status: int) -> None:
    """One audit row per sign-in try. A failed try for an unknown name is logged as "unknown
    user", never with what was typed (people sometimes type their password in the name box).
    Raises if the row cannot be written after a successful sign-in; failed tries are best effort.
    """
    settings = get_settings()
    wanted = username.strip().lower()
    user = next((u for u in settings.api_users if u.name.strip().lower() == wanted), None)
    reason = {200: None, 401: "wrong username or password",
              429: "too many wrong tries"}.get(status, f"status {status}")
    try:
        with get_sessionmaker().begin() as session:
            session.add(AuditEvent(
                user_name=user.name if user else "unknown user", role=user.role if user else "-",
                action="auth.login", risk="auth", outcome="allow" if status == 200 else "deny",
                reason=reason, target="POST /api/auth/login", client=client[:64], details=None,
            ))
    except Exception:
        if status == 200:
            raise
        logger.warning("could not audit a failed sign-in", exc_info=True)


@router.get("/summary", dependencies=[authorize("audit.read")])
def summary(hours: int = Query(24, ge=1, le=24 * 90)) -> dict[str, Any]:
    """Denial rate, approval rejection rate and recent events, for spotting misuse or drift."""
    since = datetime.now(UTC) - timedelta(hours=hours)
    with get_sessionmaker()() as session:
        rows = session.scalars(
            select(AuditEvent).where(AuditEvent.created_at >= since)
            .order_by(AuditEvent.created_at.desc())
        ).all()
    total = len(rows)
    denied = [r for r in rows if r.outcome == "deny"]
    logins = [r for r in rows if r.action == "auth.login"]
    approved = rejected = 0
    for r in rows:
        if r.action == "screening.decide" and r.outcome == "allow" and r.details:
            approved += int(r.details.get("approved") or 0)
            rejected += int(r.details.get("rejected") or 0)
    decided = approved + rejected
    return {
        "hours": hours,
        "events": total,
        "denied": len(denied),
        "denial_rate": round(len(denied) / total, 4) if total else 0.0,
        "sign_ins": sum(r.outcome == "allow" for r in logins),
        "failed_sign_ins": sum(r.outcome == "deny" for r in logins),
        "denied_by_reason": Counter((r.reason or "").split(";")[0] for r in denied),
        "by_action": Counter(r.action for r in rows),
        "by_user": Counter(r.user_name for r in rows),
        "screening_candidates_approved": approved,
        "screening_candidates_rejected": rejected,
        "approval_rejection_rate": round(rejected / decided, 4) if decided else 0.0,
        "recent": [
            {"at": r.created_at.isoformat(), "user": r.user_name, "role": r.role,
             "action": r.action, "outcome": r.outcome, "reason": r.reason, "job_id": r.job_id,
             "target": r.target}
            for r in rows[:50]
        ],
    }
