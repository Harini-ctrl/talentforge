"""The policy engine: one place every API action passes through.

`decide` answers allow or deny for (user, action) from the rules below, in code, whatever a model
said. Unknown actions are denied. Paid actions are rate-limited per user and stop when the job's
model spend reaches the cap. High-risk actions (the recruiter's approvals, which let a graph send
or finish) need the recruiter or admin role; the graphs themselves pause with interrupt() until
that approval arrives. Every decision is written to the audit log by the API layer.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from dataclasses import dataclass
from threading import Lock
from typing import Literal

from talentforge.config import Settings

Risk = Literal["read", "write", "paid", "high", "admin"]
Outcome = Literal["allow", "deny"]
# What the main ID in the path refers to, so the policy can find the job (for the cost cap).
Source = Literal["job", "screening", "interview", "outreach"]

EVERYONE = frozenset({"viewer", "recruiter", "admin"})
WRITERS = frozenset({"recruiter", "admin"})
ADMINS = frozenset({"admin"})


@dataclass(frozen=True)
class Rule:
    risk: Risk
    roles: frozenset[str]
    source: Source | None = None


RULES: dict[str, Rule] = {
    "job.read": Rule("read", EVERYONE, "job"),
    "job.activity": Rule("read", EVERYONE, "job"),
    "job.create": Rule("paid", WRITERS),
    "job.search": Rule("paid", WRITERS, "job"),
    "job.save": Rule("write", WRITERS, "job"),
    "discover": Rule("paid", WRITERS),
    "screening.read": Rule("read", EVERYONE, "screening"),
    "screening.start": Rule("paid", WRITERS, "job"),
    "screening.decide": Rule("high", WRITERS, "screening"),
    "screening.resume": Rule("paid", WRITERS, "screening"),
    "interview.read": Rule("read", EVERYONE, "screening"),
    "interview.create": Rule("paid", WRITERS, "screening"),
    "interview.save": Rule("write", WRITERS, "interview"),
    "outreach.read": Rule("read", EVERYONE, "outreach"),
    "outreach.start": Rule("paid", WRITERS, "screening"),
    "outreach.decide": Rule("high", WRITERS, "outreach"),
    "outreach.resume": Rule("paid", WRITERS, "outreach"),
    "audit.read": Rule("admin", ADMINS),
}


@dataclass(frozen=True)
class Decision:
    outcome: Outcome
    risk: str
    reason: str = ""
    status: int = 200  # the HTTP status for a denial: 403 role, 402 cost cap, 429 rate limit

    @property
    def allowed(self) -> bool:
        return self.outcome == "allow"


class RateLimiter:
    """Sliding one-hour window per (user, action). Counts only allowed actions."""

    WINDOW_S = 3600.0

    def __init__(self) -> None:
        self._hits: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def take(self, user: str, action: str, limit: int, now: float | None = None) -> bool:
        """Record one use and return True, or return False if the limit is reached."""
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[(user, action)]
            while hits and now - hits[0] > self.WINDOW_S:
                hits.popleft()
            if len(hits) >= limit:
                return False
            hits.append(now)
            return True

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


limiter = RateLimiter()


def decide(
    user: str,
    role: str,
    action: str,
    settings: Settings,
    *,
    job_cost_usd: float | None = None,
    rate: RateLimiter = limiter,
    now: float | None = None,
) -> Decision:
    """allow or deny, with the reason. Checks run in order: known action, role, cost cap, rate."""
    rule = RULES.get(action)
    if rule is None:
        return Decision("deny", "unknown", f"unknown action '{action}' (denied by default)", 403)
    if role not in rule.roles:
        return Decision("deny", rule.risk, f"the {role} role may not do {action}", 403)
    if rule.risk == "paid":
        cap = settings.job_cost_cap_usd
        if job_cost_usd is not None and job_cost_usd >= cap:
            return Decision("deny", rule.risk,
                            f"this job has used ${job_cost_usd:.2f} of model spend; the cap is "
                            f"${cap:.2f}", 402)
        limit = settings.action_limits_per_hour.get(action)
        if limit is not None and not rate.take(user, action, limit, now):
            return Decision("deny", rule.risk, f"limit of {limit} {action} per hour reached", 429)
    return Decision("allow", rule.risk)
