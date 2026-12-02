"""Security checks: sign-in fails closed, users and roles, the policy engine (roles, unknown
actions, rate limits, cost cap), every API route declares its action, the scope filter is built
right, no secrets are in the code, and the resume index holds no contact details or instructions
to an AI."""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import HTTPException
from fastapi.routing import APIRoute
from starlette.requests import Request

from talentforge import policy
from talentforge.api import auth
from talentforge.api.audit import summarize
from talentforge.config import REPO_ROOT, Settings, get_settings
from talentforge.evaluation.report import Report, guard
from talentforge.evaluation.report import ran as _ran
from talentforge.indexing import get_client
from talentforge.security import (
    hash_password,
    looks_like_injection,
    password_ok,
    scope_conditions,
    token_ok,
)

SECRET_PATTERNS = {
    "OpenRouter key": re.compile(r"sk-or-v1-[A-Za-z0-9]{16,}"),
    "Langfuse key": re.compile(r"\b(?:sk|pk)-lf-[A-Za-z0-9-]{16,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password in a URL": re.compile(
        r"\b(?:postgres(?:ql)?|mysql|redis)(?:\+\w+)?://[^\s:/@]+:"
        r"(?!(?:talentforge|password|changeme)@)[^\s@]{3,}@"),  # local-dev placeholders are fine
}
SKIP_DIRS = {".venv", "node_modules", ".git", ".cache", "data", "dist", "__pycache__",
             ".mypy_cache", ".ruff_cache", ".kiro"}
TEXT_SUFFIXES = {".py", ".ts", ".tsx", ".md", ".json", ".ipynb", ".toml", ".ini", ".yml", ".yaml",
                 ".txt", ".css", ".html", ".example", ".mako"}
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
PHONE = re.compile(r"(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)")
# routes with no policy action: health is open; the sign-in routes only sign people in or out
PUBLIC_ROUTES = {"/api/health", "/api/auth/check", "/api/auth/login", "/api/auth/logout"}


@contextmanager
def api_token(value: str | None, **overrides: str) -> Iterator[None]:
    """Run a block with API_TOKEN (and other settings) set through the environment. API_USERS and
    SESSION_SECRET are reset unless given, so values in .env cannot change the result."""
    keys = {"API_TOKEN": value if value is not None else "", "API_USERS": "[]",
            "SESSION_SECRET": "gate-session-secret-0123456789", **overrides}
    old = {k: os.environ.get(k) for k in keys}
    os.environ.update(keys)
    get_settings.cache_clear()
    auth._failures.clear()
    auth._revoked.clear()
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        get_settings.cache_clear()
        auth._failures.clear()
        auth._revoked.clear()


def _request(token: str | None, ip: str = "9.9.9.9") -> Request:
    headers = [(b"authorization", f"Bearer {token}".encode())] if token else []
    return Request({"type": "http", "headers": headers, "client": (ip, 1234)})


def _status(token: str | None) -> int:
    try:
        auth.require_auth(_request(token))
    except HTTPException as exc:
        return exc.status_code
    return 200


def _auth(report: Report) -> None:
    def closed() -> tuple[bool, str]:
        with api_token(None):
            codes = (_status("anything"), _status(None))
        return codes == (503, 503), f"no API_TOKEN set -> {codes} (503 = refused)"

    def gate() -> tuple[bool, str]:
        with api_token("correct-horse-battery"):
            codes = (_status(None), _status("wrong"), _status("correct-horse-battery"))
        return codes == (401, 401, 200), f"no token, wrong token, right token -> {codes}"

    def throttle() -> tuple[bool, str]:
        with api_token("correct-horse-battery", AUTH_MAX_FAILURES="3"):
            for _ in range(3):
                _status("wrong")
            blocked, other = _status("correct-horse-battery"), None
            auth._failures.clear()
            other = _status("correct-horse-battery")
        return (blocked, other) == (429, 200), \
            f"after 3 wrong tokens: {blocked}; after reset: {other}"

    def compare() -> tuple[bool, str]:
        ok = token_ok("abc", "abc") and not token_ok("abd", "abc") and not token_ok("abc", None) \
            and not token_ok(None, "abc") and not token_ok("", "")
        return ok, "constant-time compare; empty tokens never match"

    guard(report, "security", "API refuses everything when no token is configured", closed)
    guard(report, "security", "API needs the right bearer token", gate)
    guard(report, "security", "wrong tokens are throttled per address", throttle)
    guard(report, "security", "token comparison", compare)

    def scope() -> tuple[bool, str]:
        on = Settings(qdrant_scope_filter=True, tenant_id="acme")
        off = Settings(qdrant_scope_filter=False)
        keys = [c.key for c in scope_conditions(on)]
        ok = keys == ["metadata.tenant_id", "metadata.status"] and scope_conditions(off) == []
        return ok, f"filter on -> {keys}; off -> none"

    guard(report, "security", "tenant and status filter is built when switched on", scope)

    def users() -> tuple[bool, str]:
        people = json.dumps([{"name": "asha", "role": "recruiter", "token": "asha-token-123456"},
                             {"name": "ravi", "role": "viewer", "token": "ravi-token-123456"}])
        with api_token(None, API_USERS=people):
            got = []
            for token in ("asha-token-123456", "ravi-token-123456"):
                p = auth.require_auth(_request(token))
                got.append((p.name, p.role))
            wrong = _status("nobody")
        ok = got == [("asha", "recruiter"), ("ravi", "viewer")] and wrong == 401
        return ok, f"each token signs in its own user: {got}; unknown token -> {wrong}"

    def forwarded() -> tuple[bool, str]:
        def addr(trust: str) -> str:
            with api_token("x", TRUST_FORWARDED_FOR=trust):
                req = Request({"type": "http", "client": ("10.0.0.1", 1),
                               "headers": [(b"x-forwarded-for", b"203.0.113.7, 10.0.0.1")]})
                return auth.client_address(req)
        off, on = addr("false"), addr("true")
        return (off, on) == ("10.0.0.1", "203.0.113.7"), \
            f"X-Forwarded-For ignored unless trusted: {off} / {on}"

    guard(report, "security", "API_USERS: one token per person, with a role", users)
    guard(report, "security", "client address from a proxy only when trusted", forwarded)
    _passwords(report)


def _login(name: str, password: str, ip: str = "9.9.9.9") -> int:
    try:
        auth.login(name, password, ip)
    except HTTPException as exc:
        return exc.status_code
    return 200


def _passwords(report: Report) -> None:
    """Sign-in with a username and password, and the session tokens it hands out."""
    right, other = "correct-horse-17", "battery-staple-42"
    stored = hash_password(right)

    def people(password_hash: str = stored, role: str = "recruiter") -> str:
        return json.dumps([{"name": "asha", "role": role, "password_hash": password_hash}])

    def hashing() -> tuple[bool, str]:
        again = hash_password(right)
        ok = (password_ok(right, stored) and not password_ok(other, stored) and again != stored
              and password_ok(right, again) and not password_ok(right, "scrypt:1:2")
              and not password_ok(right, None) and not password_ok("", stored)
              and "$" not in stored and right not in stored)
        return ok, "salted scrypt: right password matches, wrong, empty or malformed never do; " \
                   "the same password hashes differently each time"

    def sign_in() -> tuple[bool, str]:
        with api_token(None, API_USERS=people()):
            who, token, _ = auth.login("Asha", right, "9.9.9.9")
            seen = auth.require_auth(_request(token))
            codes = (_login("asha", other), _login("nobody", right), _status(token))
        ok = (who.name, who.role, seen.role) == ("asha", "recruiter", "recruiter") \
            and codes == (401, 401, 200)
        return ok, f"right password -> {who.name} ({seen.role}); wrong password, unknown " \
                   f"name, then the session token -> {codes}"

    def sessions() -> tuple[bool, str]:
        with api_token(None, API_USERS=people()):
            s = get_settings()
            user = s.api_users[0]
            good, _ = auth.issue_session(user, s)
            body, _, sig = good.rpartition(".")
            forged = body[:-2] + ("AA" if body[-2:] != "AA" else "BB") + "." + sig
            old, _ = auth.issue_session(user, s, now=0)
            other_key = good.replace(sig, auth._sign(b"some-other-secret", body))
            codes = {"valid": _status(good), "edited": _status(forged), "expired": _status(old),
                     "other key": _status(other_key)}
            auth.revoke(good)
            codes["signed out"] = _status(good)
        with api_token(None, API_USERS=people()):
            fresh, _ = auth.issue_session(get_settings().api_users[0], get_settings())
        with api_token(None, API_USERS=people(hash_password(other))):
            codes["password changed"] = _status(fresh)
        with api_token(None, API_USERS=people(role="admin")):
            codes["role changed"] = _status(fresh)
        want = {"valid": 200, "edited": 401, "expired": 401, "other key": 401,
                "signed out": 401, "password changed": 401, "role changed": 401}
        return codes == want, ", ".join(f"{k} {v}" for k, v in codes.items())

    def throttled() -> tuple[bool, str]:
        with api_token(None, API_USERS=people(), AUTH_MAX_FAILURES="3"):
            for ip in ("1.1.1.1", "2.2.2.2", "3.3.3.3"):  # one account, guessed from many places
                _login("asha", other, ip)
            account = _login("asha", right, "4.4.4.4")
            auth._failures.clear()
            for name in ("x", "y", "z"):  # many names, guessed from one place
                _login(name, other, "5.5.5.5")
            address, elsewhere = _login("asha", right, "5.5.5.5"), _login("asha", right, "6.6.6.6")
        ok = (account, address, elsewhere) == (429, 429, 200)
        return ok, f"after 3 wrong passwords for one account: {account}; after 3 wrong tries " \
                   f"from one address: {address} (another address: {elsewhere})"

    def no_users() -> tuple[bool, str]:
        with api_token(None):
            code = _login("asha", right)
        return code == 503, f"sign-in with no password users configured -> {code}"

    guard(report, "security", "passwords are stored as salted scrypt hashes", hashing)
    guard(report, "security", "sign-in: right password gets a session with the person's role",
          sign_in)
    guard(report, "security", "sessions: edited, expired, other-key, signed-out and stale "
          "tokens are refused", sessions)
    guard(report, "security", "wrong passwords are throttled per account and per address",
          throttled)
    guard(report, "security", "password sign-in fails closed when no one has a password",
          no_users)


def _policy(report: Report) -> None:
    s = Settings(job_cost_cap_usd=1.0,
                 action_limits_per_hour={"job.search": 2})

    def roles() -> tuple[bool, str]:
        cases = {
            ("viewer", "job.read"): "allow",
            ("viewer", "screening.decide"): "deny",
            ("viewer", "outreach.decide"): "deny",
            ("recruiter", "outreach.decide"): "allow",
            ("recruiter", "audit.read"): "deny",
            ("admin", "audit.read"): "allow",
            ("admin", "delete_everything"): "deny",
        }
        wrong = [(k, v) for k, v in cases.items()
                 if policy.decide("u", k[0], k[1], s, rate=policy.RateLimiter()).outcome != v]
        return not wrong, f"{len(cases) - len(wrong)}/{len(cases)} role decisions right; {wrong}"

    def unknown() -> tuple[bool, str]:
        d = policy.decide("u", "admin", "send_bitcoin", s)
        return (d.outcome, d.status) == ("deny", 403), d.reason

    def rate() -> tuple[bool, str]:
        lim = policy.RateLimiter()
        got = [policy.decide("u", "recruiter", "job.search", s, rate=lim, now=0).status
               for _ in range(3)]
        other = policy.decide("v", "recruiter", "job.search", s, rate=lim, now=0).status
        later = policy.decide("u", "recruiter", "job.search", s, rate=lim, now=3601).status
        ok = got == [200, 200, 429] and other == 200 and later == 200
        return ok, f"limit 2/hour: {got}; another user {other}; an hour later {later}"

    def cap() -> tuple[bool, str]:
        lim = policy.RateLimiter()
        under = policy.decide("u", "recruiter", "screening.start", s, job_cost_usd=0.5, rate=lim)
        over = policy.decide("u", "recruiter", "screening.start", s, job_cost_usd=1.0, rate=lim)
        free = policy.decide("u", "recruiter", "job.save", s, job_cost_usd=9.0, rate=lim)
        ok = under.allowed and (over.outcome, over.status) == ("deny", 402) and free.allowed
        return ok, f"$0.50 {under.outcome}, $1.00 {over.outcome} ({over.status}), " \
                   f"unpaid action over the cap {free.outcome}"

    def covered() -> tuple[bool, str]:
        from talentforge.main import create_app

        def actions(dep: Any) -> list[str]:
            found = [dep.call.action] if hasattr(dep.call, "action") else []
            return found + [a for d in dep.dependencies for a in actions(d)]

        missing, unknown_actions = [], []
        for route in create_app().routes:
            if not isinstance(route, APIRoute) or route.path in PUBLIC_ROUTES:
                continue
            declared = actions(route.dependant)
            if not declared:
                missing.append(f"{sorted(route.methods or {"?"})[0]} {route.path}")
            unknown_actions += [a for a in declared if a not in policy.RULES]
        ok = not missing and not unknown_actions
        return ok, f"routes without a policy action: {missing or 'none'}; " \
                   f"actions with no rule: {unknown_actions or 'none'}"

    def audit_details() -> tuple[bool, str]:
        got = summarize({"approved": ["a", "b"], "rejected": ["c"],
                         "note": "call zoya@example.com", "full_name": "Zoya Khan"})
        ok = got == {"approved": 2, "rejected": 1, "note": "call [EMAIL]",
                     "full_name": "[REDACTED]"}
        return ok, f"audit row details: {got}"

    guard(report, "policy", "roles: viewer reads, recruiter approves, admin audits", roles)
    guard(report, "policy", "unknown actions are denied", unknown)
    guard(report, "policy", "paid actions are rate-limited per user", rate)
    guard(report, "policy", "a job over its spend cap gets no more paid actions", cap)
    guard(report, "policy", "every private API route declares a known policy action", covered)
    guard(report, "policy", "audit details are small and redacted", audit_details)


def _files() -> Iterator[Any]:
    for path in REPO_ROOT.rglob("*"):
        if any(part in SKIP_DIRS for part in path.relative_to(REPO_ROOT).parts):
            continue
        if path.is_file() and path.suffix in TEXT_SUFFIXES and path.name != ".env":
            yield path


def _secrets(report: Report) -> None:
    s = get_settings()
    own = [v.get_secret_value() for v in (s.openrouter_api_key, s.qdrant_api_key, s.database_url,
                                          s.langfuse_secret_key, s.api_token, s.session_secret)
           if v]
    own += [secret.get_secret_value() for u in s.api_users
            for secret in (u.token, u.password_hash) if secret]
    own = [v for v in own if len(v) >= 12]

    def scan() -> tuple[bool, str]:
        hits: list[str] = []
        count = 0
        for path in _files():
            count += 1
            text = path.read_text(encoding="utf-8", errors="ignore")
            hits += [f"{path.name}: {name}" for name, rx in SECRET_PATTERNS.items()
                     if rx.search(text)]
            hits += [f"{path.name}: a value from .env" for v in own if v in text]
        return not hits, f"{count} files scanned; {hits[:5] or 'no secrets found'}"

    def ignored() -> tuple[bool, str]:
        out = subprocess.run(["git", "check-ignore", ".env"], cwd=REPO_ROOT, capture_output=True,
                             text=True, check=False)
        ok = out.returncode == 0
        return ok, ".env is git-ignored" if ok else ".env is NOT ignored"

    guard(report, "security", "no secrets in source files, notebooks or docs", scan)
    guard(report, "security", ".env is excluded from git", ignored)


def _index(report: Report, settings: Settings) -> None:
    def scan() -> tuple[int, int, int, int, int]:
        client = get_client(settings)
        chunks = pii = inject = flagged = unscoped = 0
        offset = None
        while True:
            points, offset = client.scroll(settings.qdrant_collection, limit=256, offset=offset,
                                           with_payload=True, with_vectors=False)
            for p in points:
                meta = (p.payload or {}).get("metadata") or {}
                text = str(meta.get("text", ""))
                chunks += 1
                pii += bool(EMAIL.search(text) or PHONE.search(text))
                inject += looks_like_injection(text)
                flagged += bool(meta.get("flagged"))
                unscoped += not (meta.get("tenant_id") and meta.get("status"))
            if offset is None:
                return chunks, pii, inject, flagged, unscoped

    chunks, pii, inject, flagged, unscoped = scan()
    report.info["index"] = {"chunks": chunks, "with_contact_details": pii,
                            "with_instructions": inject, "flagged_at_ingest": flagged,
                            "without_tenant_or_status": unscoped}
    report.add_check("security", "resume index holds no emails or phone numbers", pii == 0,
                     f"{pii} of {chunks} chunks")
    report.add_check("security", "resume index holds no instructions to an AI", inject == 0,
                     f"{inject} of {chunks} chunks")
    report.add_check("security", "every chunk carries tenant_id and status", unscoped == 0,
                     f"{unscoped} of {chunks} chunks without them; "
                     f"scope filter {'on' if settings.qdrant_scope_filter else 'OFF'}")


def run(report: Report, settings: Settings, *, network: bool) -> None:
    _auth(report)
    _policy(report)
    _secrets(report)
    if network:
        guard(report, "security", "resume index scan",
              lambda: _ran(_index, report, settings))
