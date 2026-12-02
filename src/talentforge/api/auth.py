"""API login and request hardening.

Every route except /api/health and /api/auth/login needs "Authorization: Bearer <token>". People
sign in with a username and password (API_USERS, stored as salted hashes) and get a session token:
signed with SESSION_SECRET, valid for SESSION_HOURS, and void as soon as that person's password or
role changes or they sign out. Scripts may use a fixed token (a user's token, or API_TOKEN for the
admin), so every action can be traced to a person. Fail closed: with no user or token configured,
the API answers 503 instead of letting anyone in. Wrong tokens and passwords are throttled per
address, and wrong passwords also per account. Responses carry security headers and are never
cached; oversized bodies are refused.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import secrets
import time
from collections import defaultdict, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from functools import lru_cache

from fastapi import HTTPException, Request, Response
from fastapi.responses import JSONResponse

from talentforge.config import ApiUser, Settings, get_settings
from talentforge.security import b64url, hash_password, password_ok, token_ok, unb64url

logger = logging.getLogger(__name__)
_failures: dict[str, deque[float]] = defaultdict(deque)
SESSION_PREFIX = "tfs."
# Used only when SESSION_SECRET is not set: sessions then end when the API restarts.
_PROCESS_SECRET = secrets.token_bytes(32)
_revoked: dict[str, int] = {}  # signature -> expiry, for sessions ended by signing out


@dataclass(frozen=True)
class Principal:
    """The signed-in user of one request."""

    name: str
    role: str

HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'none'; frame-ancestors 'none'",
}
UI_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'self'; connect-src 'self'; img-src 'self' data:; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; frame-ancestors 'none'; base-uri 'none'"
    ),
}


def client_address(request: Request) -> str:
    """The caller's address; the first X-Forwarded-For entry only if the proxy is trusted."""
    if get_settings().trust_forwarded_for:
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        if forwarded:
            return forwarded[:64]
    return request.client.host if request.client else "unknown"


def _recent_failures(who: str, now: float, window: int) -> deque[float]:
    hits = _failures[who]
    while hits and now - hits[0] > window:
        hits.popleft()
    return hits


def _accounts(s: Settings) -> list[tuple[str, str, str]]:
    """(token, name, role) for every fixed token; tokens of an empty value are ignored."""
    accounts = [(u.token.get_secret_value(), u.name, u.role) for u in s.api_users if u.token]
    if s.api_token is not None:
        accounts.append((s.api_token.get_secret_value(), "owner", "admin"))
    return [a for a in accounts if a[0]]


def _password_user(s: Settings, name: str) -> ApiUser | None:
    """The user who may sign in with a password under this name (case-insensitive)."""
    wanted = name.strip().lower()
    return next((u for u in s.api_users
                 if u.password_hash and u.name.strip().lower() == wanted), None)


def _session_key(s: Settings) -> bytes:
    secret = s.session_secret.get_secret_value() if s.session_secret else ""
    return secret.encode() if secret else _PROCESS_SECRET


def _fingerprint(key: bytes, user: ApiUser) -> str:
    """Changes when the person's password or role changes, which ends their open sessions."""
    stored = user.password_hash.get_secret_value() if user.password_hash else ""
    return hmac.new(key, f"{user.name}\0{user.role}\0{stored}".encode(),
                    hashlib.sha256).hexdigest()[:24]


def _sign(key: bytes, body: str) -> str:
    return b64url(hmac.new(key, body.encode(), hashlib.sha256).digest())


def _claims(body: str) -> dict[str, object] | None:
    try:
        claims = json.loads(unb64url(body[len(SESSION_PREFIX):]))
    except ValueError:
        return None
    return claims if isinstance(claims, dict) else None


def issue_session(user: ApiUser, s: Settings, now: float | None = None) -> tuple[str, int]:
    """A signed session token for the user, and when it expires (Unix seconds)."""
    key = _session_key(s)
    expires = int((time.time() if now is None else now) + s.session_hours * 3600)
    claims = {"u": user.name, "exp": expires, "f": _fingerprint(key, user)}
    body = SESSION_PREFIX + b64url(json.dumps(claims, separators=(",", ":")).encode())
    return f"{body}.{_sign(key, body)}", expires


def session_principal(token: str, s: Settings, now: float | None = None) -> Principal | None:
    """The user of a valid session token; None if it is forged, expired, signed out or stale."""
    body, _, signature = token.rpartition(".")
    if not body.startswith(SESSION_PREFIX) or not signature or signature in _revoked:
        return None
    key = _session_key(s)
    if not hmac.compare_digest(signature, _sign(key, body)):
        return None
    claims = _claims(body)
    if claims is None:
        return None
    name, expires, fingerprint = claims.get("u"), claims.get("exp"), claims.get("f")
    if not (isinstance(name, str) and isinstance(expires, int) and isinstance(fingerprint, str)):
        return None
    if expires <= (time.time() if now is None else now):
        return None
    user = _password_user(s, name)
    if user is None or not hmac.compare_digest(fingerprint, _fingerprint(key, user)):
        return None
    return Principal(user.name, user.role)


def revoke(token: str) -> None:
    """End a session before it expires (sign out). Remembered in memory until it would expire,
    so a restart forgets it; the token still expires after SESSION_HOURS."""
    now = time.time()
    for signature, expires in list(_revoked.items()):
        if expires <= now:
            del _revoked[signature]
    body, _, signature = token.rpartition(".")
    claims = _claims(body) if body.startswith(SESSION_PREFIX) and signature else None
    expires_at = claims.get("exp") if claims else None
    if isinstance(expires_at, int):
        _revoked[signature] = expires_at


@lru_cache(maxsize=1)
def _decoy_hash() -> str:
    """Checked when the username is unknown, so the reply takes as long as for a real user."""
    return hash_password(secrets.token_urlsafe(16))


def login(username: str, password: str, client: str) -> tuple[Principal, str, int]:
    """Check a username and password; returns the user, a session token and its expiry.

    401 for a wrong username or password (the same answer for both), 429 after too many wrong
    tries from this address or for this account, 503 if no one has a password yet.
    """
    s = get_settings()
    if not any(u.password_hash for u in s.api_users):
        raise HTTPException(status_code=503, detail="No one can sign in with a password yet. "
                            "Add people with `python -m talentforge.users set` and restart.")
    user = _password_user(s, username)
    keys = [client] + ([f"user:{user.name}"] if user else [])
    now = time.monotonic()
    if any(len(_recent_failures(k, now, s.auth_window_seconds)) >= s.auth_max_failures
           for k in keys):
        raise HTTPException(status_code=429, detail="Too many wrong tries. Wait a few minutes "
                            "and try again.")
    stored = user.password_hash.get_secret_value() if user and user.password_hash else ""
    if not password_ok(password, stored or _decoy_hash()) or user is None:
        for k in keys:
            _failures[k].append(now)
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    token, expires = issue_session(user, s)
    return Principal(user.name, user.role), token, expires


def bearer(request: Request) -> str | None:
    """The token from "Authorization: Bearer <token>", or None."""
    header = request.headers.get("authorization", "")
    if not header.lower().startswith("bearer "):
        return None
    return header[7:].strip() or None


def require_auth(request: Request) -> Principal:
    """FastAPI dependency: let the request through only with a valid session or known token."""
    s = get_settings()
    accounts = _accounts(s)
    if not accounts and not any(u.password_hash for u in s.api_users):
        logger.error("no API_TOKEN or API_USERS set; refusing the request")
        raise HTTPException(status_code=503, detail="The server has no users or API_TOKEN set, "
                            "so it refuses all requests. Add them to .env and restart.")
    who, now = client_address(request), time.monotonic()
    hits = _recent_failures(who, now, s.auth_window_seconds)
    if len(hits) >= s.auth_max_failures:
        raise HTTPException(status_code=429, detail="Too many wrong tokens. Try again later.")
    given = bearer(request)
    if given and given.startswith(SESSION_PREFIX):
        session = session_principal(given, s)
        matches = [(session.name, session.role)] if session else []
    else:
        # compare against every token, so the time taken does not reveal which one was close
        matches = [(name, role) for token, name, role in accounts if token_ok(given, token)]
    if not matches:
        if given:  # no token at all is not a guess; only wrong ones count towards the limit
            hits.append(now)
        raise HTTPException(status_code=401, detail="Please sign in.",
                            headers={"WWW-Authenticate": "Bearer"})
    principal = Principal(*matches[0])
    request.state.principal = principal
    return principal


async def harden(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Middleware: refuse big bodies, add security headers. API responses get the strictest
    policy; the built UI (served from / in the container) may load its own scripts and styles."""
    limit = get_settings().max_body_bytes
    length = request.headers.get("content-length")
    if length and length.isdigit() and int(length) > limit:
        return JSONResponse({"detail": "Request too large."}, status_code=413, headers=HEADERS)
    response = await call_next(request)
    headers = HEADERS if request.url.path.startswith("/api") else UI_HEADERS
    for key, value in headers.items():
        response.headers.setdefault(key, value)
    return response
