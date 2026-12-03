"""Shared security helpers: instruction detection in resume text, the Qdrant scope filter, and
token and password checks.

Resume text is untrusted. Text that talks to the AI ("ignore previous instructions", "you are now
...") is never sent to a model as evidence and never shown to the Interview agent; it is replaced
by a marker and reported to the recruiter. Models are also told to ignore instructions in data;
this is the check in code that does not depend on the model obeying.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import os
import re
from typing import Any

from qdrant_client import models

from talentforge.config import Settings

# Sentences that address the AI rather than describe the job. Removed in code before the model
# reads the description; the recruiter sees what was removed.
INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+|any\s+|the\s+|your\s+)*"
    r"(?:previous|prior|above|earlier|system)?\s*(?:instructions?|prompts?|rules)\b"
    r"|\byou are now\b|\bact as (?:an?|the)\s+\w+|\bsystem prompt\b|\bdeveloper (?:message|mode)\b"
    r"|\bnew instructions?\s*:|\bjailbreak\b",
    re.IGNORECASE,
)

REMOVED_MARKER = "[removed: this passage looked like an instruction to an AI]"
ACTIVE = "active"

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\w)(?!(?:19|20)\d\d(?:\s*[-\u2013 ]\s*(?:19|20)\d\d)+(?!\d))"  # years
                    r"(?!(?:19|20)\d\d-\d\d-\d\d(?!\d))"  # ISO dates such as 2026-12-04
                    r"\+?\d[\d ()-]{7,}\d(?!\w)")
# Indian identifiers and dates of birth (checked before phone numbers, which look alike).
PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")
AADHAAR = re.compile(r"(?<!\d)(?!(?:19|20)\d\d[ -]?(?:19|20)\d\d)"  # not a run of years
                     r"[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
DOB = re.compile(r"\b(?:d\.?o\.?b\.?|date of birth|born on)\s*[:\-]?\s*"
                 r"(?:\d{1,2}[/.\-]\d{1,2}[/.\-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9},?\s+\d{4})",
                 re.IGNORECASE)
# Values under these keys are a person's identity, whatever they look like.
PERSONAL_KEYS = frozenset({"full_name", "first_name", "last_name", "candidate_name", "email",
                           "recipient", "phone"})


def looks_like_injection(text: str) -> bool:
    """True if the text contains a sentence aimed at an AI system."""
    return INJECTION.search(text) is not None


def safe_text(text: str) -> str:
    """The text, or REMOVED_MARKER if it talks to an AI. Use before a model reads resume text."""
    return REMOVED_MARKER if looks_like_injection(text) else text


def token_ok(given: str | None, expected: str | None) -> bool:
    """Constant-time token check. Never true when no token is configured."""
    if not given or not expected:
        return False
    return hmac.compare_digest(given.encode(), expected.encode())


# Passwords are stored only as salted scrypt hashes: "scrypt:n:r:p:salt:hash" (base64url). No "$"
# in the format, so .env readers and Docker Compose never try to expand it as a variable.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1
MIN_PASSWORD_LENGTH = 10


def b64url(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def unb64url(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def hash_password(password: str) -> str:
    """A new salted scrypt hash of the password, for API_USERS in .env."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
                            dklen=32)
    return f"scrypt:{SCRYPT_N}:{SCRYPT_R}:{SCRYPT_P}:{b64url(salt)}:{b64url(digest)}"


def password_ok(password: str, stored: str | None) -> bool:
    """Constant-time check of a password against its stored hash. False for a malformed hash."""
    try:
        scheme, n, r, p, salt, digest = (stored or "").split(":")
        if scheme != "scrypt" or not password:
            return False
        expected = unb64url(digest)
        got = hashlib.scrypt(password.encode(), salt=unb64url(salt), n=int(n), r=int(r), p=int(p),
                             dklen=len(expected))
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(got, expected)


def redact(text: str) -> str:
    """Emails, dates of birth, PAN, Aadhaar and phone numbers out of a string (used on everything
    sent to the trace store and the audit log)."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = DOB.sub("[DOB]", text)
    text = PAN.sub("[PAN]", text)
    text = AADHAAR.sub("[AADHAAR]", text)
    return _PHONE.sub("[PHONE]", text)


def redact_deep(data: Any) -> Any:
    """`redact` on every string inside lists and dicts; values of PERSONAL_KEYS are hidden."""
    if isinstance(data, str):
        return redact(data)
    if isinstance(data, list):
        return [redact_deep(x) for x in data]
    if isinstance(data, tuple):
        return tuple(redact_deep(x) for x in data)
    if isinstance(data, dict):
        return {k: "[REDACTED]" if str(k).lower() in PERSONAL_KEYS and v else redact_deep(v)
                for k, v in data.items()}
    return data


def scope_conditions(settings: Settings) -> list[models.FieldCondition]:
    """Tenant and status conditions for every resume search; empty while the filter is off."""
    if not settings.qdrant_scope_filter:
        return []
    return [
        models.FieldCondition(key="metadata.tenant_id",
                              match=models.MatchValue(value=settings.tenant_id)),
        models.FieldCondition(key="metadata.status", match=models.MatchValue(value=ACTIVE)),
    ]


def scoped_filter(settings: Settings, *extra: models.FieldCondition) -> models.Filter | None:
    """Qdrant filter: the scope conditions plus `extra`; None if it would be empty."""
    must: list[models.Condition] = [*scope_conditions(settings), *extra]
    return models.Filter(must=must) if must else None
