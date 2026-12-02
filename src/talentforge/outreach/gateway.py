"""The send gateway and the sends ledger (Postgres, table `sends`). Measured in notebook 18.

Every invite has an idempotency key. The gateway claims the key (a pending row) before it sends,
so a retry, a replayed graph step or a second click cannot email the same person twice:
- sent or dry_run row  -> skipped
- pending row          -> not retried: an earlier attempt may have delivered (a person decides)
- failed row           -> may be tried again
A dry run writes the exact message, calendar invite included, to the outbox folder as .eml;
EMAIL_MODE=smtp sends it for real through SmtpSender (see its safety rails).
"""

from __future__ import annotations

import hashlib
import smtplib
import ssl
import time
from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
from email.utils import parseaddr
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from talentforge.db import SendRow, get_sessionmaker

LIVE = ("pending", "dry_run", "sent")


class Sender(Protocol):
    dry_run: bool

    def send(self, msg: EmailMessage, key: str) -> str:
        """Deliver the message; returns a reference."""


class DryRunSender:
    """Emails nothing: writes the message to the outbox folder."""

    dry_run = True

    def __init__(self, outbox: Path) -> None:
        self._outbox = outbox

    def send(self, msg: EmailMessage, key: str) -> str:
        self._outbox.mkdir(parents=True, exist_ok=True)
        name = f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.eml"
        (self._outbox / name).write_bytes(msg.as_bytes())
        return f"outbox/{name}"


class RecipientNotAllowed(PermissionError):
    """The address is not on EMAIL_ALLOWED_RECIPIENTS; nothing was sent."""


class DeliveryUnknown(RuntimeError):
    """The message was handed to the server, then the connection failed: it may have arrived."""


def _login(server: smtplib.SMTP, user: str, password: str) -> None:
    """Sign in with one AUTH method (PLAIN when offered), so a refusal raises the server's reply.

    smtplib's login() tries the next method after a refusal; Gmail hangs up after refusing, so the
    real reason (e.g. 534 5.7.9 WebLoginRequired) would surface only as "connection closed".
    """
    server.ehlo_or_helo_if_needed()
    if "PLAIN" not in server.esmtp_features.get("auth", "").upper().split():
        server.login(user, password)
        return
    server.user, server.password = user, password
    server.auth("PLAIN", server.auth_plain)


class SmtpSender:
    """Sends through an SMTP server (Gmail, Outlook, SES, ...) with STARTTLS or SSL.

    Safety rails, because this one really emails people:
    - EMAIL_REDIRECT_TO sends every invite to one test inbox instead (the real recipient is named
      in the subject), which is how the demo runs against the fictional candidates.
    - EMAIL_ALLOWED_RECIPIENTS, if set, refuses any other address (checked after the redirect).
    - Connection failures are retried (nothing was handed over yet); a refused login is not, and
      its error carries the server's reply. Once the message
      has been handed to the server, a failure is not retried: the ledger marks it failed or
      pending, and a person decides, so a candidate is never emailed twice.
    - A copy of every message is also written to the outbox folder.
    """

    dry_run = False
    CONNECT_ATTEMPTS = 3

    def __init__(self, settings: Any) -> None:
        self._s = settings
        self._copy = DryRunSender(settings.outbox_dir)

    def _connect(self) -> smtplib.SMTP:
        s = self._s
        if s.smtp_ssl:
            server: smtplib.SMTP = smtplib.SMTP_SSL(s.smtp_host, s.smtp_port,
                                                    timeout=s.smtp_timeout_seconds,
                                                    context=ssl.create_default_context())
        else:
            server = smtplib.SMTP(s.smtp_host, s.smtp_port, timeout=s.smtp_timeout_seconds)
            server.starttls(context=ssl.create_default_context())
        if s.smtp_username and s.smtp_password:
            try:
                _login(server, s.smtp_username, s.smtp_password.get_secret_value())
            except BaseException:
                server.close()
                raise
        return server

    def check(self) -> bool:
        """True if the server accepts our login (used by the release gate)."""
        with self._connect() as server:
            return server.noop()[0] == 250

    def send(self, msg: EmailMessage, key: str) -> str:
        s = self._s
        original = str(msg["To"])
        if s.email_redirect_to:
            del msg["To"]
            msg["To"] = s.email_redirect_to
            subject = str(msg["Subject"])
            del msg["Subject"]
            msg["Subject"] = f"[test, for {original}] {subject}"
        to = parseaddr(str(msg["To"]))[1].lower()
        allowed = {a.strip().lower() for a in s.email_allowed_recipients}
        if allowed and to not in allowed:
            raise RecipientNotAllowed(f"{to} is not on EMAIL_ALLOWED_RECIPIENTS")
        last: Exception | None = None
        for attempt in range(1, self.CONNECT_ATTEMPTS + 1):
            try:
                server = self._connect()
                break
            except smtplib.SMTPAuthenticationError:
                raise  # a refused login fails the same way again; retrying can lock the account
            except (OSError, smtplib.SMTPConnectError, smtplib.SMTPServerDisconnected) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 8) * 0.5)
        else:
            raise ConnectionError(f"SMTP server unreachable after {self.CONNECT_ATTEMPTS} "
                                  f"attempts: {last}")
        with server:
            try:
                server.send_message(msg)
            except (smtplib.SMTPServerDisconnected, OSError) as exc:  # may have been delivered
                raise DeliveryUnknown(str(exc)[:200]) from exc
        self._copy.send(msg, key)
        return f"smtp:{to}:{msg['Message-ID']}"


def make_sender(settings: Any) -> Sender:
    """The sender chosen by EMAIL_MODE: 'smtp' emails for real, anything else is a dry run."""
    if settings.email_mode == "smtp":
        if not settings.smtp_host:
            raise ValueError("EMAIL_MODE=smtp needs SMTP_HOST (and usually a username and "
                             "password)")
        return SmtpSender(settings)
    return DryRunSender(settings.outbox_dir)


@dataclass(frozen=True)
class InviteRow:
    key: str
    outreach_id: str
    job_id: str
    candidate_id: str
    recipient: str
    start: datetime
    end: datetime


def booked(exclude_key: str = "") -> list[tuple[datetime, datetime]]:
    """Interviews already in the calendar (every live send, any job)."""
    with get_sessionmaker()() as session:
        rows = session.execute(
            select(SendRow.start_at, SendRow.end_at, SendRow.idempotency_key)
            .where(SendRow.status.in_(LIVE))
        ).all()
    return [(a, b) for a, b, k in rows if k != exclude_key]


def invited_candidates(job_id: str) -> set[str]:
    with get_sessionmaker()() as session:
        return set(session.scalars(
            select(SendRow.candidate_id).where(SendRow.job_id == job_id,
                                               SendRow.status.in_(LIVE))
        ).all())


def _claim(row: InviteRow) -> SendRow | None:
    """Insert a pending row. Returns the existing row if the key is taken and not failed."""
    with get_sessionmaker().begin() as session:
        existing = session.get(SendRow, row.key)
        if existing is not None:
            if existing.status != "failed":
                session.expunge(existing)
                return existing
            existing.status, existing.error = "pending", None
            return None
        session.add(SendRow(
            idempotency_key=row.key, outreach_id=row.outreach_id, job_id=row.job_id,
            candidate_id=row.candidate_id, recipient=row.recipient, start_at=row.start,
            end_at=row.end, status="pending",
        ))
    return None


def _finish(key: str, status: str, reference: str = "", error: str = "") -> None:
    with get_sessionmaker().begin() as session:
        row = session.get(SendRow, key)
        if row is not None:
            row.status, row.reference, row.error = status, reference or None, error or None


def send_once(sender: Sender, row: InviteRow, msg: EmailMessage) -> dict[str, Any]:
    """Claim the key, send, record. Never raises for a delivery failure."""
    try:
        existing = _claim(row)
    except IntegrityError:  # two requests claimed the same key at once: the other one sends
        return {"status": "skipped", "reason": "another request is sending this invite"}
    if existing is not None:
        if existing.status == "pending":
            return {"status": "unconfirmed",
                    "reason": "an earlier attempt has an unknown outcome; check before resending"}
        return {"status": "skipped", "reference": existing.reference or "",
                "reason": f"already sent ({existing.status.replace('_', ' ')})"}
    try:
        reference = sender.send(msg, row.key)
    except DeliveryUnknown as exc:  # leave the row pending: never retried, a person checks
        return {"status": "unconfirmed",
                "reason": f"the server may have received it ({exc}); check before resending"}
    except Exception as exc:  # recorded and reported; the other invites still go
        _finish(row.key, "failed", error=f"{type(exc).__name__}: {str(exc)[:200]}")
        return {"status": "failed", "reason": f"{type(exc).__name__}: {str(exc)[:200]}"}
    status = "dry_run" if sender.dry_run else "sent"
    _finish(row.key, status, reference)
    return {"status": status, "reference": reference}
