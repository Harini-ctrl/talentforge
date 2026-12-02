"""The email around the model's text: the greeting filled in, the facts paragraph written by code
(time, link, calendar note, sign-off), the template fallback, and the MIME message with the .ics."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from email.message import EmailMessage
from email.utils import formataddr

from talentforge.outreach.checks import FIRST_NAME, InviteDraft

# A sign-off line ("Best regards,") and up to 3 short lines after it, at the very end.
SIGNOFF = re.compile(r"\n\s*(?:(?:best|kind|warm)\s+)?(?:regards|wishes|sincerely|cheers|thanks|"
                     r"thank you)[ ,.!]*(?:\n[^\n]{0,60}){0,3}\s*\Z", re.I)
GREETING = re.compile(r"^(\s*Hi \{first_name\},)[ \t]*(?=\S)")


@dataclass(frozen=True)
class InviteContext:
    """The facts of one outreach run, the same for every candidate."""

    role: str
    company: str
    minutes: int
    link: str
    recruiter: tuple[str, str]  # name, email


def render(draft: InviteDraft, first_name: str) -> tuple[str, str]:
    """Subject and message with the name filled in (after the checks), the greeting on its own
    line and any sign-off the model added removed (the facts paragraph has one)."""
    body = SIGNOFF.sub("", draft.body.rstrip()).rstrip()
    if m := GREETING.match(body):
        rest = body[m.end():]
        body = f"{m.group(1)}\n\n{rest[:1].upper()}{rest[1:]}"
    return (draft.subject.replace(FIRST_NAME, first_name).strip(),
            body.replace(FIRST_NAME, first_name))


def when_text(slot: datetime, minutes: int) -> str:
    end = slot + timedelta(minutes=minutes)
    return f"{slot:%A} {slot.day} {slot:%B %Y}, {slot:%H:%M}-{end:%H:%M} {slot:%Z}"


def footer(ctx: InviteContext, slot: datetime) -> str:
    """The facts paragraph, written by code so the time and link are always right."""
    return (f"Proposed time: {when_text(slot, ctx.minutes)} ({ctx.minutes} minutes)\n"
            f"Video call: {ctx.link}\n"
            "A calendar invite is attached. If this time does not suit you, reply with two or "
            f"three times that do.\n\nBest regards,\n{ctx.recruiter[0]}")


def template_draft(ctx: InviteContext, strengths: list[str]) -> InviteDraft:
    """The fallback when the model's drafts fail the checks twice: plain, safe, written in code."""
    liked = (f" Your experience with {' and '.join(strengths)} stood out to us."
             if strengths else "")
    return InviteDraft(
        subject=f"Interview invitation: {ctx.role} at {ctx.company}",
        body=(f"Hi {FIRST_NAME},\n\nWe came across your profile and think you could be a great "
              f"fit for the {ctx.role} role at {ctx.company}.{liked} We would like to invite you "
              f"to a {ctx.minutes}-minute video interview with our hiring team."),
    )


def message_id(key: str) -> str:
    """The same invite always has the same Message-ID, so a mail client can drop a repeat."""
    return f"<{hashlib.sha256(key.encode()).hexdigest()[:24]}@talentforge.local>"


def build_message(*, key: str, sender: tuple[str, str], to: tuple[str, str], subject: str,
                  body: str, ics: str) -> EmailMessage:
    """A plain-text email with the calendar invite attached (text/calendar; method=REQUEST)."""
    msg = EmailMessage()
    msg["From"] = formataddr(sender)
    msg["To"] = formataddr(to)
    msg["Subject"] = subject
    msg["Message-ID"] = message_id(key)
    msg.set_content(body)
    msg.add_attachment(ics, subtype="calendar", filename="invite.ics",
                       params={"method": "REQUEST"})
    return msg
