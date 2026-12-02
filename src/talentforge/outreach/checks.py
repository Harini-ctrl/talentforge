"""Checks in code on invite text. Measured in notebook section 18 (a bad draft trips all of them).

The model's draft must pass every check, or it is redrafted once and then replaced by the
template. The recruiter's final text gets the hard checks only (`edit_problems`); a failing invite
is not sent. Interview plan text never goes in an email: the model never sees it, and any 6 words
in a row from a plan block the send.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from talentforge.agents.interviewer import PROTECTED

MAX_DRAFT_WORDS = 150
SHARED_WORDS = 6

DAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday|tomorrow|today|next week|this week"
MONTHS = "january|february|march|april|june|july|august|september|october|november|december"
ASSESSMENT = re.compile(r"\b(scor(?:e|es|ed|ing)|rank(?:ed|ing|s)?|rat(?:ed|ing)|gaps?|lack\w*|"
                        r"missing|weakness\w*|concerns?|other candidates)\b", re.I)
PROMISE = re.compile(r"\b(salary|ctc|lpa|compensation|bonus|equity|stock options?|benefits|"
                     r"job offer|offer letter|guarantee\w*)\b", re.I)
WHEN = re.compile(rf"\b(\d{{1,2}}(?::\d{{2}})?\s?(?:am|pm)|\d{{1,2}}:\d{{2}}|{DAYS}|{MONTHS})\b",
                  re.I)
SCHEDULING = re.compile(r"\b(calendar|invites? will|schedul\w*|follow up with|shared shortly|"
                        r"find a time|time that works|proposed time|reply to)\b", re.I)
CONTACT = re.compile(r"https?://|www\.|[\w.+-]+@[\w-]+\.\w+|\+?\d[\d ()-]{7,}\d")
PLACEHOLDER = re.compile(r"\{[^{}]*\}|\[[^\[\]]*\]")
FIRST_NAME = "{first_name}"


class InviteDraft(BaseModel):
    """What the model writes: a subject and the opening of the email."""

    subject: str = Field(min_length=3, max_length=120,
                         description="Under 10 words, with the role title")
    body: str = Field(min_length=20, max_length=1500,
                      description="Starts with 'Hi {first_name},'. No date, link or sign-off.")


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def shares_text(text: str, internal: list[str], n: int = SHARED_WORDS) -> bool:
    """True if `text` repeats `n` words in a row from any of the internal texts."""
    def grams(ws: list[str]) -> set[tuple[str, ...]]:
        return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}

    mine = grams(words(text))
    return any(mine & grams(words(t)) for t in internal)


def check_draft(draft: InviteDraft, flagged: list[str], internal: list[str]) -> list[str]:
    """Problems with the model's draft; empty if it can be used."""
    text = f"{draft.subject}\n{draft.body}"
    problems = []
    if not draft.body.lstrip().startswith("Hi " + FIRST_NAME):
        problems.append("does not start with 'Hi {first_name},'")
    extra = [m for m in PLACEHOLDER.findall(text) if m != FIRST_NAME]
    if extra:
        problems.append(f"unfilled placeholders: {extra[:3]}")
    for what, rx in (("assessment", ASSESSMENT), ("a promise", PROMISE), ("a date or time", WHEN),
                     ("scheduling", SCHEDULING), ("a link or contact", CONTACT),
                     ("a protected attribute", PROTECTED)):
        if m := rx.search(text):
            problems.append(f"mentions {what}: '{m.group(0)}'")
    named = [f for f in flagged if re.search(rf"(?<!\w){re.escape(f)}(?!\w)", text, re.I)]
    if named:
        problems.append(f"names requirements screening flagged: {named}")
    if shares_text(text, internal):
        problems.append("repeats interview plan text")
    if len(words(draft.body)) > MAX_DRAFT_WORDS:
        problems.append(f"too long ({len(words(draft.body))} words)")
    return problems


def edit_problems(subject: str, message: str, internal: list[str]) -> list[str]:
    """Hard checks on the recruiter's final text. An invite that fails them is not sent."""
    text = f"{subject}\n{message}"
    problems = []
    if shares_text(text, internal):
        problems.append("It contains text from the interview plan, which must stay internal.")
    if m := PROTECTED.search(text):
        problems.append(f"It mentions a protected attribute ('{m.group(0)}').")
    if m := PLACEHOLDER.search(text):
        problems.append(f"It has an unfilled placeholder ('{m.group(0)}').")
    if not subject.strip() or len(words(message)) < 5:
        problems.append("The subject or the message is empty.")
    return problems
