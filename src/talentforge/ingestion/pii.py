"""Mask personal data before text is embedded, stored in Qdrant or sent to an outside model."""

from __future__ import annotations

import re

from talentforge.ingestion.sections import section_of
from talentforge.security import AADHAAR, DOB, PAN

_CONTACTS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")),
    ("URL", re.compile(r"(?:https?://|www\.)\S+|(?:linkedin|github)\.com/\S+", re.IGNORECASE)),
    ("DOB", DOB),
    ("PAN", PAN),
    ("AADHAAR", AADHAAR),  # before PHONE: 12 digits in groups of 4 also look like a phone number
    ("PHONE", re.compile(
        r"(?<!\w)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{3}\)|\d{3}\)|\d{3})[\s.-]?\d{3}[\s.-]?\d{4}(?!\d)"
    )),
]
_NAME_LINE = re.compile(r"^(?:[A-Z]{1,3}\.?\s+)?[A-Z][a-z]+(?:[ '-][A-Z][a-z]+){0,3}$")
_JOB_WORDS = frozenset(
    """manager engineer accountant assistant specialist analyst director chef teacher designer nurse
    technician representative associate consultant officer coordinator administrator developer
    advocate supervisor clerk intern sales senior junior lead executive president advisor recruiter
    generalist scientist architect devops""".split()
)
NAME_SCAN_LINES = 6  # a name is only looked for in the first lines, above the first heading


def mask_contacts(text: str) -> str:
    """Emails, URLs, dates of birth, PAN, Aadhaar and phone numbers become [EMAIL], [URL], [DOB],
    [PAN], [AADHAAR] and [PHONE]."""
    for tag, pattern in _CONTACTS:
        text = pattern.sub(f"[{tag}]", text)
    return text


def is_name_line(line: str) -> bool:
    """1-4 capitalised words (initials allowed), not all capitals, not a heading or a job title."""
    s = line.strip()
    if not _NAME_LINE.match(s) or s.isupper() or section_of(s) is not None:
        return False
    return not any(word.lower() in _JOB_WORDS for word in re.split(r"[ '-]", s))


def mask_names(text: str) -> tuple[str, list[str]]:
    """Name lines above the first heading become [NAME], and the same names are masked everywhere.

    Returns the masked text and the names found. Use the names for counting only; never store them.
    """
    lines = text.splitlines()
    names: list[str] = []
    for i, line in enumerate(lines[:NAME_SCAN_LINES]):
        if section_of(line) is not None:
            break
        if is_name_line(line):
            names.append(line.strip())
            lines[i] = "[NAME]"
    masked = "\n".join(lines)
    tokens = sorted({t for name in names for t in re.split(r"[ '-]", name) if len(t) > 2})
    for token in tokens:
        masked = re.sub(rf"\b{re.escape(token)}\b", "[NAME]", masked)
    return masked, names


def mask_pii(text: str) -> tuple[str, int]:
    """Contacts, then names. Returns the masked text and how many name lines were masked."""
    masked, names = mask_names(mask_contacts(text))
    return masked, len(names)
