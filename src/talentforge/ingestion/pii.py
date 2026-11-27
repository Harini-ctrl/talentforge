"""Mask personal data before text reaches Qdrant, Jev, an LLM, logs or traces."""
import re

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
URL_RE = re.compile(r"(?:https?://|www\.)[^\s<>()]+|(?:linkedin|github)\.com/[^\s<>()]+", re.I)
# Candidate phone numbers; the digit count is checked so date ranges like 2019-2023 survive.
PHONE_RE = re.compile(r"(?<![\w])\+?\d[\d\s().-]{7,}\d(?![\w])")

EMAIL_TOKEN = "[EMAIL]"
PHONE_TOKEN = "[PHONE]"
URL_TOKEN = "[URL]"
NAME_TOKEN = "[NAME]"


def _mask_phone(match: re.Match[str]) -> str:
    digits = sum(c.isdigit() for c in match.group())
    return PHONE_TOKEN if 10 <= digits <= 15 else match.group()


def mask_pii(text: str, *, names: list[str] | None = None) -> str:
    """Replace emails, URLs, phone numbers and the given names with placeholder tokens.

    Emails and URLs go first so their digits and dots are not misread as phone numbers.
    Each whole name and each name part of 3+ letters is masked, case-insensitively.
    """
    masked = EMAIL_RE.sub(EMAIL_TOKEN, text)
    masked = URL_RE.sub(URL_TOKEN, masked)
    masked = PHONE_RE.sub(_mask_phone, masked)
    for name in _name_patterns(names or []):
        masked = name.sub(NAME_TOKEN, masked)
    return masked


def _name_patterns(names: list[str]) -> list[re.Pattern[str]]:
    terms: set[str] = set()
    for name in names:
        full = " ".join(name.split())
        if full:
            terms.add(full)
        terms.update(part for part in full.split() if len(part) >= 3)
    # Longest first so "Harini Peesapati" is replaced before "Harini".
    ordered = sorted(terms, key=len, reverse=True)
    return [re.compile(rf"(?<!\w){re.escape(t)}(?!\w)", re.I) for t in ordered]
