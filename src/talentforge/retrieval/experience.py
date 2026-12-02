"""Years of experience, worked out in code (never asked of a model), and how well they fit a range.

The summary's own statement ("6 years of experience") is used when present; otherwise the job date
ranges in the experience section are added up, with overlapping jobs merged and "Present" read as
today.
"""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Mapping

from talentforge.ingestion.chunking import DATE_RANGE

_MONTHS = {
    m: i
    for i, m in enumerate(
        ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1
    )
}
_POINT = re.compile(
    r"(?:(?P<mon>[A-Za-z]{3,9})\.?\s+(?P<y1>\d{4})|(?P<mm>\d{1,2})/(?P<y2>\d{4})|(?P<y3>\d{4})"
    r"|(?P<now>Current|Present|Now))",
    re.IGNORECASE,
)
STATED_YEARS = re.compile(
    r"(\d{1,2})\+?\s*(?:years?|yrs?)(?:\s+of)?\s+(?:professional\s+|hands-on\s+|industry\s+)?"
    r"experience",
    re.IGNORECASE,
)
MAX_PLAUSIBLE_YEARS = 50


def _month(m: re.Match[str], *, end: bool, today: dt.date) -> int | None:
    """A date as months since year 0. A bare year is January as a start, December as an end."""
    if m.group("now"):
        return today.year * 12 + today.month
    if m.group("y1"):
        month = _MONTHS.get(m.group("mon")[:3].lower())
        return int(m.group("y1")) * 12 + month if month else None
    if m.group("y2"):
        month = int(m.group("mm"))
        return int(m.group("y2")) * 12 + month if 1 <= month <= 12 else None
    return int(m.group("y3")) * 12 + (12 if end else 1)


def years_from_dates(text: str, today: dt.date | None = None) -> float | None:
    """Total time covered by the date ranges in the text, overlaps merged; None if none."""
    now = today or dt.date.today()
    spans: set[tuple[int, int]] = set()
    for found in DATE_RANGE.finditer(text):
        points = list(_POINT.finditer(found.group(0)))
        if len(points) < 2:
            continue
        start = _month(points[0], end=False, today=now)
        end = _month(points[-1], end=True, today=now)
        if start and end and end >= start:
            spans.add((start, end))
    if not spans:
        return None
    merged: list[list[int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return round(sum(end - start + 1 for start, end in merged) / 12, 1)


def candidate_years(chunks: Iterable[Mapping[str, object]]) -> tuple[float | None, str]:
    """(years, source) from a candidate's chunks; source is 'stated', 'dates' or 'unknown'."""
    items = list(chunks)
    summary = " ".join(str(c["text"]) for c in items if c.get("section") == "summary")
    stated = STATED_YEARS.search(summary)
    if stated and int(stated.group(1)) <= MAX_PLAUSIBLE_YEARS:
        return float(stated.group(1)), "stated"
    experience = "\n".join(str(c["text"]) for c in items if c.get("section") == "experience")
    years = years_from_dates(experience)
    return (years, "dates") if years is not None else (None, "unknown")


def experience_match(
    years: float | None,
    low: int | None,
    high: int | None,
    *,
    penalty_below: float,
    penalty_above: float,
) -> float:
    """1.0 inside the asked range, minus a penalty per year outside it; 0.5 if years unknown."""
    if years is None:
        return 0.5
    if low is not None and years < low:
        return max(0.0, 1.0 - penalty_below * (low - years))
    if high is not None and years > high:
        return max(0.0, 1.0 - penalty_above * (years - high))
    return 1.0


def range_note(years: float | None, low: int | None, high: int | None) -> str:
    """A short label for the UI, e.g. '6 years, above the 1-3 range'."""
    if years is None:
        return "years unknown"
    shown = f"{years:g} year" + ("" if years == 1 else "s")
    if low is None and high is None:
        return shown
    wanted = f"{low}-{high}" if low is not None and high is not None else (
        f"{low}+" if low is not None else f"up to {high}"
    )
    if low is not None and years < low:
        return f"{shown}, below the {wanted} range"
    if high is not None and years > high:
        return f"{shown}, above the {wanted} range"
    return f"{shown}, in the {wanted} range"
