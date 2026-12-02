"""Interview times, worked out in code (no model involved). Measured in notebook section 18.

Weekdays, 10:00-17:00 in the interview time zone, never over lunch, at least 24 hours ahead, and
15 minutes clear of any interview already booked (the sends ledger is the calendar of record).
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

DAY_START, DAY_END = time(10, 0), time(17, 0)
LUNCH = (time(13, 0), time(14, 0))
BUFFER = timedelta(minutes=15)
MIN_NOTICE = timedelta(hours=24)
STEP = timedelta(minutes=15)
WORKING_DAYS = 5
MAX_SLOTS = 20


def round_up(t: datetime) -> datetime:
    """Up to the next quarter hour."""
    base = t.replace(minute=0, second=0, microsecond=0)
    return base + STEP * -((-(t - base)) // STEP)


def free_slots(
    first_day: date,
    minutes: int,
    booked: list[tuple[datetime, datetime]],
    now: datetime,
    tz: ZoneInfo,
    working_days: int = WORKING_DAYS,
    limit: int = MAX_SLOTS,
) -> list[datetime]:
    """Free interview start times from `first_day` on, earliest first."""
    length, seen = timedelta(minutes=minutes), 0
    out: list[datetime] = []
    day = max(first_day, (now + MIN_NOTICE).astimezone(tz).date())  # too-soon days do not count
    while seen < working_days and len(out) < limit:
        if day.weekday() < 5:
            seen += 1
            lunch = (datetime.combine(day, LUNCH[0], tz), datetime.combine(day, LUNCH[1], tz))
            blockers = [lunch, *((a - BUFFER, b + BUFFER) for a, b in booked)]
            end_of_day = datetime.combine(day, DAY_END, tz)
            earliest = (now + MIN_NOTICE).astimezone(tz)
            t = round_up(max(datetime.combine(day, DAY_START, tz), earliest))
            while t + length <= end_of_day and len(out) < limit:
                hit = next((b for a, b in blockers if t < b and a < t + length), None)
                if hit is not None:
                    t = round_up(hit.astimezone(tz))
                    continue
                out.append(t)
                t += length + BUFFER
        day += timedelta(days=1)
    return out
