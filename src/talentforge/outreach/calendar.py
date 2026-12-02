"""The calendar invite (.ics, RFC 5545) attached to each email, built with `icalendar`."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from icalendar import Calendar, Event, vCalAddress, vText


def build_ics(
    *,
    uid: str,
    start: datetime,
    minutes: int,
    summary: str,
    description: str,
    location: str,
    organizer: tuple[str, str],
    attendee: tuple[str, str],
) -> str:
    """One event with METHOD:REQUEST. Times are in UTC, so no VTIMEZONE block is needed; the
    UID is stable for one invite, so a calendar updates the event instead of adding another."""
    cal = Calendar()
    cal.add("prodid", "-//TalentForge//Outreach//EN")
    cal.add("version", "2.0")
    cal.add("method", "REQUEST")
    event = Event()
    event.add("uid", uid)
    event.add("dtstamp", datetime.now(UTC))
    event.add("dtstart", start.astimezone(UTC))
    event.add("dtend", (start + timedelta(minutes=minutes)).astimezone(UTC))
    event.add("summary", summary)
    event.add("description", description)
    event.add("location", location)
    event.add("sequence", 0)
    event.add("status", "CONFIRMED")
    org = vCalAddress(f"mailto:{organizer[1]}")
    org.params["cn"] = vText(organizer[0])
    event["organizer"] = org
    att = vCalAddress(f"mailto:{attendee[1]}")
    for key, value in (("cn", attendee[0]), ("role", "REQ-PARTICIPANT"),
                       ("partstat", "NEEDS-ACTION"), ("rsvp", "TRUE")):
        att.params[key] = vText(value)
    event.add("attendee", att)
    cal.add_component(event)
    return str(cal.to_ical().decode("utf-8"))
