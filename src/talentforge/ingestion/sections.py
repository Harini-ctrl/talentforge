"""Resume section headings, and the section each heading belongs to."""

from __future__ import annotations

_HEADINGS: dict[str, list[str]] = {
    "summary": ["summary", "professional summary", "profile", "objective", "career objective",
                "professional overview", "career focus", "executive summary"],
    "skills": ["skills", "technical skills", "key skills", "core skills", "core qualifications",
               "highlights"],
    "experience": ["experience", "professional experience", "work experience", "work history",
                   "employment history"],
    "education": ["education", "education and training", "certifications", "credentials"],
    "accomplishments": ["accomplishments", "achievements", "awards"],
    "other": ["additional information", "interests", "languages", "projects"],
}
SECTION_OF: dict[str, str] = {
    heading: section for section, headings in _HEADINGS.items() for heading in headings
}


def section_of(line: str) -> str | None:
    """The section a heading line starts, or None if the line is not a heading."""
    return SECTION_OF.get(line.strip().rstrip(":").lower())
