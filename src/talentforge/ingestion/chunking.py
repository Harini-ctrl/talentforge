"""Section-aware resume chunking with parent-child links and stable IDs.

A parent is one resume section. A child chunk is a slice of a section small enough to embed.
Retrieval searches children; the parent gives surrounding context for citations.
IDs are derived from content, so re-ingesting the same resume yields the same IDs and
an upsert into Qdrant overwrites instead of duplicating.
"""
import hashlib
import re
from dataclasses import dataclass

from talentforge.ingestion.pii import mask_pii

MAX_CHUNK_CHARS = 700

_SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "profile", "objective", "about me", "professional summary"),
    "experience": (
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "internships",
    ),
    "education": ("education", "academics", "academic background", "qualifications"),
    "skills": ("skills", "technical skills", "key skills", "core competencies", "tech stack"),
    "projects": ("projects", "personal projects", "academic projects", "key projects"),
    "certifications": ("certifications", "certificates", "licenses", "courses"),
    "achievements": ("achievements", "awards", "honors", "publications", "accomplishments"),
}
_HEADING_TO_TYPE = {alias: kind for kind, aliases in _SECTION_ALIASES.items() for alias in aliases}


@dataclass(frozen=True)
class ParentSection:
    parent_id: str
    candidate_id: str
    section_type: str
    source_version: str
    text: str


@dataclass(frozen=True)
class ResumeChunk:
    chunk_id: str
    parent_id: str
    candidate_id: str
    section_type: str
    source_version: str
    ordinal: int
    text: str


@dataclass(frozen=True)
class ChunkedResume:
    source_version: str
    parents: list[ParentSection]
    chunks: list[ResumeChunk]


def _digest(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:32]


def source_version_of(resume_text: str) -> str:
    return hashlib.sha256(resume_text.encode()).hexdigest()[:12]


def _heading_type(line: str) -> str | None:
    key = line.strip().rstrip(":").strip().lower()
    if not key or len(key) > 40:
        return None
    return _HEADING_TO_TYPE.get(key)


def split_sections(text: str) -> list[tuple[str, str]]:
    """Return (section_type, body) pairs. Text before the first heading is 'header'."""
    sections: list[tuple[str, list[str]]] = [("header", [])]
    for line in text.splitlines():
        kind = _heading_type(line)
        if kind is not None:
            sections.append((kind, []))
        else:
            sections[-1][1].append(line)
    result = [(kind, "\n".join(lines).strip()) for kind, lines in sections]
    return [(kind, body) for kind, body in result if body]


def _blocks(body: str) -> list[str]:
    """Split a section into blank-line separated blocks."""
    blocks: list[str] = []
    current: list[str] = []
    for line in body.splitlines():
        if not line.strip():
            if current:
                blocks.append("\n".join(current))
                current = []
        else:
            current.append(line)
    if current:
        blocks.append("\n".join(current))
    return blocks


def _split_long(block: str, limit: int) -> list[str]:
    if len(block) <= limit:
        return [block]
    pieces: list[str] = []
    current = ""
    for unit in re.split(r"(?<=[.!?])\s+|\n", block):
        while len(unit) > limit:  # a single unit with no break points
            cut = unit.rfind(" ", 0, limit)
            cut = cut if cut > 0 else limit
            pieces.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        if current and len(current) + len(unit) + 1 > limit:
            pieces.append(current)
            current = unit
        else:
            current = f"{current} {unit}".strip()
    if current:
        pieces.append(current)
    return [p for p in pieces if p]


def _pack(body: str, limit: int) -> list[str]:
    """Pack consecutive blocks into chunks of at most `limit` characters."""
    chunks: list[str] = []
    current = ""
    for block in (piece for b in _blocks(body) for piece in _split_long(b, limit)):
        if current and len(current) + len(block) + 2 > limit:
            chunks.append(current)
            current = block
        else:
            current = f"{current}\n\n{block}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_resume(
    candidate_id: str,
    resume_text: str,
    *,
    names: list[str] | None = None,
    max_chars: int = MAX_CHUNK_CHARS,
) -> ChunkedResume:
    """Mask PII, split into sections, and chunk each section.

    `source_version` hashes the original text, so any edit to the resume changes every ID.
    """
    version = source_version_of(resume_text)
    masked = mask_pii(resume_text, names=names)
    parents: list[ParentSection] = []
    chunks: list[ResumeChunk] = []
    for index, (section_type, body) in enumerate(split_sections(masked)):
        parent_id = _digest(candidate_id, version, section_type, str(index))
        parents.append(ParentSection(parent_id, candidate_id, section_type, version, body))
        for ordinal, text in enumerate(_pack(body, max_chars)):
            chunk_id = _digest(parent_id, str(ordinal), text)
            chunks.append(
                ResumeChunk(chunk_id, parent_id, candidate_id, section_type, version, ordinal, text)
            )
    return ChunkedResume(version, parents, chunks)
