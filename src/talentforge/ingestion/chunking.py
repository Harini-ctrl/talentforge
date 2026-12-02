"""Split a resume into chunks: sections, then job entries, then a size limit.

Our code only marks the structure: a section heading becomes '## section' and the line that starts a
job (a title line just above a date range, or the date line itself) becomes '### job'. LangChain's
MarkdownHeaderTextSplitter cuts on those marks and records them as metadata, and its
RecursiveCharacterTextSplitter caps each piece at 900 characters with 100 overlap. The embedded text
starts with "title | section"; the plain chunk is kept in metadata["text"] as evidence.
"""

from __future__ import annotations

import re

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from talentforge.ingestion.sections import section_of

CHUNK_SIZE = 900
CHUNK_OVERLAP = 100
MIN_SUBSTANCE = 15  # letters and digits left once placeholders are removed
MAX_DATE_LINE = 120
MAX_TITLE_LINE = 70

_MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?"
_DATE = rf"(?:{_MONTH}\s+\d{{4}}|\d{{1,2}}/\d{{4}}|\d{{4}})"
DATE_RANGE = re.compile(rf"{_DATE}\s*(?:-|to)\s*(?:{_DATE}|Current|Present|Now)", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"\[(?:EMAIL|PHONE|URL|NAME)\]")

_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "section"), ("###", "job")], strip_headers=True
)
_size_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def is_title_line(line: str) -> bool:
    """A short line that could be a job title: capitalised, no dates, no full stop, no bullet."""
    s = line.strip()
    return (
        0 < len(s) <= MAX_TITLE_LINE
        and s[0].isupper()
        and not DATE_RANGE.search(s)
        and not s.endswith((".", ",", ";", ":"))
        and not s.startswith(("-", "*"))
    )


def _is_date_line(line: str) -> bool:
    return bool(DATE_RANGE.search(line)) and len(line) < MAX_DATE_LINE


def to_markdown(text: str) -> str:
    """Mark section headings as '##' and job starts as '###' for the markdown header splitter."""
    lines = text.splitlines()
    out: list[str] = []
    section = "header"
    date_line_used: set[int] = set()
    for i, line in enumerate(lines):
        heading = section_of(line)
        if heading is not None:
            section = heading
            out.append(f"## {section}")
            continue
        if section == "experience":
            following = lines[i + 1] if i + 1 < len(lines) else ""
            if is_title_line(line) and _is_date_line(following):
                out.append(f"### {line.strip()}")
                date_line_used.add(i + 1)
                continue
            if _is_date_line(line) and i not in date_line_used:
                out.append(f"### {line.strip()}")
                continue
        out.append(line)
    return "\n".join(out)


def substance(text: str) -> int:
    """How many letters and digits a piece has once placeholders such as [NAME] are removed."""
    return len(re.sub(r"\W+", "", _PLACEHOLDER.sub("", text)))


def chunk_resume(doc: Document) -> list[Document]:
    """Chunks of one masked resume. The header block (name, contacts, title) is not indexed."""
    candidate_id = str(doc.metadata["candidate_id"])
    title = str(doc.metadata.get("title", ""))
    chunks: list[Document] = []
    for part in _header_splitter.split_text(to_markdown(doc.page_content)):
        section = part.metadata.get("section")
        if not section:
            continue
        job = str(part.metadata.get("job", ""))
        body = f"{job}\n{part.page_content}" if job else part.page_content
        prefix = " | ".join(x for x in (title, str(section)) if x)
        for piece in _size_splitter.split_text(body):
            if substance(piece) < MIN_SUBSTANCE:
                continue
            chunks.append(
                Document(
                    page_content=f"{prefix}\n{piece}",
                    metadata={
                        "candidate_id": candidate_id,
                        "chunk_id": f"{candidate_id}:{len(chunks)}",
                        "title": title,
                        "section": str(section),
                        "job": job,
                        "text": piece,
                        "source": str(doc.metadata.get("source", "")),
                    },
                )
            )
    return chunks
