"""Load a resume PDF into a LangChain Document: repaired, PII-masked, with its title."""

from __future__ import annotations

import re
from pathlib import Path

from langchain_community.document_loaders import PyMuPDFLoader
from langchain_core.documents import Document

from talentforge.ingestion.cleaning import clean_text
from talentforge.ingestion.pii import mask_pii
from talentforge.ingestion.sections import section_of

_CONTACT_TAG = re.compile(r"\[(?:EMAIL|PHONE|URL)\]")
MAX_TITLE_CHARS = 80


def resume_title(text: str) -> str:
    """The first line that is not a heading, a masked name or a contact line ('' if too long)."""
    for line in text.splitlines():
        s = line.strip().rstrip(":")
        if not s or section_of(s) is not None or s == "[NAME]" or _CONTACT_TAG.search(s):
            continue
        return s if len(s) <= MAX_TITLE_CHARS else ""
    return ""


def load_resume(path: Path, candidate_id: str | None = None) -> Document:
    """Read one PDF with PyMuPDFLoader and return its masked text.

    metadata: candidate_id (the file name without extension unless given), title, source and
    names_masked (a count; the names themselves are not kept).
    """
    pages = PyMuPDFLoader(str(path), mode="single").load()
    text, names_masked = mask_pii(clean_text("\n".join(p.page_content for p in pages)))
    return Document(
        page_content=text,
        metadata={
            "candidate_id": candidate_id or path.stem,
            "title": resume_title(text),
            "source": path.name,
            "names_masked": names_masked,
        },
    )
