import pymupdf
import pytest

from talentforge.ingestion.chunking import chunk_resume, split_sections
from talentforge.ingestion.pdf import PdfExtractionError, extract_pdf_text
from talentforge.ingestion.pii import mask_pii

RESUME = """Asha Rao
asha.rao@example.com | +91 98765 43210
https://github.com/asharao | linkedin.com/in/asharao

Summary
Backend engineer with 5 years of Python.

Experience
Senior Engineer, Acme (2019-2023)
- Built a FastAPI service handling 2k rps.
- Cut p95 latency by 40%.

Skills
Python, PostgreSQL, Docker
"""


def test_mask_pii_replaces_contacts_and_names() -> None:
    out = mask_pii(RESUME, names=["Asha Rao"])
    assert "asha.rao@example.com" not in out
    assert "98765" not in out
    assert "github.com/asharao" not in out
    assert "Asha" not in out and "Rao" not in out
    for token in ("[EMAIL]", "[PHONE]", "[URL]", "[NAME]"):
        assert token in out


def test_mask_pii_keeps_date_ranges_and_short_numbers() -> None:
    out = mask_pii("Acme (2019-2023), 2k rps, 40% faster")
    assert out == "Acme (2019-2023), 2k rps, 40% faster"


def test_split_sections_finds_headings() -> None:
    kinds = [kind for kind, _ in split_sections(RESUME)]
    assert kinds == ["header", "summary", "experience", "skills"]


def test_chunks_are_masked_and_linked_to_parents() -> None:
    result = chunk_resume("cand1", RESUME, names=["Asha Rao"])
    parent_ids = {p.parent_id for p in result.parents}
    assert result.chunks
    for chunk in result.chunks:
        assert chunk.parent_id in parent_ids
        assert chunk.candidate_id == "cand1"
        assert chunk.source_version == result.source_version
        assert "example.com" not in chunk.text and "Asha" not in chunk.text
    assert {c.section_type for c in result.chunks} >= {"experience", "skills"}


def test_ids_are_stable_and_change_with_content() -> None:
    first = chunk_resume("cand1", RESUME, names=["Asha Rao"])
    again = chunk_resume("cand1", RESUME, names=["Asha Rao"])
    edited = chunk_resume("cand1", RESUME + "\nProjects\nA new project.\n", names=["Asha Rao"])
    other = chunk_resume("cand2", RESUME, names=["Asha Rao"])
    ids = [c.chunk_id for c in first.chunks]
    assert ids == [c.chunk_id for c in again.chunks]
    assert len(ids) == len(set(ids))
    assert edited.source_version != first.source_version
    assert not set(ids) & {c.chunk_id for c in edited.chunks}
    assert not set(ids) & {c.chunk_id for c in other.chunks}


def test_long_sections_are_split_within_limit() -> None:
    body = "Experience\n" + " ".join(f"Sentence number {i} about work." for i in range(80))
    result = chunk_resume("c", body, max_chars=200)
    assert len(result.chunks) > 1
    assert all(len(c.text) <= 200 for c in result.chunks)
    assert len({c.parent_id for c in result.chunks}) == 1


def test_text_without_headings_is_still_chunked() -> None:
    result = chunk_resume("c", "Just a plain paragraph about Python work.")
    assert [c.section_type for c in result.chunks] == ["header"]


def _pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


def test_extract_pdf_text_reads_text() -> None:
    assert "Python engineer" in extract_pdf_text(_pdf_bytes("Python engineer"))


def test_extract_pdf_text_rejects_empty_and_invalid() -> None:
    with pytest.raises(PdfExtractionError):
        extract_pdf_text(_pdf_bytes(""))
    with pytest.raises(PdfExtractionError):
        extract_pdf_text(b"not a pdf")
