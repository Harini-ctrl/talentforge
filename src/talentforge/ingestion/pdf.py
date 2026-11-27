"""Extract plain text from a resume PDF."""
import pymupdf


class PdfExtractionError(ValueError):
    """The file is not a readable PDF or contains no extractable text."""


def extract_pdf_text(data: bytes) -> str:
    try:
        # PyMuPDF ships no type hints for Document.
        with pymupdf.open(stream=data, filetype="pdf") as doc:  # type: ignore[no-untyped-call]
            pages = [page.get_text("text") for page in doc]
    except Exception as exc:  # pymupdf raises several unrelated types on bad input
        raise PdfExtractionError("Could not read the PDF") from exc
    text = "\n".join(pages).strip()
    if not text:
        raise PdfExtractionError("The PDF has no extractable text (scanned image?)")
    return text
