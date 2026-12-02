"""Resume ingestion: PDF loading, text repair, PII masking and chunking."""

from talentforge.ingestion.chunking import chunk_resume
from talentforge.ingestion.loader import load_resume

__all__ = ["chunk_resume", "load_resume"]
