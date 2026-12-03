"""Index resumes into Qdrant: load PDFs, mask PII, chunk, embed with bge-small and upload.

Usage: uv run python -m talentforge.ingest [--pdf-dir DIR] [--recreate]
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

from langchain_core.documents import Document

from talentforge.config import LOG_FORMAT, REPO_ROOT, get_settings
from talentforge.demo_ai import passages as demo_passages
from talentforge.indexing import (
    ensure_collection,
    get_client,
    get_embeddings,
    get_store,
    index_chunks,
    recreate_collection,
)
from talentforge.ingestion import chunk_resume, load_resume
from talentforge.security import ACTIVE, looks_like_injection
from talentforge.tls import use_system_trust_store

logger = logging.getLogger("talentforge.ingest")
DEFAULT_PDF_DIR = REPO_ROOT / "data" / "synthetic" / "pdf"


def build_chunks(
    paths: list[Path], tenant_id: str = "default"
) -> tuple[list[Document], list[str]]:
    """Chunks for every readable resume, and the names of the files that were skipped.

    Each chunk is stamped with the tenant and status=active (searches filter on them), and a chunk
    that talks to an AI ("ignore previous instructions") is flagged and logged."""
    chunks: list[Document] = []
    skipped: list[str] = []
    for path in paths:
        try:
            doc_chunks = chunk_resume(load_resume(path))
        except Exception:  # one unreadable file must not stop the whole batch
            logger.exception("could not read %s; skipped", path.name)
            skipped.append(path.name)
            continue
        if not doc_chunks:
            logger.warning("%s has no usable text; skipped", path.name)
            skipped.append(path.name)
            continue
        for chunk in doc_chunks:
            chunk.metadata["tenant_id"] = tenant_id
            chunk.metadata["status"] = ACTIVE
            if looks_like_injection(str(chunk.metadata.get("text", ""))):
                chunk.metadata["flagged"] = "instruction"
                logger.warning("%s looks like an instruction to an AI; flagged",
                               chunk.metadata["chunk_id"])
        chunks.extend(doc_chunks)
    return chunks, skipped


def main(argv: list[str] | None = None) -> int:
    """Index every PDF in the folder, plus the 12 hand-labelled profiles, into the collection."""
    parser = argparse.ArgumentParser(description="Index resume PDFs into Qdrant.")
    parser.add_argument("--pdf-dir", type=Path, default=DEFAULT_PDF_DIR)
    parser.add_argument(
        "--recreate", action="store_true", help="delete the collection first and build it again"
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    use_system_trust_store()
    settings = get_settings()
    start = time.perf_counter()

    paths = sorted(args.pdf_dir.glob("*.pdf"))
    if not paths:
        logger.error("no PDFs in %s", args.pdf_dir)
        return 1
    chunks, skipped = build_chunks(paths, settings.tenant_id)

    client = get_client(settings)
    name = settings.qdrant_collection
    if args.recreate:
        recreate_collection(client, name, settings.embedding_dim)
    else:
        ensure_collection(client, name, settings.embedding_dim)
    store = get_store(client, name, get_embeddings())
    written = index_chunks(store, chunks)
    # the 12 hand-labelled profiles of the golden set, so a rebuild never drops them
    written += index_chunks(store, demo_passages(settings))
    logger.info(
        "indexed %d chunks from %d resumes (%d skipped) into %s, which now holds %d points; %.1fs",
        written, len(paths) - len(skipped), len(skipped), name, client.count(name).count,
        time.perf_counter() - start,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
