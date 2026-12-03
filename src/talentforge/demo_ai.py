"""The 12 hand-labelled AI-engineer profiles of the golden set (data/demo_ai/).

The golden set has 112 people: the 100 generated resumes (data/synthetic/) and these 12. They are
stored apart because they were made differently: the 100 come from specs written in code, the 12
were written as resumes and labelled by hand (data/demo_ai/golden.json). Setup loads both:
`db.seed` adds these profiles to Postgres and `ingest` indexes their 48 PII-masked passages, so no
extra step is needed. Running this module on its own does both again. Safe to repeat: existing
candidates are kept, and each passage has a stable ID, so it is overwritten, never duplicated.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from sqlalchemy.dialects.postgresql import insert

from talentforge.config import LOG_FORMAT, REPO_ROOT, Settings, get_settings
from talentforge.db.models import Candidate
from talentforge.db.session import get_sessionmaker
from talentforge.security import ACTIVE

logger = logging.getLogger("talentforge.demo_ai")
DATA_DIR = REPO_ROOT / "data" / "demo_ai"
PREFIX = "demo-ai-"


def load(data_dir: Path = DATA_DIR) -> tuple[list[dict[str, Any]], list[Document]]:
    """The profiles and their passages, checked to belong together."""
    profiles = json.loads((data_dir / "profiles.json").read_text(encoding="utf-8"))
    raw = json.loads((data_dir / "chunks.json").read_text(encoding="utf-8"))
    ids = {p["id"] for p in profiles}
    if not all(i.startswith(PREFIX) for i in ids):
        raise ValueError(f"every profile ID must start with {PREFIX!r}")
    chunks = [Document(page_content=c["page_content"], metadata=dict(c["metadata"])) for c in raw]
    owners = {str(c.metadata["candidate_id"]) for c in chunks}
    if owners != ids:
        raise ValueError(f"passages and profiles do not match: {sorted(owners ^ ids)}")
    return profiles, chunks


def add_profiles() -> int:
    """Add the 12 to Postgres (existing rows are kept). Returns how many profiles there are."""
    profiles, _ = load()
    with get_sessionmaker().begin() as db:
        for p in profiles:
            db.execute(insert(Candidate).values(
                id=p["id"], full_name=p["full_name"], email=p.get("email"),
                phone=p.get("phone"), city=p.get("city"), title=p.get("title") or "",
                source_file=p.get("source_file"),
            ).on_conflict_do_nothing(index_elements=["id"]))
    return len(profiles)


def passages(settings: Settings) -> list[Document]:
    """The 48 passages, stamped with this deployment's tenant and status=active."""
    _, chunks = load()
    for chunk in chunks:
        chunk.metadata["tenant_id"] = settings.tenant_id
        chunk.metadata["status"] = ACTIVE
    return chunks


def main() -> int:
    from talentforge.indexing import get_client, get_embeddings, get_store
    from talentforge.indexing.store import ensure_collection, index_chunks
    from talentforge.tls import use_system_trust_store

    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    use_system_trust_store()
    settings = get_settings()
    count = add_profiles()
    client = get_client(settings)
    ensure_collection(client, settings.qdrant_collection, settings.embedding_dim)
    store: QdrantVectorStore = get_store(client, settings.qdrant_collection, get_embeddings())
    written = index_chunks(store, passages(settings))
    logger.info("hand-labelled profiles ready: %d in Postgres, %d passages in %s",
                count, written, settings.qdrant_collection)
    return 0


if __name__ == "__main__":
    sys.exit(main())
