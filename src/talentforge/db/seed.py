"""Set up the database: run migrations, create LangGraph's tables, load the 112 golden-set
candidates (100 generated, 12 hand-labelled).

Usage: uv run python -m talentforge.db.seed
Safe to run again: candidates are upserted by id.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from alembic import command
from alembic.config import Config
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from talentforge.config import LOG_FORMAT, REPO_ROOT
from talentforge.db.checkpoints import setup_checkpoint_tables
from talentforge.db.models import Candidate
from talentforge.db.session import get_sessionmaker
from talentforge.tls import use_system_trust_store

logger = logging.getLogger("talentforge.db.seed")
SPECS = REPO_ROOT / "data" / "synthetic" / "specs.json"


def migrate() -> None:
    """alembic upgrade head."""
    command.upgrade(Config(str(REPO_ROOT / "alembic.ini")), "head")


def candidate_rows(specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Synthetic specs -> candidates rows."""
    return [
        {
            "id": s["candidate_id"],
            "full_name": s["name"],
            "email": s["email"],
            "phone": s["phone"],
            "city": s["city"],
            "title": s["title"],
            "source_file": f"{s['candidate_id']}.pdf",
        }
        for s in specs
    ]


def load_candidates(path: Path = SPECS) -> int:
    """Upsert every synthetic candidate; returns how many rows the table holds."""
    rows = candidate_rows(json.loads(path.read_text(encoding="utf-8")))
    stmt = insert(Candidate).values(rows)
    stmt = stmt.on_conflict_do_update(
        index_elements=[Candidate.id],
        set_={c: stmt.excluded[c] for c in ("full_name", "email", "phone", "city", "title",
                                            "source_file")} | {"updated_at": func.now()},
    )
    with get_sessionmaker().begin() as session:
        session.execute(stmt)
        return int(session.scalar(select(func.count()).select_from(Candidate)) or 0)


def get_count() -> int:
    with get_sessionmaker()() as session:
        return int(session.scalar(select(func.count()).select_from(Candidate)) or 0)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    use_system_trust_store()
    migrate()
    setup_checkpoint_tables()
    load_candidates()
    from talentforge.demo_ai import add_profiles  # the 12 hand-labelled profiles

    add_profiles()
    total = int(get_count())
    logger.info("database ready: migrations at head, checkpoint tables, %d candidates", total)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
