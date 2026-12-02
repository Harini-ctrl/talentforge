"""LangGraph's Postgres checkpointer: saves graph state so paused runs survive restarts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver

from talentforge.db.session import psycopg_url


@contextmanager
def checkpointer() -> Iterator[PostgresSaver]:
    """A checkpointer on the configured database."""
    with PostgresSaver.from_conn_string(psycopg_url()) as saver:
        yield saver


def setup_checkpoint_tables() -> None:
    """Create or upgrade LangGraph's checkpoint tables. Safe to run more than once."""
    with checkpointer() as saver:
        saver.setup()
