"""Engine and session management."""

from collections.abc import Iterator
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from talentforge.config import get_settings


@lru_cache
def get_engine() -> Engine:
    # pool_pre_ping recovers from connections that a serverless Postgres closed while idle.
    return create_engine(get_settings().sqlalchemy_url, pool_pre_ping=True)


@lru_cache
def _session_factory() -> sessionmaker[Session]:
    return sessionmaker(bind=get_engine(), expire_on_commit=False)


def get_session() -> Iterator[Session]:
    """FastAPI dependency: one session per request, committed by the route."""
    with _session_factory()() as session:
        yield session
