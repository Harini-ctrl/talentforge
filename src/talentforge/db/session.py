"""Database connections. DATABASE_URL may use postgresql:// or postgresql+psycopg://."""

from __future__ import annotations

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from talentforge.config import Settings, get_settings

_PREFIXES = ("postgresql+psycopg://", "postgresql://", "postgres://")


def _raw_url(settings: Settings) -> str:
    if settings.database_url is None:
        raise RuntimeError("DATABASE_URL is not set (add it to .env)")
    url = settings.database_url.get_secret_value()
    for prefix in _PREFIXES:
        if url.startswith(prefix):
            return url[len(prefix):]
    raise RuntimeError("DATABASE_URL must start with postgresql://")


def sqlalchemy_url(settings: Settings | None = None) -> str:
    """The URL for SQLAlchemy, with the psycopg 3 driver."""
    return "postgresql+psycopg://" + _raw_url(settings or get_settings())


def psycopg_url(settings: Settings | None = None) -> str:
    """The plain libpq URL, for psycopg and the LangGraph checkpointer."""
    return "postgresql://" + _raw_url(settings or get_settings())


@lru_cache
def get_engine() -> Engine:
    """One engine per process. pool_pre_ping handles Neon closing idle connections."""
    return create_engine(sqlalchemy_url(), pool_pre_ping=True, pool_size=5, max_overflow=5)


@lru_cache
def get_sessionmaker() -> sessionmaker[Session]:
    """Sessions bound to the engine; objects stay readable after commit."""
    return sessionmaker(get_engine(), expire_on_commit=False)
