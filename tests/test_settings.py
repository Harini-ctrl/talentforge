import pytest

from talentforge.config import Settings


@pytest.mark.parametrize(
    "raw",
    [
        "postgresql://u:p@host/db?sslmode=require",
        "postgres://u:p@host/db?sslmode=require",
        "postgresql+psycopg://u:p@host/db?sslmode=require",
    ],
)
def test_database_url_is_normalised_to_psycopg(raw: str) -> None:
    settings = Settings(database_url=raw)
    assert settings.sqlalchemy_url == "postgresql+psycopg://u:p@host/db?sslmode=require"


def test_non_postgres_url_is_left_alone() -> None:
    assert Settings(database_url="sqlite://").sqlalchemy_url == "sqlite://"
