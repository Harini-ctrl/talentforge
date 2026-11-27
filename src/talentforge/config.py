"""Application settings, loaded from environment variables or a local .env file."""

from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "TalentForge"
    environment: str = "local"
    log_level: str = "INFO"

    # Postgres: app data and LangGraph checkpoints.
    database_url: str = "postgresql+psycopg://talentforge:talentforge@localhost:5432/talentforge"

    # Qdrant: vector store. Use a URL for a server/cloud, or a path for embedded local mode.
    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_local_path: str | None = ".qdrant_data"

    # OpenRouter: chat models and Jev decisions.
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Langfuse: tracing.
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"

    # GitHub: read-only signal for technical candidates.
    github_token: SecretStr | None = None


    @property
    def sqlalchemy_url(self) -> str:
        """Database URL with the psycopg v3 driver, whatever prefix the provider hands out."""
        url = self.database_url
        for prefix in ("postgresql://", "postgres://"):
            if url.startswith(prefix):
                return "postgresql+psycopg://" + url[len(prefix) :]
        return url


@lru_cache
def get_settings() -> Settings:
    return Settings()
