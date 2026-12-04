"""Settings, read from environment variables and the repository's `.env` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"

Role = Literal["viewer", "recruiter", "admin"]


class ApiUser(BaseModel):
    """One person who may use the API. viewer reads; recruiter also runs and approves; admin also
    reads the audit log. A person signs in to the UI with a password (stored only as the hash from
    `python -m talentforge.users set`), and scripts may use a bearer token; either is optional."""

    name: str
    role: Role = "recruiter"
    token: SecretStr | None = None
    password_hash: SecretStr | None = None


class Settings(BaseSettings):
    """Runtime settings. Secrets are `SecretStr`, so they are never printed by accident."""

    model_config = SettingsConfigDict(
        env_file=(str(REPO_ROOT / ".env"), ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    openrouter_api_key: SecretStr | None = None

    database_url: SecretStr | None = None

    # API login. Every /api route except /api/health and /api/auth/login needs
    # "Authorization: Bearer <token>": a session token from signing in with a username and password,
    # or a fixed token. API_USERS lists each person with a role (JSON list, see .env.example), so
    # the audit log says who did what. API_TOKEN is the owner's fixed token and has the admin role.
    # With no user or token set the API refuses everything (fail closed).
    api_token: SecretStr | None = None
    api_users: list[ApiUser] = []
    # Signs session tokens. Set it so sign-ins survive a restart; changing it signs everyone out.
    session_secret: SecretStr | None = None
    session_hours: float = Field(default=8.0, gt=0, le=24 * 30)
    auth_max_failures: int = 10  # wrong tokens or passwords inside the window, then 429
    auth_window_seconds: int = 300
    max_body_bytes: int = 1_000_000
    # Only behind a reverse proxy you control: take the client address from X-Forwarded-For.
    trust_forwarded_for: bool = False

    # Limits on actions that call paid models: per user, per hour. An action not listed is not
    # limited. A job whose model spend has reached the cap gets no more paid actions.
    action_limits_per_hour: dict[str, int] = {
        "job.create": 30, "job.search": 60, "discover": 60, "screening.start": 20,
        "screening.resume": 20, "interview.create": 40, "outreach.start": 20,
        "outreach.resume": 20,
    }
    job_cost_cap_usd: float = 1.0

    # Langfuse tracing (optional; with no keys the app runs untraced).
    tracing_enabled: bool = True
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str | None = None

    # Tenant and status filter on every resume search. Chunks must carry metadata.tenant_id and
    # metadata.status="active" (written by ingest), so turn this on only after `ingest --recreate`.
    tenant_id: str = "default"
    qdrant_scope_filter: bool = False

    qdrant_url: str | None = None
    qdrant_api_key: SecretStr | None = None
    qdrant_port: int = 443  # used when QDRANT_URL has no port; 6333 is blocked on some networks
    qdrant_collection: str = "resume_chunks_v2"
    qdrant_timeout_seconds: int = 60

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    decisions_url: str = "https://openrouter.ai/api/alpha/decisions"
    jev_model: str = "typesafe/jev-1.14"
    jev_timeout_seconds: float = 60.0
    jev_retries: int = 4
    jev_workers: int = 8

    discovery_chunk_pool: int = 200
    discovery_rescore_top: int = 20
    discovery_jev_weight: float = 0.7

    # Ranking v2 (scorecard searches): weights of the final score, experience penalties per year
    # outside the asked range, and the score under which the result says "no strong match".
    rank_weight_must: float = 0.35
    rank_weight_fit: float = 0.25
    rank_weight_experience: float = 0.25
    rank_weight_dense: float = 0.15
    experience_penalty_below: float = 0.34
    experience_penalty_above: float = 0.25
    abstain_below: float = 0.5
    max_must_checks: int = 8

    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_timeout_seconds: float = 60.0
    jd_model: str = "google/gemini-2.5-flash-lite"
    jd_backup_models: list[str] = ["nvidia/nemotron-3.5-super-vl:free"]
    # Interview agent (tool calling over the MCP server). Chosen in notebook section 15: Solar was
    # the cheapest and fastest with the most specific questions; DeepSeek 0731 is a pinned backup.
    interview_model: str = "upstage/solar-mini-4-5"
    interview_backup_models: list[str] = ["deepseek/deepseek-v4-flash-0731"]
    # How the Interview agent reaches our MCP server: "stdio" starts it as its own process,
    # "memory" runs the same server in-process (needed on 512 MB hosts), "auto" picks memory on
    # Render and stdio elsewhere.
    mcp_transport: Literal["auto", "stdio", "memory"] = "auto"
    # Outreach (notebook section 18): Solar wrote the warmest invites (Jev tone 3.8 / 4) at a
    # seventh of Gemini's cost; Gemini is the backup. Sending is a dry run: each message, with its
    # calendar invite, is written to the outbox folder and nothing is emailed.
    outreach_model: str = "upstage/solar-mini-4-5"
    outreach_backup_models: list[str] = ["google/gemini-2.5-flash-lite"]
    company_name: str = "TalentForge"
    recruiter_name: str = "TalentForge Hiring Team"
    recruiter_email: str = "hiring@example.com"
    interview_link: str = "https://meet.example.com/talentforge-interview"
    interview_timezone: str = "Asia/Kolkata"
    outbox_dir: Path = REPO_ROOT / "data" / "outbox"
    # Email. dry_run (default) writes .eml files to the outbox; smtp really sends, after the
    # recruiter's approval, through the idempotent sends ledger. EMAIL_REDIRECT_TO sends every
    # invite to one test inbox (use it with the fictional candidates); EMAIL_ALLOWED_RECIPIENTS
    # refuses any other address.
    email_mode: Literal["dry_run", "smtp"] = "dry_run"
    smtp_host: str | None = None
    smtp_port: int = 587
    smtp_ssl: bool = False  # True for port 465 (SSL); False uses STARTTLS (port 587)
    smtp_username: str | None = None
    smtp_password: SecretStr | None = None
    smtp_timeout_seconds: float = 20.0
    email_redirect_to: str | None = None
    email_allowed_recipients: list[str] = []
    # $ per million tokens (input, output), for the usage ledger. Jev reports its own cost.
    model_prices: dict[str, tuple[float, float]] = {
        "google/gemini-2.5-flash-lite": (0.10, 0.40),
        "nvidia/nemotron-3.5-super-vl:free": (0.0, 0.0),
        "upstage/solar-mini-4-5": (0.01, 0.04),
        "deepseek/deepseek-v4-flash-0731": (0.0456, 0.27),
    }


@lru_cache
def get_settings() -> Settings:
    """The settings, loaded once per process."""
    return Settings()
