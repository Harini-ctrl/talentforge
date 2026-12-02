"""The FastAPI app.

Run: uv run python -m uvicorn talentforge.main:app --port 8000
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles

from talentforge.agents.interviewer import Interviewer
from talentforge.agents.jd_analyst import JDAnalyst
from talentforge.agents.reviewer import Reviewer
from talentforge.api.audit import router as audit_router
from talentforge.api.auth import harden, require_auth
from talentforge.api.interview_routes import router as interview_router
from talentforge.api.job_routes import router as job_router
from talentforge.api.outreach_routes import router as outreach_router
from talentforge.api.routes import router
from talentforge.api.screening_routes import router as screening_router
from talentforge.api.search_cache import SearchCache
from talentforge.config import LOG_FORMAT, REPO_ROOT, get_settings
from talentforge.indexing import get_client, get_embeddings, get_store
from talentforge.observability import get_tracing
from talentforge.outreach import InviteDrafter, OutreachDeps, make_sender
from talentforge.retrieval import JevClient, build_retriever
from talentforge.retrieval.discovery import search_kwargs
from talentforge.screening import ScreeningDeps
from talentforge.tls import use_system_trust_store

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Connect to Qdrant, load the embedding model and build the retriever once, at start-up."""
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    use_system_trust_store()
    settings = get_settings()
    client = get_client(settings)
    jev = JevClient(settings)
    store = get_store(client, settings.qdrant_collection, get_embeddings())
    app.state.settings = settings
    app.state.client = client
    app.state.retriever = build_retriever(store, jev, settings)
    app.state.dense_retriever = store.as_retriever(search_kwargs=search_kwargs(settings))
    app.state.jev = jev
    app.state.search_cache = SearchCache()
    app.state.screening = ScreeningDeps(settings, client, get_embeddings(), jev,
                                          reviewer=Reviewer(settings))
    app.state.jd_analyst = JDAnalyst(settings, decider=jev)
    app.state.interviewer = Interviewer(settings)
    app.state.outreach = OutreachDeps(
        settings, InviteDrafter(settings, jev), make_sender(settings)
    )
    logger.info(
        "ready: collection %s, Jev model %s", settings.qdrant_collection, settings.jev_model
    )
    tracing = get_tracing()
    if tracing.enabled:
        logger.info("Langfuse tracing %s", "on" if tracing.check() else "on, but keys not accepted")
    if settings.api_token is None and not settings.api_users:
        logger.error("API_TOKEN and API_USERS are not set: every API request will be refused")
    if any(u.password_hash for u in settings.api_users) and settings.session_secret is None:
        logger.warning("SESSION_SECRET is not set: people are signed out whenever the API "
                       "restarts. Run `python -m talentforge.users secret` to add one.")
    try:
        yield
    finally:
        tracing.shutdown()
        jev.close()
        client.close()


def create_app() -> FastAPI:
    """Build the app with its routes."""
    app = FastAPI(title="TalentForge", version="0.1.0", lifespan=lifespan)
    app.middleware("http")(harden)
    app.include_router(router)  # /api/health is public; its other routes check the token
    guard = [Depends(require_auth)]
    for private in (job_router, screening_router, interview_router, outreach_router,
                    audit_router):
        app.include_router(private, dependencies=guard)
    ui = REPO_ROOT / "frontend" / "dist"
    if ui.is_dir():  # the built UI (in the container); in development Vite serves it on :5173
        app.mount("/", StaticFiles(directory=ui, html=True), name="ui")
    return app


app = create_app()
