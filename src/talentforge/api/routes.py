"""HTTP routes for the UI."""

from __future__ import annotations

import logging
from dataclasses import asdict
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from qdrant_client import QdrantClient

from talentforge.api import auth
from talentforge.api.audit import authorize, record_sign_in
from talentforge.api.auth import Principal, require_auth
from talentforge.api.schemas import (
    DiscoverRequest,
    DiscoverResponse,
    HealthResponse,
    LoginRequest,
    LoginResponse,
)
from talentforge.errors import CREDITS_MESSAGE, is_credits_error
from talentforge.retrieval import find_candidates

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

MAX_CANDIDATES_COUNTED = 1000


def count_candidates(client: QdrantClient, collection: str) -> int | None:
    """How many different candidates have chunks in the collection; None if it cannot be counted."""
    try:
        facet = client.facet(
            collection, key="metadata.candidate_id", limit=MAX_CANDIDATES_COUNTED
        )
    except Exception:  # the count is informational; a failure must not break the health check
        logger.warning("could not count candidates", exc_info=True)
        return None
    return len(facet.hits)


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Check that the vector store answers, and report what is indexed."""
    state = request.app.state
    collection = state.settings.qdrant_collection
    try:
        chunks = state.client.count(collection).count
    except Exception as exc:
        logger.exception("vector store health check failed")
        raise HTTPException(status_code=503, detail="The vector store is unreachable") from exc
    return HealthResponse(
        status="ok",
        collection=collection,
        chunks=chunks,
        candidates=count_candidates(state.client, collection),
        jev_model=state.settings.jev_model,
        rescore_top=state.settings.discovery_rescore_top,
    )


@router.get("/auth/check")
def auth_check(principal: Annotated[Principal, Depends(require_auth)]) -> dict[str, Any]:
    """200 if the bearer token is right; the UI uses it to sign in and show who is signed in."""
    return {"ok": True, "user": principal.name, "role": principal.role}


@router.post("/auth/login", response_model=LoginResponse)
async def login(body: LoginRequest, request: Request) -> LoginResponse:
    """Sign in with a username and password; every try is written to the audit log."""
    client = auth.client_address(request)
    try:
        principal, token, expires = await run_in_threadpool(
            auth.login, body.username, body.password, client)
    except HTTPException as exc:
        if exc.status_code in (401, 429):
            await run_in_threadpool(record_sign_in, body.username, client, exc.status_code)
        raise
    try:
        await run_in_threadpool(record_sign_in, principal.name, client, 200)
    except Exception as exc:  # no session without an audit row (fail closed)
        logger.exception("could not audit the sign-in of %s; refusing", principal.name)
        raise HTTPException(status_code=503, detail="The audit log is unavailable, so sign-in "
                            "was refused. Try again shortly.") from exc
    return LoginResponse(token=token, user=principal.name, role=principal.role,
                         expires_at=expires)


@router.post("/auth/logout")
def logout(request: Request,
           principal: Annotated[Principal, Depends(require_auth)]) -> dict[str, Any]:
    """End this session now (a fixed API token cannot be ended this way)."""
    token = auth.bearer(request)
    if token and token.startswith(auth.SESSION_PREFIX):
        auth.revoke(token)
    return {"ok": True, "user": principal.name}


@router.post("/discover", response_model=DiscoverResponse,
             dependencies=[authorize("discover")])
def discover(body: DiscoverRequest, request: Request) -> DiscoverResponse:
    """Dense search for the role, then Jev rescoring of the top candidates."""
    try:
        result = find_candidates(request.app.state.retriever, body.query.strip(), limit=body.limit)
    except Exception as exc:
        logger.exception("discovery failed")
        if is_credits_error(exc):
            raise HTTPException(status_code=503, detail=CREDITS_MESSAGE) from exc
        raise HTTPException(status_code=503, detail="Search failed. Please try again.") from exc
    return DiscoverResponse.model_validate(asdict(result))
