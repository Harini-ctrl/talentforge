"""Langfuse tracing for the LangChain and LangGraph runs.

`traced("screening", session_id=job_id)` returns a LangChain run config (callbacks, run name,
tags). Pass it to `invoke`. Every graph node, model call and tool call then shows up as one trace
in Langfuse, with token counts and cost. Emails and phone numbers are redacted before anything
leaves the process. Tracing is optional and fails open: with no keys, or if Langfuse cannot be
reached, the app runs normally and untraced.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from typing import Any

from langchain_core.runnables import RunnableConfig

from talentforge.config import Settings, get_settings
from talentforge.security import redact_deep

logger = logging.getLogger(__name__)


def _mask(*, data: Any, **_: Any) -> Any:
    return redact_deep(data)


class Tracing:
    """One Langfuse client for the process (or none)."""

    def __init__(self, settings: Settings) -> None:
        self._client: Any = None
        self._public_key = ""
        public, secret = settings.langfuse_public_key, settings.langfuse_secret_key
        if not (settings.tracing_enabled and public and secret and settings.langfuse_host):
            logger.info("tracing is off (no Langfuse keys, or TRACING_ENABLED=false)")
            return
        try:
            from langfuse import Langfuse

            self._public_key = public.get_secret_value()
            self._client = Langfuse(
                public_key=self._public_key, secret_key=secret.get_secret_value(),
                host=settings.langfuse_host, mask=_mask, environment="talentforge",
            )
        except Exception:
            logger.warning("Langfuse could not start; running untraced", exc_info=True)
            self._client = None

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def check(self) -> bool:
        """True if Langfuse accepts our keys (one network call; used at start-up)."""
        if self._client is None:
            return False
        try:
            return bool(self._client.auth_check())
        except Exception:
            logger.warning("Langfuse is not reachable; traces may be lost", exc_info=True)
            return False

    def config(self, name: str, *, session_id: str | None = None,
               tags: list[str] | None = None) -> RunnableConfig:
        """A run config that traces this run under `name`. Empty when tracing is off."""
        if self._client is None:
            return {}
        try:
            from langfuse.langchain import CallbackHandler

            metadata: dict[str, Any] = {"langfuse_tags": ["talentforge", *(tags or [])]}
            if session_id:
                metadata["langfuse_session_id"] = session_id
            return {"callbacks": [CallbackHandler(public_key=self._public_key)],
                    "run_name": name, "metadata": metadata}
        except Exception:
            logger.warning("could not create a Langfuse handler", exc_info=True)
            return {}

    def flush(self) -> None:
        """Send queued traces now (called when a run pauses or ends)."""
        if self._client is not None:
            try:
                self._client.flush()
            except Exception:
                logger.warning("Langfuse flush failed", exc_info=True)

    def shutdown(self) -> None:
        if self._client is not None:
            try:
                self._client.shutdown()
            except Exception:
                logger.warning("Langfuse shutdown failed", exc_info=True)


class Observation:
    """A handle on one traced operation. `config` goes to `invoke`, so every LangChain step nests
    under this span; `output` is shown as the trace's output. Both are harmless when tracing is
    off."""

    def __init__(self, span: Any = None, config: RunnableConfig | None = None) -> None:
        self._span = span
        self.config: RunnableConfig = config or {}
        self.output: Any = None

    def _finish(self, error: BaseException | None) -> None:
        if self._span is None:
            return
        try:
            if error is None:
                self._span.update(output=self.output)
            else:
                self._span.update(output=self.output, level="ERROR",
                                  status_message=f"{type(error).__name__}: {str(error)[:300]}")
        except Exception:
            logger.warning("could not record the trace output", exc_info=True)


@contextmanager
def observe(name: str, *, input: Any, session_id: str | None = None,
            tags: list[str] | None = None, kind: str = "chain") -> Iterator[Observation]:
    """One readable trace per operation: a top-level span named `name` with a short `input` and
    the `output` you set on the handle; the LangChain/LangGraph steps nest under it.

        with observe("jd_analyst", input={"job_description": text}) as obs:
            card = chain.invoke(messages, config=obs.config)
            obs.output = {"role": card.role_title, ...}

    Tracing fails open: if Langfuse is off or fails, the body still runs, untraced. Emails, phone
    numbers and personal fields are masked by the client before anything is sent.
    """
    tracing = get_tracing()
    stack = ExitStack()
    handle = Observation()
    client, public_key = tracing._client, tracing._public_key
    if client is not None:
        try:
            from langfuse import propagate_attributes
            from langfuse.langchain import CallbackHandler

            stack.enter_context(propagate_attributes(
                session_id=session_id, tags=["talentforge", *(tags or [])], trace_name=name))
            span = stack.enter_context(client.start_as_current_observation(
                name=name, as_type=kind, input=input))
            handle = Observation(span, {"callbacks": [CallbackHandler(public_key=public_key)]})
        except Exception:
            logger.warning("could not start the trace %s; running untraced", name, exc_info=True)
            stack.close()
            stack = ExitStack()
            handle = Observation()
    try:
        with stack:
            try:
                yield handle
            except BaseException as exc:
                handle._finish(exc)
                raise
            handle._finish(None)
    finally:
        tracing.flush()


@lru_cache
def get_tracing() -> Tracing:
    """The process-wide tracer."""
    return Tracing(get_settings())


def traced(name: str, *, session_id: str | None = None,
           tags: list[str] | None = None) -> RunnableConfig:
    """Shortcut for `get_tracing().config(...)`."""
    return get_tracing().config(name, session_id=session_id, tags=tags)


def merge(base: RunnableConfig, extra: RunnableConfig) -> RunnableConfig:
    """Combine two run configs: callbacks are joined, other keys of `extra` win."""
    out: dict[str, Any] = {**base, **extra}
    callbacks = [*(base.get("callbacks") or []), *(extra.get("callbacks") or [])]  # type: ignore[misc]
    if callbacks:
        out["callbacks"] = callbacks
    return out  # type: ignore[return-value]
