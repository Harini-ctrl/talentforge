"""Errors shared across the app, and how to recognise them."""

from __future__ import annotations

CREDITS_MESSAGE = (
    "The model account has run out of credits, so no AI step can run. Add credits on OpenRouter "
    "(openrouter.ai/settings/credits), then try again."
)


class ModelCreditsExhausted(RuntimeError):
    """The model provider refused for lack of credits (HTTP 402). Retrying will not help."""


def is_credits_error(exc: BaseException) -> bool:
    """True if this error, or one it was raised from or grouped with, is a 402 / no credits."""
    seen: set[int] = set()
    stack: list[BaseException] = [exc]
    while stack:
        err = stack.pop()
        if id(err) in seen:
            continue
        seen.add(id(err))
        if isinstance(err, ModelCreditsExhausted):
            return True
        if getattr(err, "status_code", None) == 402:  # openai.APIStatusError and similar
            return True
        text = str(err)
        if "Insufficient credits" in text or "Error code: 402" in text:
            return True
        if isinstance(err, BaseExceptionGroup):
            stack.extend(err.exceptions)
        for linked in (err.__cause__, err.__context__):
            if linked is not None:
                stack.append(linked)
    return False
