"""Invite drafter: a cheap model writes the opening of each invite; code checks it; Jev reviews.

Chosen in notebook section 18 (16 drafts per model): Solar mini 4.5 with reasoning off passed
every check first time with the best tone (Jev 3.8 / 4) at $0.00001 a draft; Gemini 2.5 Flash Lite
is the backup. The model is told the role, the company, the interview length and up to two
strengths. It never sees the candidate's name or email, scores, gaps or the interview plan.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_openai import ChatOpenAI

from talentforge.config import Settings
from talentforge.errors import is_credits_error
from talentforge.outreach.checks import InviteDraft, check_draft
from talentforge.outreach.message import InviteContext, footer, render, template_draft, when_text
from talentforge.retrieval.jev import Decision

logger = logging.getLogger(__name__)

MAX_STRENGTHS = 2
LEAK_FLAG = UNSUPPORTED_FLAG = 0.5
DRAFT_PROMPT = """You write the opening of an interview invitation email from a recruiter.
The candidate is in our talent pool; they did not apply for this role.
- Start the body with exactly 'Hi {first_name},' (a placeholder, filled in later).
- Then one or two short paragraphs, under 100 words: why we are reaching out, and an invitation
  to an interview. You may name one or two of the given strengths.
- Write as "we" (the hiring team).
- Do not mention dates, times, scheduling, calendar invites or next steps, and do not ask them
  to reply. No link, phone number, signature or sign-off.
- Never mention scores, rankings, other candidates, skills they lack or what they will be asked.
- Never promise salary, benefits or a job offer. Never mention age, gender, religion, caste,
  marital status, nationality, health or family.
- Subject: under 10 words, with the role title."""

REVIEW_QUESTIONS: dict[str, Any] = {
    "leak": {"type": "noul",
             "criteria": {"true": "Reveals assessment details", "false": "Reveals none"},
             "instructions": "Does the email reveal how the candidate was assessed: scores, "
             "rankings, comparison with other candidates, skills they lack, or the questions "
             "they will be asked?"},
    "unsupported": {"type": "noul",
                    "criteria": {"true": "Makes a specific claim the facts do not support",
                                 "false": "Every specific claim is in the facts"},
                    "instructions": "Does the email make a specific claim or promise that the "
                    "facts do not support, for example salary, benefits, a job offer, a start "
                    "date, a meeting time or place, or experience that is not among the given "
                    "strengths? Ordinary polite phrases such as 'we were impressed by your "
                    "profile' or 'we would love to learn more' are fine."},
    "tone": {"type": "score",
             "criteria": ["0: rude or confusing", "1: cold or unclear", "2: acceptable",
                          "3: clear and professional", "4: clear, warm and professional"],
             "instructions": "How clear, warm and professional is this invitation email?"},
}


class Decider(Protocol):
    def decide(self, state: dict[str, Any], questions: dict[str, Any]) -> Decision: ...


@dataclass(frozen=True)
class CandidateFacts:
    """What the drafter may use about one candidate (no name, email, score or plan)."""

    candidate_id: str
    strengths: list[str]  # scorecard skills that screening scored 3 or more
    flagged: list[str]    # requirements screening found missing or unclear: never named


def facts_text(ctx: InviteContext, strengths: list[str]) -> str:
    """Everything the model is told."""
    return (f"Role: {ctx.role}\nCompany: {ctx.company}\n"
            f"Interview: a {ctx.minutes}-minute video call with the hiring team\n"
            f"Strengths from their resume: {', '.join(strengths[:MAX_STRENGTHS]) or 'none given'}")


def _price(settings: Settings, model: str) -> tuple[float, float]:
    return next((p for name, p in settings.model_prices.items() if model.startswith(name)),
                (0.0, 0.0))


class InviteDrafter:
    """Writes one candidate's invite. Thread-safe; build one per process."""

    def __init__(self, settings: Settings, decider: Decider) -> None:
        if settings.openrouter_api_key is None:
            raise RuntimeError("OPENROUTER_API_KEY is not set (add it to .env)")
        self._settings = settings
        self._decider = decider
        models = [settings.outreach_model, *settings.outreach_backup_models]
        chains = [self._chain(m) for m in models]
        self._runnable: Runnable[Any, Any] = chains[0].with_fallbacks(chains[1:])

    def _chain(self, model: str) -> Runnable[Any, Any]:
        llm = ChatOpenAI(
            model=model,
            base_url=self._settings.openrouter_base_url,
            api_key=self._settings.openrouter_api_key,
            temperature=0.4,
            max_completion_tokens=800,
            timeout=45,
            max_retries=2,
            # hidden reasoning made Solar slow and sometimes hit the length limit (section 18)
            extra_body={"reasoning": {"enabled": False}},
            default_headers={"X-Title": "TalentForge"},
        )
        return llm.with_structured_output(InviteDraft, method="json_schema")

    def _ask(self, ctx: InviteContext, strengths: list[str], fix: list[str],
             usage: list[dict[str, Any]]) -> tuple[InviteDraft | None, str]:
        note = ("\n\nYour last draft had these problems; write a new one without them:\n- "
                + "\n- ".join(fix)) if fix else ""
        messages = [SystemMessage(DRAFT_PROMPT), HumanMessage(facts_text(ctx, strengths) + note)]
        with get_usage_metadata_callback() as callback:
            try:
                out = self._runnable.invoke(messages)
                error = ""
            except Exception as exc:
                if is_credits_error(exc):
                    raise
                out, error = None, f"{type(exc).__name__}: {str(exc)[:150]}"
        for model, counts in callback.usage_metadata.items():
            price_in, price_out = _price(self._settings, model)
            tokens_in, tokens_out = counts["input_tokens"], counts["output_tokens"]
            usage.append({"model": model, "input_tokens": tokens_in, "output_tokens": tokens_out,
                          "cost_usd": tokens_in * price_in / 1e6 + tokens_out * price_out / 1e6})
        return (out if isinstance(out, InviteDraft) else None), error

    def write(self, ctx: InviteContext, facts: CandidateFacts, internal: list[str],
              slot: Any) -> dict[str, Any]:
        """Draft, check, redraft once with the problems, else the template; then Jev reviews.

        Jev's flags go to the recruiter (who approves every send); they do not start a loop."""
        usage: list[dict[str, Any]] = []
        problems: list[str] = []
        first: list[str] = []
        draft: InviteDraft | None = None
        for _ in range(2):
            candidate_draft, error = self._ask(ctx, facts.strengths, problems, usage)
            problems = (check_draft(candidate_draft, facts.flagged, internal)
                        if candidate_draft is not None else [f"no draft ({error})"])
            first = first or problems
            if not problems:
                draft = candidate_draft
                break
        source = usage[-1]["model"] if draft is not None and usage else "template"
        final = draft or template_draft(ctx, facts.strengths)
        subject, message = render(final, "there")
        facts_for_review = (f"{facts_text(ctx, facts.strengths)}\nProposed time: "
                            f"{when_text(slot, ctx.minutes)}\nLink: {ctx.link}")
        email = f"Subject: {subject}\n\n{message}\n\n{footer(ctx, slot)}"
        review = self._decider.decide({"facts": facts_for_review, "email": email},
                                      REVIEW_QUESTIONS)
        answers = review.answers or {}
        leak = (answers.get("leak") or {}).get("noul")
        unsupported = (answers.get("unsupported") or {}).get("noul")
        flags = []
        if draft is None:
            flags.append("Written from the standard template: the model's drafts failed the "
                         "checks.")
        if leak is not None and float(leak) >= LEAK_FLAG:
            flags.append(f"Jev: {float(leak):.0%} likely this reveals how the candidate was "
                         "assessed.")
        if unsupported is not None and float(unsupported) >= UNSUPPORTED_FLAG:
            flags.append(f"Jev: {float(unsupported):.0%} likely this says something that is not "
                         "in the facts.")
        if review.answers is None:
            flags.append("The automatic review did not run; read this one carefully.")
        logger.info("invite for %s: %s, %d flags", facts.candidate_id, source, len(flags))
        return {
            "candidate_id": facts.candidate_id, "subject": final.subject, "body": final.body,
            "source": source, "fixed": first, "flags": flags, "usage": usage,
            "review": {"leak": leak, "unsupported": unsupported,
                       "tone": (answers.get("tone") or {}).get("score")},
            "jev": {"calls": 1, "input_tokens": review.input_tokens,
                    "cost_usd": review.cost_usd, "answered": review.answers is not None},
        }
