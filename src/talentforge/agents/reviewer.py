"""The screening Reviewer agent: checks the workers' results and sends unclear ones back.

After the screening workers finish, the reviewer looks at every requirement that came back
"needs review" or "not enough evidence" and, for the most important ones, writes a better way to
search the resume: a new search phrase and a few alternative names (for example, Docker ->
"containerised services, Dockerfile, container images"). A worker then searches and judges that
requirement again. The graph keeps whichever result is better, and the loop runs at most once.

The model sees only the role, the requirement and the worker's reason, never resume text, so text
in a resume cannot steer it. If the model fails, a rule in code writes the phrase instead.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from langchain_core.callbacks import get_usage_metadata_callback
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from talentforge.config import Settings

logger = logging.getLogger(__name__)

MAX_PHRASE_CHARS = 120
MAX_ALIASES = 4

SYSTEM_PROMPT = """You review the work of resume-screening workers. For each requirement below,
a worker searched one candidate's resume and could not find clear proof. Write a better way to
search for it: a short search phrase describing how the skill would appear in real work, and up to
4 other names people use for it (abbreviations, tools, related wording). Do not change what the
requirement means and do not invent unrelated skills. Answer for every item, using its id."""


class Retry(BaseModel):
    id: int = Field(description="The item id, as given")
    search_phrase: str = Field(description="How this skill would be described in real work, "
                               "under 15 words")
    aliases: list[str] = Field(default_factory=list,
                               description="Up to 4 other names for the same skill")
    why: str = Field(default="", description="One short sentence: why this search may find it")


class ReviewPlan(BaseModel):
    retries: list[Retry]


@dataclass
class Proposal:
    phrase: str
    aliases: list[str]
    why: str
    source: str  # the model's name, or "rule"


@dataclass
class ReviewResult:
    proposals: dict[int, Proposal]
    usage: list[dict[str, Any]] = field(default_factory=list)


def rule_proposal(item: dict[str, Any]) -> Proposal:
    """The fallback: search with the requirement's own description and its name's parts."""
    name = str(item["requirement"])
    parts = [p.strip() for p in re.split(r"[/,&]| and ", name) if p.strip() and p.strip() != name]
    phrase = f"{name} {item.get('description') or ''}".strip()[:MAX_PHRASE_CHARS]
    return Proposal(phrase, parts[:MAX_ALIASES], "searching with the full description", "rule")


class Reviewer:
    """Writes retry searches with a cheap model; falls back to a rule in code."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def propose(self, role: str, items: list[dict[str, Any]]) -> ReviewResult:
        """items: {id, requirement, description, reason}. Returns a proposal for every id."""
        s = self._settings
        result = ReviewResult({})
        if items and s.openrouter_api_key is not None:
            listing = "\n".join(
                f"{it['id']}. {it['requirement']}: {it.get('description') or ''} "
                f"(worker said: {it.get('reason') or 'unclear'})" for it in items)
            try:
                llm = ChatOpenAI(model=s.jd_model, base_url=s.openrouter_base_url,
                                 api_key=s.openrouter_api_key, temperature=0,
                                 timeout=s.llm_timeout_seconds, max_retries=1)
                with get_usage_metadata_callback() as cb:
                    plan = llm.with_structured_output(ReviewPlan, method="json_schema").invoke(
                        [SystemMessage(SYSTEM_PROMPT),
                         HumanMessage(f"Role: {role}\n\nItems:\n{listing}")],
                        # no own tracer: inherits the screening run's, so it nests in that trace
                        config={"run_name": "Reviewer agent"})
                for model, counts in cb.usage_metadata.items():
                    result.usage.append({"model": model,
                                         "input_tokens": int(counts.get("input_tokens", 0)),
                                         "output_tokens": int(counts.get("output_tokens", 0))})
                if isinstance(plan, ReviewPlan):
                    known = {int(it["id"]) for it in items}
                    for r in plan.retries:
                        phrase = " ".join(r.search_phrase.split())[:MAX_PHRASE_CHARS]
                        if r.id in known and phrase:
                            aliases = [" ".join(a.split())[:40] for a in r.aliases if a.strip()]
                            result.proposals[r.id] = Proposal(phrase, aliases[:MAX_ALIASES],
                                                              r.why[:200], s.jd_model)
            except Exception as exc:  # the rule below covers every item the model did not
                logger.warning("screening reviewer: model failed (%s); using the rule",
                               type(exc).__name__)
        for it in items:
            result.proposals.setdefault(int(it["id"]), rule_proposal(it))
        return result
