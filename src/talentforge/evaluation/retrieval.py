"""Search quality against the synthetic resumes, whose role and years are known from their specs.

Dense: one query per role; relevant = the 10 resumes written for that role.
Ranked (with Jev): a scorecard per role and level; the top 3 should be the right role and have the
right years of experience. Thresholds come from the numbers measured while building (notebook
sections 8 to 13), less a margin for noise.
"""

from __future__ import annotations

import json
import statistics
from typing import Any

from talentforge.agents.jd_analyst import Requirement, Scorecard
from talentforge.config import REPO_ROOT, Settings
from talentforge.evaluation.report import Metric, Report
from talentforge.indexing import get_client, get_embeddings, get_store
from talentforge.retrieval import JevClient, group_by_candidate
from talentforge.retrieval.discovery import search_kwargs
from talentforge.retrieval.ranking import rank_candidates
from talentforge.synthetic import LEVELS, ROLES

# level@3 is scored against what the golden set allows: a junior query has only 2 people with 1-2
# years in each role, so at most 2 of its top 3 can be right (best possible raw score: 47/60).
THRESHOLDS = {"p@5": 0.85, "recall@10": 0.80, "mrr": 0.90, "role@3": 0.90, "level@3": 0.80}
RANKED_LEVELS = (LEVELS[0], LEVELS[3])  # Junior 1-2 years, Senior 7-10 years


def load_specs() -> dict[str, dict[str, Any]]:
    path = REPO_ROOT / "data" / "synthetic" / "specs.json"
    return {s["candidate_id"]: s for s in json.loads(path.read_text(encoding="utf-8"))}


def role_query(role: str) -> str:
    title, _, skills = ROLES[role]
    return f"{title}: {', '.join(skills[:4])}"


def run(report: Report, settings: Settings, *, jev: bool) -> None:
    specs = load_specs()
    client = get_client(settings)
    store = get_store(client, settings.qdrant_collection, get_embeddings())
    retriever = store.as_retriever(search_kwargs=search_kwargs(settings))

    p5, rec10, mrr = [], [], []
    for role in ROLES:
        relevant = {c for c, s in specs.items() if s["role"] == role}
        ranked = list(group_by_candidate(retriever.invoke(role_query(role))))
        top5, top10 = ranked[:5], ranked[:10]
        p5.append(sum(c in relevant for c in top5) / 5)
        rec10.append(sum(c in relevant for c in top10) / min(10, len(relevant)))
        first = next((i for i, c in enumerate(ranked, 1) if c in relevant), None)
        mrr.append(1 / first if first else 0.0)
    n = len(ROLES)
    for name, values in (("p@5", p5), ("recall@10", rec10), ("mrr", mrr)):
        report.metrics.append(Metric("dense search", name, statistics.mean(values),
                                     THRESHOLDS[name], f"({n} role queries)"))
    report.info["dense_per_role_p@5"] = dict(zip(ROLES, p5, strict=True))
    if not jev:
        return

    decider = JevClient(settings)
    role_hits, level_hits, total, possible, cost, calls = 0, 0, 0, 0, 0.0, 0
    per_query: dict[str, str] = {}
    try:
        for role, (title, _, skills) in ROLES.items():
            for label, low, high in RANKED_LEVELS:
                card = Scorecard(
                    role_title=title, seniority="junior" if label == "Junior" else "senior",
                    min_years=low, max_years=high, summary="",
                    requirements=[Requirement(name=sk, weight=4, must_have=True, search_query=sk)
                                  for sk in skills[:4]],
                )
                result = rank_candidates(card, retriever, client, decider, limit=10,
                                         settings=settings)
                cost += result.jev_cost_usd
                calls += result.jev_calls
                in_range = sum(1 for sp in specs.values()
                               if sp["role"] == role and low <= sp["years"] <= high)
                reachable = min(in_range, 3)
                possible += reachable
                before = level_hits
                for cand in result.candidates[:3]:
                    spec = specs.get(cand.candidate_id)
                    total += 1
                    role_hits += bool(spec and spec["role"] == role)
                    level_hits += bool(spec and low <= spec["years"] <= high)
                per_query[f"{role} {low}-{high}y"] = f"{level_hits - before}/{reachable}"
    finally:
        decider.close()
    report.metrics.append(Metric("ranking v2 + Jev", "role@3", role_hits / total,
                                 THRESHOLDS["role@3"], f"({total} top-3 slots)"))
    report.metrics.append(Metric(
        "ranking v2 + Jev", "level@3", level_hits / possible if possible else 0.0,
        THRESHOLDS["level@3"],
        f"({level_hits}/{possible} reachable right-level slots; raw {level_hits}/{total} = "
        f"{level_hits / total:.3f}, best possible raw {possible / total:.3f})"))
    report.info["level@3_per_query"] = per_query
    report.info["ranking_cost"] = {"jev_calls": calls, "usd": round(cost, 5)}
