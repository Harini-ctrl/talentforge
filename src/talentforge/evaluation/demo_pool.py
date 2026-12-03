"""The 12 demo-pool profiles as a hand-labelled golden set (data/demo_ai/golden.json).

One job, "AI Engineer - Retrieval & Evaluation (3-5 years)", searched against the whole index (the
100 benchmark resumes compete too). Unlike the role queries, these people sit close together, so
this is where ranking quality shows:

- dense nDCG@10: graded relevance (2 strong, 1 partial, 0 other; benchmark resumes count as 0)
- dense recall@10: the 8 people graded 1 or 2 in the top 10 candidates
- ranked top 3 (ranking v2 + Jev): strong fits inside the 3-5 year range. Exactly 3 people are both,
  so a perfect ranking scores 3 / 3.

Thresholds were set before the first run.
"""

from __future__ import annotations

import json
import math
from typing import Any

from talentforge.agents.jd_analyst import Scorecard
from talentforge.config import REPO_ROOT, Settings
from talentforge.evaluation.report import Metric, Report
from talentforge.evaluation.retrieval import load_specs
from talentforge.indexing import get_client, get_embeddings, get_store
from talentforge.retrieval import JevClient, group_by_candidate
from talentforge.retrieval.discovery import search_kwargs
from talentforge.retrieval.ranking import rank_candidates

GOLDEN = REPO_ROOT / "data" / "demo_ai" / "golden.json"
GROUP = "AI Engineer job (hand-labelled)"
THRESHOLDS = {"ndcg@10": 0.80, "recall@10": 0.75, "strong_in_range@3": 0.66}


def load_golden() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(GOLDEN.read_text(encoding="utf-8"))
    return data


def ndcg(ranked: list[str], grades: dict[str, int], k: int = 10) -> float:
    def dcg(gs: list[int]) -> float:
        return float(sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gs[:k])))

    ideal = dcg(sorted(grades.values(), reverse=True))
    return dcg([grades.get(c, 0) for c in ranked]) / ideal if ideal else 0.0


def search_query(card: Scorecard) -> str:
    musts = [r.search_query for r in card.requirements if r.must_have]
    return f"{card.role_title}: " + "; ".join(musts)


def run(report: Report, settings: Settings, *, jev: bool) -> None:
    golden = load_golden()
    card = Scorecard.model_validate(golden["job"])
    labels: dict[str, dict[str, Any]] = golden["labels"]
    grades = {c: int(v["grade"]) for c, v in labels.items()}
    relevant = {c for c, g in grades.items() if g >= 1}
    low, high = card.min_years or 0, card.max_years or 99
    target = {c for c, v in labels.items() if v["grade"] == 2 and low <= v["years"] <= high}

    client = get_client(settings)
    indexed = {str(h.value) for h in client.facet(settings.qdrant_collection,
                                                  key="metadata.candidate_id", limit=1000).hits}
    golden_ids = set(load_specs()) | set(labels)
    report.add_check(
        "search quality", "golden set covers the whole index (100 generated + 12 hand-labelled)",
        indexed == golden_ids,
        f"golden set {len(golden_ids)}, index {len(indexed)}; not labelled: "
        f"{sorted(indexed - golden_ids)[:3] or 'none'}; not indexed: "
        f"{sorted(golden_ids - indexed)[:3] or 'none'}")
    store = get_store(client, settings.qdrant_collection, get_embeddings())
    retriever = store.as_retriever(search_kwargs=search_kwargs(settings))
    ranked = list(group_by_candidate(retriever.invoke(search_query(card))))
    top10 = ranked[:10]
    found = sum(c in relevant for c in top10)
    report.metrics.append(Metric(GROUP, "ndcg@10", ndcg(ranked, grades), THRESHOLDS["ndcg@10"],
                                 "(dense search, graded 2/1/0, all 112 candidates compete)"))
    report.metrics.append(Metric(GROUP, "recall@10", found / len(relevant),
                                 THRESHOLDS["recall@10"],
                                 f"({found}/{len(relevant)} relevant people in the top 10)"))
    report.info["demo_pool_dense_top10"] = [f"{c} ({grades.get(c, 0)})" for c in top10]
    if not jev:
        return

    decider = JevClient(settings)
    try:
        result = rank_candidates(card, retriever, client, decider, limit=10, settings=settings)
    finally:
        decider.close()
    top3 = [c.candidate_id for c in result.candidates[:3]]
    hits = sum(c in target for c in top3)
    report.metrics.append(Metric(
        GROUP, "strong_in_range@3", hits / len(target), THRESHOLDS["strong_in_range@3"],
        f"({hits}/{len(target)}: strong fits with 3-5 years in the ranked top 3)"))
    report.info["demo_pool_ranked_top5"] = [
        f"{c.candidate_id} (grade {grades.get(c.candidate_id, 0)}, "
        f"{labels.get(c.candidate_id, {}).get('years', '?')}y, score {c.score:.2f})"
        for c in result.candidates[:5]]
    report.info["demo_pool_cost_usd"] = round(result.jev_cost_usd, 5)
