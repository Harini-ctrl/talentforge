"""Candidate discovery: dense search over resume chunks, then Jev rescoring of the top candidates.

Stage 1 is the dense LangChain retriever (bge-small over Qdrant). Stage 2 is JevBlendReranker, a
LangChain document compressor: Jev scores how well each of the top 20 candidates fits the query
from their best 3 chunks, and the final order is 0.7 x fit / 4 + 0.3 x dense position. The
comparison with sparse, hybrid and cross-encoder alternatives is in notebooks/workbench.ipynb.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.callbacks import Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever
from langchain_qdrant import QdrantVectorStore
from pydantic import PrivateAttr

from talentforge.config import Settings, get_settings
from talentforge.retrieval.jev import FitScore
from talentforge.security import safe_text, scoped_filter

logger = logging.getLogger(__name__)


class FitScorer(Protocol):
    """Anything that scores a candidate's fit: JevClient in production, a fake in tests."""

    def score_fit(
        self, query: str, headline: str, evidence: Sequence[tuple[str, str]]
    ) -> FitScore: ...


def group_by_candidate(docs: Sequence[Document]) -> dict[str, list[Document]]:
    """Chunks grouped by candidate, in the order each candidate first appears."""
    groups: dict[str, list[Document]] = {}
    for doc in docs:
        groups.setdefault(str(doc.metadata["candidate_id"]), []).append(doc)
    return groups


class JevBlendReranker(BaseDocumentCompressor):
    """Re-orders the first stage's top candidates by weight x Jev fit / 4 + (1 - weight) x position.

    Position is 1 for the first-stage leader and 0 for the last rescored candidate. Without a Jev
    score a candidate keeps its position alone, so an outage leaves the dense order as it was.
    Candidates after `top_n` keep their first-stage order.
    """

    top_n: int = 20
    per_candidate: int = 3
    weight: float = 0.7
    workers: int = 8
    _scorer: FitScorer = PrivateAttr()

    def __init__(self, scorer: FitScorer, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._scorer = scorer

    def _score(self, query: str, chunks: list[Document]) -> FitScore:
        evidence = chunks[: self.per_candidate]
        return self._scorer.score_fit(
            query,
            str(evidence[0].metadata.get("title", "")),
            [(str(c.metadata["section"]), safe_text(str(c.metadata["text"]))) for c in evidence],
        )

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Callbacks | None = None
    ) -> Sequence[Document]:
        """Score the top candidates in parallel and return all chunks in the new candidate order."""
        groups = group_by_candidate(documents)
        order = list(groups)
        head = order[: self.top_n]
        if not head:
            return []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            found = pool.map(lambda cid: self._score(query, groups[cid]), head)
            scores = dict(zip(head, found, strict=True))
        last = max(len(head) - 1, 1)
        blend: dict[str, float] = {}
        for i, cid in enumerate(head):
            position = 1.0 - i / last
            fit = scores[cid].fit
            blend[cid] = (
                position if fit is None else self.weight * fit / 4 + (1 - self.weight) * position
            )
        missing = sum(1 for cid in head if scores[cid].fit is None)
        if missing:
            logger.warning(
                "Jev gave no score for %d of %d candidates; they keep their dense position",
                missing, len(head),
            )
        for dense_rank, cid in enumerate(order, 1):
            for doc in groups[cid]:
                doc.metadata["dense_rank"] = dense_rank
        for cid in head:
            score = scores[cid]
            for doc in groups[cid]:
                doc.metadata.update(
                    jev_fit=score.fit,
                    jev_confidence=score.confidence,
                    blend_score=blend[cid],
                    jev_input_tokens=score.input_tokens,
                    jev_cost_usd=score.cost_usd,
                    jev_cached=score.cached,
                )
        ranked = sorted(head, key=lambda cid: blend[cid], reverse=True)
        return [doc for cid in ranked + order[self.top_n :] for doc in groups[cid]]


@dataclass(frozen=True)
class Evidence:
    """A resume passage shown to the recruiter as the source of a match."""

    chunk_id: str
    section: str
    job: str
    text: str


@dataclass(frozen=True)
class RankedCandidate:
    """One candidate in the final order, with the passages Jev judged."""

    candidate_id: str
    title: str
    rank: int
    dense_rank: int
    jev_fit: float | None
    jev_confidence: float | None
    blend_score: float | None
    evidence: tuple[Evidence, ...]


@dataclass(frozen=True)
class DiscoveryResult:
    """The ranked candidates for one query, and what the search used."""

    query: str
    candidates: tuple[RankedCandidate, ...]
    jev_calls: int
    jev_failures: int
    jev_input_tokens: int
    jev_cost_usd: float
    elapsed_ms: float


def search_kwargs(s: Settings) -> dict[str, Any]:
    """Retriever settings: how many chunks, and the tenant and status filter if it is on."""
    kwargs: dict[str, Any] = {"k": s.discovery_chunk_pool}
    scope = scoped_filter(s)
    if scope is not None:
        kwargs["filter"] = scope
    return kwargs


def build_retriever(
    store: QdrantVectorStore, scorer: FitScorer, settings: Settings | None = None
) -> ContextualCompressionRetriever:
    """Dense retriever (stage 1) wrapped with the Jev blend reranker (stage 2)."""
    s = settings or get_settings()
    reranker = JevBlendReranker(
        scorer, top_n=s.discovery_rescore_top, weight=s.discovery_jev_weight, workers=s.jev_workers
    )
    base = store.as_retriever(search_kwargs=search_kwargs(s))
    return ContextualCompressionRetriever(base_compressor=reranker, base_retriever=base)


def find_candidates(
    retriever: BaseRetriever, query: str, *, limit: int = 10, evidence_per_candidate: int = 3
) -> DiscoveryResult:
    """Run the retriever and turn its chunks into ranked candidates with evidence and usage."""
    start = time.perf_counter()
    groups = group_by_candidate(retriever.invoke(query))
    candidates: list[RankedCandidate] = []
    calls = failures = tokens = 0
    cost = 0.0
    for rank, (cid, chunks) in enumerate(groups.items(), 1):
        meta = chunks[0].metadata
        if "blend_score" in meta:
            calls += 1
            failures += meta["jev_fit"] is None
            tokens += int(meta["jev_input_tokens"])
            cost += float(meta["jev_cost_usd"])
        if rank > limit:
            continue
        evidence = tuple(
            Evidence(
                str(c.metadata["chunk_id"]),
                str(c.metadata["section"]),
                str(c.metadata.get("job", "")),
                str(c.metadata["text"]),
            )
            for c in chunks[:evidence_per_candidate]
        )
        candidates.append(
            RankedCandidate(
                candidate_id=cid,
                title=str(meta.get("title", "")),
                rank=rank,
                dense_rank=int(meta.get("dense_rank", rank)),
                jev_fit=meta.get("jev_fit"),
                jev_confidence=meta.get("jev_confidence"),
                blend_score=meta.get("blend_score"),
                evidence=evidence,
            )
        )
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "discovery: %d candidates, %d Jev calls (%d without a score), %d input tokens, "
        "$%.5f, %.0f ms",
        len(groups), calls, failures, tokens, cost, elapsed_ms,
    )
    return DiscoveryResult(query, tuple(candidates), calls, failures, tokens, cost, elapsed_ms)
