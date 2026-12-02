"""Unsaved searches, kept in memory until the recruiter saves one.

Searches are not written to the database; Save looks the chosen search up here by its ID. Entries
expire after `ttl_seconds`, and the oldest are dropped past `max_entries`. They are lost when the
server restarts, so the recruiter searches again.
"""

from __future__ import annotations

import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass

from talentforge.agents.jd_analyst import Scorecard
from talentforge.retrieval.ranking import RankingResult


@dataclass(frozen=True)
class CachedSearch:
    job_id: str
    scorecard: Scorecard
    result: RankingResult
    created: float


class SearchCache:
    def __init__(self, max_entries: int = 200, ttl_seconds: float = 3600.0) -> None:
        self._items: OrderedDict[str, CachedSearch] = OrderedDict()
        self._lock = threading.Lock()
        self._max = max_entries
        self._ttl = ttl_seconds

    def put(self, job_id: str, scorecard: Scorecard, result: RankingResult) -> str:
        """Keep a search; returns its ID."""
        search_id = uuid.uuid4().hex
        with self._lock:
            self._expire()
            self._items[search_id] = CachedSearch(job_id, scorecard, result, time.monotonic())
            while len(self._items) > self._max:
                self._items.popitem(last=False)
        return search_id

    def get(self, search_id: str, job_id: str) -> CachedSearch | None:
        """The search, if it exists, has not expired and belongs to this job."""
        with self._lock:
            self._expire()
            item = self._items.get(search_id)
        return item if item is not None and item.job_id == job_id else None

    def _expire(self) -> None:
        cutoff = time.monotonic() - self._ttl
        for key in [k for k, v in self._items.items() if v.created < cutoff]:
            del self._items[key]
