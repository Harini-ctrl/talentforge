"""Find candidates for a job query: dense search in Qdrant, then Jev rescoring.

Usage: uv run python -m talentforge.discover "Senior backend engineer with Python" [--limit 10]
"""

from __future__ import annotations

import argparse
import logging

from talentforge.config import LOG_FORMAT, get_settings
from talentforge.indexing import get_client, get_embeddings, get_store
from talentforge.retrieval import DiscoveryResult, JevClient, build_retriever, find_candidates
from talentforge.tls import use_system_trust_store


def format_result(result: DiscoveryResult) -> str:
    """A plain-text table of the ranked candidates with their best passage."""
    lines = [f"query: {result.query}"]
    for c in result.candidates:
        fit = f"{c.jev_fit:.2f}" if c.jev_fit is not None else "  - "
        lines.append(
            f"{c.rank:>2}. {c.candidate_id:<20} {c.title[:38]:<38} "
            f"jev {fit}  dense #{c.dense_rank}"
        )
        if c.evidence:
            top = c.evidence[0]
            lines.append(f"      [{top.section}] {top.text[:100].replace(chr(10), ' / ')}")
    lines.append(
        f"Jev: {result.jev_calls} calls, {result.jev_failures} without a score, "
        f"{result.jev_input_tokens} input tokens, ${result.jev_cost_usd:.5f}; "
        f"{result.elapsed_ms:.0f} ms"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Search the configured collection and print the ranked candidates."""
    parser = argparse.ArgumentParser(description="Find candidates for a job query.")
    parser.add_argument("query")
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format=LOG_FORMAT)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    use_system_trust_store()
    settings = get_settings()
    store = get_store(get_client(settings), settings.qdrant_collection, get_embeddings())
    jev = JevClient(settings)
    try:
        retriever = build_retriever(store, jev, settings)
        result = find_candidates(retriever, args.query, limit=args.limit)
    finally:
        jev.close()
    print(format_result(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
