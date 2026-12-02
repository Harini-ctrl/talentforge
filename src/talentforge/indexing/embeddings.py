"""Dense embeddings: bge-small, run locally through LangChain's FastEmbed wrapper."""

from __future__ import annotations

from functools import lru_cache

from langchain_community.embeddings import FastEmbedEmbeddings

from talentforge.config import get_settings

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class BGEEmbeddings(FastEmbedEmbeddings):
    """FastEmbed embeddings; queries get the instruction that bge models expect."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query with the bge query instruction in front."""
        return super().embed_query(QUERY_PREFIX + text)


@lru_cache
def get_embeddings() -> BGEEmbeddings:
    """The configured embedding model, loaded once per process (downloads it on first use)."""
    return BGEEmbeddings(model_name=get_settings().embedding_model)
