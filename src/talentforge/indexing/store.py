"""The Qdrant collection of resume chunks, used through LangChain's QdrantVectorStore."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient, models

from talentforge.config import Settings

DENSE_VECTOR = "dense"
PAYLOAD_INDEXES = ("metadata.candidate_id", "metadata.section", "metadata.tenant_id",
                   "metadata.status")
_ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "talentforge/resume-chunks")


def get_client(settings: Settings) -> QdrantClient:
    """A client for the configured Qdrant Cloud cluster.

    A port written in QDRANT_URL wins; otherwise `qdrant_port` is used (443 by default, because
    some networks block Qdrant's usual 6333; Qdrant Cloud answers on both).
    """
    if not settings.qdrant_url:
        raise RuntimeError("QDRANT_URL is not set (add it to .env)")
    key = settings.qdrant_api_key.get_secret_value() if settings.qdrant_api_key else None
    port = urlparse(settings.qdrant_url).port or settings.qdrant_port
    return QdrantClient(
        url=settings.qdrant_url, port=port, api_key=key, timeout=settings.qdrant_timeout_seconds
    )


def point_id(chunk_id: str) -> str:
    """A stable point ID, so indexing a chunk again overwrites it instead of adding a copy."""
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


def recreate_collection(client: QdrantClient, name: str, dim: int) -> None:
    """Delete the collection if it exists, then create it empty with keyword indexes for filters."""
    if client.collection_exists(name):
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={
            DENSE_VECTOR: models.VectorParams(size=dim, distance=models.Distance.COSINE)
        },
    )
    for field in PAYLOAD_INDEXES:
        client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)


def ensure_collection(client: QdrantClient, name: str, dim: int) -> None:
    """Create the collection if it does not exist yet."""
    if not client.collection_exists(name):
        recreate_collection(client, name, dim)


def get_store(client: QdrantClient, name: str, embeddings: Embeddings) -> QdrantVectorStore:
    """A dense-only LangChain vector store over the collection."""
    return QdrantVectorStore(
        client=client,
        collection_name=name,
        embedding=embeddings,
        retrieval_mode=RetrievalMode.DENSE,
        vector_name=DENSE_VECTOR,
    )


def fetch_candidate_chunks(
    client: QdrantClient, name: str, candidate_ids: Sequence[str], limit: int = 5000,
    scope: Sequence[models.FieldCondition] = (),
) -> dict[str, list[dict[str, Any]]]:
    """Every chunk's metadata for these candidates, one Qdrant call, each list in chunk order."""
    if not candidate_ids:
        return {}
    points, _ = client.scroll(
        name,
        scroll_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="metadata.candidate_id", match=models.MatchAny(any=list(candidate_ids))
                ),
                *scope,
            ]
        ),
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )
    out: dict[str, list[dict[str, Any]]] = {}
    for point in points:
        meta = (point.payload or {}).get("metadata") or {}
        if "candidate_id" in meta:
            out.setdefault(str(meta["candidate_id"]), []).append(meta)
    for chunks in out.values():
        chunks.sort(key=lambda m: int(str(m["chunk_id"]).rsplit(":", 1)[1]))
    return out


def index_chunks(store: QdrantVectorStore, chunks: Sequence[Document], batch_size: int = 64) -> int:
    """Embed and upload chunks; returns how many were written."""
    if not chunks:
        return 0
    ids = [point_id(str(c.metadata["chunk_id"])) for c in chunks]
    store.add_documents(list(chunks), ids=ids, batch_size=batch_size)
    return len(ids)
