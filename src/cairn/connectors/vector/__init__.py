"""Vector store connectors.

Every store keeps one multi-tenant index per embedding model and enforces tenant + ACL filters *inside*
the query, so unauthorised chunks never leave the backend. Hybrid search combines a dense leg with a
lexical leg: Qdrant uses Cairn's BM25 sparse vectors, pgvector uses Postgres full-text search and
OpenSearch uses its native BM25.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from cairn.config import Settings
from cairn.connectors.registry import Registry
from cairn.models import Chunk, SearchMode

_META_KEY = re.compile(r"[A-Za-z0-9_\-]+")
RRF_K = 60


@dataclass
class VectorHit:
    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


def collection_name(s: Settings, embedder_name: str, dim: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", embedder_name.lower()).strip("_")
    return f"{s.collection_prefix}_{slug}_{dim}".lower()


def check_metadata_filter(metadata_filter: dict[str, Any] | None) -> dict[str, Any]:
    for k in metadata_filter or {}:
        if not _META_KEY.fullmatch(k):
            raise ValueError(f"invalid metadata filter key '{k}'")
    return dict(metadata_filter or {})


def chunk_payload(c: Chunk, doc_payload: dict[str, Any]) -> dict[str, Any]:
    return {
        **doc_payload,
        "tenant_id": c.tenant_id,
        "doc_id": c.doc_id,
        "chunk_index": c.chunk_index,
        "text": c.text,
        "context": c.context,
        "section_path": c.section_path,
        "section": " > ".join(c.section_path),
        "page_start": c.page_start,
        "page_end": c.page_end,
        "kinds": c.kinds,
        "image_refs": c.image_refs,
        "generated_by": c.generated_by,
    }


def acl_allows(payload: dict[str, Any], tenant_id: str, access_tokens: list[str] | None) -> bool:
    if payload.get("tenant_id") != tenant_id:
        return False
    return access_tokens is None or bool(set(payload.get("acl") or []) & set(access_tokens))


def rrf(result_lists: list[list[VectorHit]], limit: int, k: int = RRF_K) -> list[VectorHit]:
    """Reciprocal-rank fusion of several ranked lists (used by stores without server-side fusion)."""
    scores: dict[str, float] = {}
    hits: dict[str, VectorHit] = {}
    for results in result_lists:
        for rank, h in enumerate(results):
            scores[h.id] = scores.get(h.id, 0.0) + 1.0 / (k + rank + 1)
            hits.setdefault(h.id, h)
    ranked = sorted(scores, key=lambda i: scores[i], reverse=True)[:limit]
    return [VectorHit(id=i, score=scores[i], payload=hits[i].payload) for i in ranked]


class VectorStore(ABC):
    """Interface every vector connector implements."""

    provider: str = "base"
    collection: str

    @abstractmethod
    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[tuple[list[int], list[float]]],
        doc_payload: dict[str, Any],
    ) -> None: ...

    @abstractmethod
    def delete_document(self, tenant_id: str, doc_id: str) -> None: ...

    @abstractmethod
    def delete_chunks_from(self, tenant_id: str, doc_id: str, min_index: int) -> None:
        """Remove chunks with ``chunk_index >= min_index`` (stale tail after re-ingestion)."""

    @abstractmethod
    def set_document_payload(self, tenant_id: str, doc_id: str, payload: dict[str, Any]) -> None:
        """Overwrite top-level payload fields (acl, title, metadata) on every chunk of a document."""

    @abstractmethod
    def search(
        self,
        tenant_id: str,
        access_tokens: list[str] | None,
        query_text: str,
        dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None,
        mode: SearchMode,
        limit: int,
        prefetch_limit: int | None = None,
        doc_ids: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorHit]: ...

    @abstractmethod
    def get_chunks(
        self, tenant_id: str, access_tokens: list[str] | None, doc_id: str, indices: list[int] | None = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        """Chunks of one document (``id`` + payload), ordered by ``chunk_index``."""

    @abstractmethod
    def get_chunk(self, tenant_id: str, access_tokens: list[str] | None, chunk_id: str) -> dict[str, Any] | None: ...

    @abstractmethod
    def ping(self) -> None: ...

    def close(self) -> None:
        return None


VECTOR: Registry[VectorStore] = Registry("vector")


def build_vector_store(s: Settings, embedder_name: str, dim: int) -> VectorStore:
    from cairn.connectors.vector import opensearch, pgvector, qdrant  # noqa: F401  (register built-ins)

    return VECTOR.create(s.vector_provider, s, embedder_name, dim)
