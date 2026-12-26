"""Qdrant (self-hosted server or Qdrant Cloud). Hybrid = dense + BM25 sparse vectors fused server-side with RRF."""

from __future__ import annotations

from typing import Any

from qdrant_client import QdrantClient, models

from cairn.config import Settings
from cairn.connectors.vector import VECTOR, VectorHit, VectorStore, acl_allows, check_metadata_filter, chunk_payload, collection_name
from cairn.models import Chunk, SearchMode

DENSE, SPARSE = "dense", "bm25"


@VECTOR.register("qdrant")
class QdrantStore(VectorStore):
    provider = "qdrant"

    def __init__(self, s: Settings, embedder_name: str, dim: int):
        self.client = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=int(s.http_timeout_s))
        self.collection = collection_name(s, embedder_name, dim)
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        try:
            self.client.create_collection(
                self.collection,
                vectors_config={DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )
        except Exception:
            if not self.client.collection_exists(self.collection):  # lost a creation race with another replica
                raise
            return
        self.client.create_payload_index(
            self.collection, "tenant_id", models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True)
        )
        for f in ("doc_id", "acl"):
            self.client.create_payload_index(self.collection, f, models.PayloadSchemaType.KEYWORD)
        self.client.create_payload_index(self.collection, "chunk_index", models.PayloadSchemaType.INTEGER)

    def ping(self) -> None:
        self.client.get_collection(self.collection)

    # ---------- writes ----------
    def upsert(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[tuple[list[int], list[float]]], doc_payload: dict[str, Any], batch_size: int = 128) -> None:
        points = [
            models.PointStruct(
                id=c.id, vector={DENSE: dv, SPARSE: models.SparseVector(indices=si, values=sv)}, payload=chunk_payload(c, doc_payload)
            )
            for c, dv, (si, sv) in zip(chunks, dense, sparse, strict=True)
        ]
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size], wait=True)

    @staticmethod
    def _doc_filter(tenant_id: str, doc_id: str) -> models.Filter:
        return models.Filter(
            must=[
                models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id)),
                models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)),
            ]
        )

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=self._doc_filter(tenant_id, doc_id)), wait=True)

    def delete_chunks_from(self, tenant_id: str, doc_id: str, min_index: int) -> None:
        flt = self._doc_filter(tenant_id, doc_id)
        flt.must.append(models.FieldCondition(key="chunk_index", range=models.Range(gte=min_index)))  # type: ignore[union-attr]
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)

    def set_document_payload(self, tenant_id: str, doc_id: str, payload: dict[str, Any]) -> None:
        self.client.set_payload(self.collection, payload=payload, points=self._doc_filter(tenant_id, doc_id), wait=True)

    # ---------- reads ----------
    def _filter(self, tenant_id: str, access_tokens: list[str] | None, doc_ids: list[str] | None = None, metadata_filter: dict[str, Any] | None = None) -> models.Filter:
        must: list[models.Condition] = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
        if access_tokens is not None:
            must.append(models.FieldCondition(key="acl", match=models.MatchAny(any=access_tokens)))
        if doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
        for k, v in check_metadata_filter(metadata_filter).items():
            must.append(models.FieldCondition(key=f"metadata.{k}", match=models.MatchValue(value=v)))
        return models.Filter(must=must)

    def search(
        self, tenant_id: str, access_tokens: list[str] | None, query_text: str, dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None, mode: SearchMode, limit: int, prefetch_limit: int | None = None,
        doc_ids: list[str] | None = None, metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        flt = self._filter(tenant_id, access_tokens, doc_ids, metadata_filter)
        prefetch_limit = max(prefetch_limit or limit, limit)
        sparse_q = models.SparseVector(indices=sparse[0], values=sparse[1]) if sparse and sparse[0] else None
        if mode == "dense" or (mode == "hybrid" and sparse_q is None):
            res = self.client.query_points(self.collection, query=dense, using=DENSE, query_filter=flt, limit=limit, with_payload=True)
        elif mode == "sparse":
            if sparse_q is None:
                return []
            res = self.client.query_points(self.collection, query=sparse_q, using=SPARSE, query_filter=flt, limit=limit, with_payload=True)
        else:
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=dense, using=DENSE, filter=flt, limit=prefetch_limit),
                    models.Prefetch(query=sparse_q, using=SPARSE, filter=flt, limit=prefetch_limit),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=flt,
                limit=limit,
                with_payload=True,
            )
        return [VectorHit(id=str(p.id), score=float(p.score), payload=p.payload or {}) for p in res.points]

    def get_chunks(self, tenant_id: str, access_tokens: list[str] | None, doc_id: str, indices: list[int] | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        flt = self._filter(tenant_id, access_tokens, [doc_id])
        if indices is not None:
            flt.must.append(models.FieldCondition(key="chunk_index", match=models.MatchAny(any=indices)))  # type: ignore[union-attr]
        points, _ = self.client.scroll(self.collection, scroll_filter=flt, limit=limit, with_payload=True)
        return sorted(({"id": str(p.id), **(p.payload or {})} for p in points), key=lambda p: p["chunk_index"])

    def get_chunk(self, tenant_id: str, access_tokens: list[str] | None, chunk_id: str) -> dict[str, Any] | None:
        try:
            pts = self.client.retrieve(self.collection, ids=[chunk_id], with_payload=True)
        except Exception:  # malformed id
            return None
        if not pts or not acl_allows(pts[0].payload or {}, tenant_id, access_tokens):
            return None
        return {"id": str(pts[0].id), **(pts[0].payload or {})}

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass
