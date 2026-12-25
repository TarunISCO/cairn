from __future__ import annotations

import re
import threading
import warnings
from typing import Any

from qdrant_client import QdrantClient, models

from cairn.config import Settings
from cairn.models import Chunk, SearchMode

DENSE, SPARSE = "dense", "bm25"


class _SerializedClient:
    """Embedded/in-memory Qdrant is not thread-safe; serialise calls coming from the API threadpool."""

    def __init__(self, client: QdrantClient):
        self._client = client
        self._lock = threading.RLock()

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._client, name)
        if not callable(attr):
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            with self._lock:
                return attr(*args, **kwargs)

        return call


class QdrantStore:
    """Single multi-tenant collection per embedding model. Every query is filtered by tenant
    and (unless the caller is a tenant admin) by document ACL tokens — enforced inside Qdrant,
    so unauthorised chunks never leave the index."""

    def __init__(self, s: Settings, embedder_name: str, dim: int):
        if s.qdrant_url:
            self.client: Any = QdrantClient(url=s.qdrant_url, api_key=s.qdrant_api_key, timeout=int(s.http_timeout_s))
        elif s.qdrant_location:
            self.client = _SerializedClient(QdrantClient(location=s.qdrant_location))
        else:
            path = s.data_dir / "qdrant"
            path.mkdir(parents=True, exist_ok=True)
            self.client = _SerializedClient(QdrantClient(path=str(path)))
        slug = re.sub(r"[^a-z0-9]+", "_", embedder_name.lower()).strip("_")
        self.collection = f"{s.collection_prefix}_{slug}_{dim}"
        self.dim = dim
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={DENSE: models.VectorParams(size=self.dim, distance=models.Distance.COSINE)},
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # payload indexes are a no-op in embedded mode
            self.client.create_payload_index(
                self.collection,
                "tenant_id",
                models.KeywordIndexParams(type=models.KeywordIndexType.KEYWORD, is_tenant=True),
            )
            for field in ("doc_id", "acl"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(self.collection, "chunk_index", models.PayloadSchemaType.INTEGER)

    # ---------- writes ----------
    def upsert(
        self,
        chunks: list[Chunk],
        dense: list[list[float]],
        sparse: list[tuple[list[int], list[float]]],
        doc_payload: dict[str, Any],
        batch_size: int = 128,
    ) -> None:
        points = []
        for c, dv, (si, sv) in zip(chunks, dense, sparse, strict=True):
            payload = {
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
            points.append(
                models.PointStruct(id=c.id, vector={DENSE: dv, SPARSE: models.SparseVector(indices=si, values=sv)}, payload=payload)
            )
        for i in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[i : i + batch_size], wait=True)

    def _doc_filter(self, tenant_id: str, doc_id: str) -> models.Filter:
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
        flt.must.append(models.FieldCondition(key="chunk_index", range=models.Range(gte=min_index)))
        self.client.delete(self.collection, points_selector=models.FilterSelector(filter=flt), wait=True)

    def set_document_payload(self, tenant_id: str, doc_id: str, payload: dict[str, Any]) -> None:
        self.client.set_payload(self.collection, payload=payload, points=self._doc_filter(tenant_id, doc_id), wait=True)

    # ---------- reads ----------
    def _filter(
        self,
        tenant_id: str,
        access_tokens: list[str] | None,
        doc_ids: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> models.Filter:
        must: list[models.Condition] = [models.FieldCondition(key="tenant_id", match=models.MatchValue(value=tenant_id))]
        if access_tokens is not None:
            must.append(models.FieldCondition(key="acl", match=models.MatchAny(any=access_tokens)))
        if doc_ids:
            must.append(models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)))
        for k, v in (metadata_filter or {}).items():
            if not re.fullmatch(r"[A-Za-z0-9_\-]+", k):
                raise ValueError(f"invalid metadata filter key '{k}'")
            must.append(models.FieldCondition(key=f"metadata.{k}", match=models.MatchValue(value=v)))
        return models.Filter(must=must)

    def search(
        self,
        tenant_id: str,
        access_tokens: list[str] | None,
        dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None,
        mode: SearchMode,
        limit: int,
        prefetch_limit: int | None = None,
        doc_ids: list[str] | None = None,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[models.ScoredPoint]:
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
        return res.points

    def get_chunks(
        self, tenant_id: str, access_tokens: list[str] | None, doc_id: str, indices: list[int] | None = None, limit: int = 1000
    ) -> list[dict[str, Any]]:
        flt = self._filter(tenant_id, access_tokens, [doc_id])
        if indices is not None:
            flt.must.append(models.FieldCondition(key="chunk_index", match=models.MatchAny(any=indices)))
        points, _ = self.client.scroll(self.collection, scroll_filter=flt, limit=limit, with_payload=True)
        return sorted(({"id": str(p.id), **(p.payload or {})} for p in points), key=lambda p: p["chunk_index"])

    def get_chunk(self, tenant_id: str, access_tokens: list[str] | None, chunk_id: str) -> dict[str, Any] | None:
        pts = self.client.retrieve(self.collection, ids=[chunk_id], with_payload=True)
        if not pts:
            return None
        payload = pts[0].payload or {}
        if payload.get("tenant_id") != tenant_id:
            return None
        if access_tokens is not None and not set(payload.get("acl", [])) & set(access_tokens):
            return None
        return {"id": str(pts[0].id), **payload}

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:
            pass
