"""OpenSearch (self-hosted or Amazon OpenSearch Service) over its REST API.

Dense leg: ``knn_vector`` (HNSW / lucene engine, cosine) with efficient filtering. Lexical leg: native BM25 on an
analysed ``content`` field. The legs are combined with client-side reciprocal-rank fusion so no search-pipeline
plugin is required.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from cairn.config import Settings
from cairn.connectors.vector import VECTOR, VectorHit, VectorStore, acl_allows, check_metadata_filter, chunk_payload, collection_name, rrf
from cairn.models import Chunk, SearchMode


@VECTOR.register("opensearch")
class OpenSearchStore(VectorStore):
    provider = "opensearch"

    def __init__(self, s: Settings, embedder_name: str, dim: int):
        if not s.opensearch_url:
            raise ValueError("CAIRN_OPENSEARCH_URL is required for the opensearch vector connector")
        auth = (s.opensearch_username, s.opensearch_password) if s.opensearch_username and s.opensearch_password else None
        self.http = httpx.Client(
            base_url=s.opensearch_url.rstrip("/"), auth=auth, verify=s.opensearch_verify_certs, timeout=s.http_timeout_s,
            headers={"Content-Type": "application/json"},
        )
        self.collection = collection_name(s, embedder_name, dim)
        self.dim = dim
        self.shards, self.replicas = s.opensearch_shards, s.opensearch_replicas
        self._ensure_index()

    def _req(self, method: str, path: str, body: Any = None, *, ok: tuple[int, ...] = (200, 201), **kw: Any) -> dict[str, Any]:
        content = body if isinstance(body, (str, bytes)) or body is None else json.dumps(body)
        r = self.http.request(method, path, content=content, **kw)
        if r.status_code not in ok:
            raise RuntimeError(f"OpenSearch {method} {path} -> {r.status_code}: {r.text[:500]}")
        return r.json() if r.content else {}

    def _ensure_index(self) -> None:
        if self.http.head(f"/{self.collection}").status_code == 200:
            return
        body = {
            "settings": {"index": {"knn": True, "number_of_shards": self.shards, "number_of_replicas": self.replicas}},
            "mappings": {
                "dynamic_templates": [
                    {"metadata_strings": {"path_match": "payload.metadata.*", "match_mapping_type": "string", "mapping": {"type": "keyword"}}}
                ],
                "properties": {
                    "tenant_id": {"type": "keyword"},
                    "doc_id": {"type": "keyword"},
                    "chunk_index": {"type": "integer"},
                    "acl": {"type": "keyword"},
                    "content": {"type": "text"},
                    "embedding": {
                        "type": "knn_vector",
                        "dimension": self.dim,
                        "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"},
                    },
                    "payload": {
                        "type": "object",
                        "properties": {
                            "text": {"type": "text", "index": False},
                            "context": {"type": "text", "index": False},
                            "section_path": {"type": "keyword", "index": False},
                            "image_refs": {"type": "keyword", "index": False},
                            "metadata": {"type": "object", "dynamic": True},
                        },
                    },
                },
            },
        }
        r = self.http.put(f"/{self.collection}", content=json.dumps(body))
        if r.status_code not in (200, 201) and "resource_already_exists_exception" not in r.text:
            raise RuntimeError(f"OpenSearch index creation failed: {r.status_code} {r.text[:500]}")

    def ping(self) -> None:
        self._req("GET", f"/{self.collection}/_count")

    # ---------- writes ----------
    def upsert(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[tuple[list[int], list[float]]], doc_payload: dict[str, Any], batch_size: int = 200) -> None:
        lines: list[str] = []
        for c, dv in zip(chunks, dense, strict=True):
            payload = chunk_payload(c, doc_payload)
            lines.append(json.dumps({"index": {"_index": self.collection, "_id": c.id}}))
            lines.append(json.dumps({
                "tenant_id": c.tenant_id, "doc_id": c.doc_id, "chunk_index": c.chunk_index, "acl": list(payload.get("acl") or []),
                "content": c.embed_text, "embedding": dv, "payload": payload,
            }))
        for i in range(0, len(lines), batch_size * 2):
            res = self._req("POST", "/_bulk", "\n".join(lines[i : i + batch_size * 2]) + "\n", params={"refresh": "wait_for"},
                            headers={"Content-Type": "application/x-ndjson"})
            if res.get("errors"):
                failed = next((it for it in res.get("items", []) if it.get("index", {}).get("error")), {})
                raise RuntimeError(f"OpenSearch bulk indexing failed: {json.dumps(failed)[:500]}")

    def _by_query(self, op: str, must: list[dict[str, Any]], script: dict[str, Any] | None = None) -> None:
        body: dict[str, Any] = {"query": {"bool": {"filter": must}}}
        if script:
            body["script"] = script
        self._req("POST", f"/{self.collection}/{op}", body, params={"refresh": "true", "conflicts": "proceed"})

    @staticmethod
    def _doc(tenant_id: str, doc_id: str) -> list[dict[str, Any]]:
        return [{"term": {"tenant_id": tenant_id}}, {"term": {"doc_id": doc_id}}]

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        self._by_query("_delete_by_query", self._doc(tenant_id, doc_id))

    def delete_chunks_from(self, tenant_id: str, doc_id: str, min_index: int) -> None:
        self._by_query("_delete_by_query", self._doc(tenant_id, doc_id) + [{"range": {"chunk_index": {"gte": min_index}}}])

    def set_document_payload(self, tenant_id: str, doc_id: str, payload: dict[str, Any]) -> None:
        script = {
            "lang": "painless",
            "source": "for (e in params.p.entrySet()) { ctx._source.payload[e.getKey()] = e.getValue(); } if (params.p.containsKey('acl')) { ctx._source.acl = params.p.acl; }",
            "params": {"p": payload},
        }
        self._by_query("_update_by_query", self._doc(tenant_id, doc_id), script)

    # ---------- reads ----------
    @staticmethod
    def _filters(tenant_id: str, access_tokens: list[str] | None, doc_ids: list[str] | None, metadata_filter: dict[str, Any] | None) -> list[dict[str, Any]]:
        f: list[dict[str, Any]] = [{"term": {"tenant_id": tenant_id}}]
        if access_tokens is not None:
            f.append({"terms": {"acl": list(access_tokens)}})
        if doc_ids:
            f.append({"terms": {"doc_id": list(doc_ids)}})
        for k, v in check_metadata_filter(metadata_filter).items():
            f.append({"term": {f"payload.metadata.{k}": v}})
        return f

    def _hits(self, body: dict[str, Any]) -> list[VectorHit]:
        body["_source"] = ["payload"]
        res = self._req("POST", f"/{self.collection}/_search", body)
        return [VectorHit(id=h["_id"], score=float(h.get("_score") or 0.0), payload=h["_source"]["payload"]) for h in res["hits"]["hits"]]

    def _dense(self, filters: list[dict[str, Any]], dense: list[float], limit: int) -> list[VectorHit]:
        hits = self._hits({"size": limit, "query": {"knn": {"embedding": {"vector": dense, "k": limit, "filter": {"bool": {"filter": filters}}}}}})
        for h in hits:  # lucene cosinesimil returns (1 + cos) / 2; report cosine like the other stores
            h.score = 2 * h.score - 1
        return hits

    def _lexical(self, filters: list[dict[str, Any]], query_text: str, limit: int) -> list[VectorHit]:
        if not query_text.strip():
            return []
        return self._hits({"size": limit, "query": {"bool": {"must": [{"match": {"content": query_text}}], "filter": filters}}})

    def search(
        self, tenant_id: str, access_tokens: list[str] | None, query_text: str, dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None, mode: SearchMode, limit: int, prefetch_limit: int | None = None,
        doc_ids: list[str] | None = None, metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        filters = self._filters(tenant_id, access_tokens, doc_ids, metadata_filter)
        if mode == "dense":
            return self._dense(filters, dense, limit)  # type: ignore[arg-type]
        if mode == "sparse":
            return self._lexical(filters, query_text, limit)
        n = max(prefetch_limit or limit, limit)
        lexical = self._lexical(filters, query_text, n)
        if not lexical:
            return self._dense(filters, dense, limit)  # type: ignore[arg-type]
        return rrf([self._dense(filters, dense, n), lexical], limit)  # type: ignore[arg-type]

    def get_chunks(self, tenant_id: str, access_tokens: list[str] | None, doc_id: str, indices: list[int] | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        filters = self._filters(tenant_id, access_tokens, [doc_id], None)
        if indices is not None:
            filters.append({"terms": {"chunk_index": list(indices)}})
        hits = self._hits({"size": min(limit, 10000), "query": {"bool": {"filter": filters}}, "sort": [{"chunk_index": "asc"}]})
        return [{"id": h.id, **h.payload} for h in hits]

    def get_chunk(self, tenant_id: str, access_tokens: list[str] | None, chunk_id: str) -> dict[str, Any] | None:
        r = self.http.get(f"/{self.collection}/_doc/{chunk_id}")
        if r.status_code != 200:
            return None
        payload = r.json().get("_source", {}).get("payload") or {}
        if not acl_allows(payload, tenant_id, access_tokens):
            return None
        return {"id": chunk_id, **payload}

    def close(self) -> None:
        self.http.close()
