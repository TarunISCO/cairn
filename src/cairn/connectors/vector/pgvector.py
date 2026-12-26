"""pgvector on PostgreSQL (self-hosted, RDS/Aurora, Azure Database for PostgreSQL, Cloud SQL, AlloyDB, Neon, Supabase).

Dense leg: HNSW cosine index (iterative scans keep recall under selective filters). Lexical leg: Postgres
full-text search (``tsvector`` + ``ts_rank_cd``) using a configurable text-search configuration — the default
``simple`` configuration tokenises any language. The two legs are combined with reciprocal-rank fusion.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

import sqlalchemy as sa

from cairn.config import Settings
from cairn.connectors.vector import VECTOR, VectorHit, VectorStore, acl_allows, check_metadata_filter, chunk_payload, collection_name, rrf
from cairn.models import Chunk, SearchMode

_WORD = re.compile(r"\w+", re.UNICODE)
_HNSW_MAX_DIM = 2000


def _vec(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.7g}" for x in v) + "]"


@VECTOR.register("pgvector", "postgres", "postgresql")
class PgVectorStore(VectorStore):
    provider = "pgvector"

    def __init__(self, s: Settings, embedder_name: str, dim: int):
        if not re.fullmatch(r"[a-z_]+", s.pgvector_text_config):
            raise ValueError("CAIRN_PGVECTOR_TEXT_CONFIG must be a Postgres text search configuration name")
        self.cfg = s.pgvector_text_config
        name = collection_name(s, embedder_name, dim)
        if len(name) > 55:
            name = name[:46] + "_" + hashlib.sha1(name.encode()).hexdigest()[:8]
        self.collection = name
        self.dim = dim
        self.engine = sa.create_engine(
            s.pgvector_url or s.database_url, pool_pre_ping=True, pool_size=s.db_pool_size, max_overflow=s.db_max_overflow, future=True
        )
        if self.engine.dialect.name != "postgresql":
            raise ValueError("the pgvector connector requires a PostgreSQL URL (CAIRN_PGVECTOR_URL or CAIRN_DATABASE_URL)")
        self._ensure_table()

    def _ensure_table(self) -> None:
        t, h = self.collection, hashlib.sha1(self.collection.encode()).hexdigest()[:10]
        with self.engine.begin() as cx:
            has_ext = cx.execute(sa.text("SELECT 1 FROM pg_extension WHERE extname='vector'")).first()
            if not has_ext:
                cx.execute(sa.text("CREATE EXTENSION IF NOT EXISTS vector"))
        stmts = [
            f"""CREATE TABLE IF NOT EXISTS {t} (
                id text PRIMARY KEY, tenant_id text NOT NULL, doc_id text NOT NULL, chunk_index integer NOT NULL,
                acl text[] NOT NULL, payload jsonb NOT NULL, embedding vector({self.dim}) NOT NULL, fts tsvector NOT NULL)""",
            f"CREATE INDEX IF NOT EXISTS ix_{h}_doc ON {t} (tenant_id, doc_id, chunk_index)",
            f"CREATE INDEX IF NOT EXISTS ix_{h}_acl ON {t} USING gin (acl)",
            f"CREATE INDEX IF NOT EXISTS ix_{h}_fts ON {t} USING gin (fts)",
            f"CREATE INDEX IF NOT EXISTS ix_{h}_meta ON {t} USING gin ((payload -> 'metadata') jsonb_path_ops)",
        ]
        if self.dim <= _HNSW_MAX_DIM:
            stmts.append(f"CREATE INDEX IF NOT EXISTS ix_{h}_hnsw ON {t} USING hnsw (embedding vector_cosine_ops)")
        for stmt in stmts:
            try:
                with self.engine.begin() as cx:
                    cx.execute(sa.text(stmt))
            except sa.exc.IntegrityError:  # concurrent creation by another replica
                pass

    def ping(self) -> None:
        with self.engine.connect() as cx:
            cx.execute(sa.text(f"SELECT 1 FROM {self.collection} LIMIT 1"))

    # ---------- writes ----------
    def upsert(self, chunks: list[Chunk], dense: list[list[float]], sparse: list[tuple[list[int], list[float]]], doc_payload: dict[str, Any], batch_size: int = 256) -> None:
        stmt = sa.text(
            f"""INSERT INTO {self.collection} (id, tenant_id, doc_id, chunk_index, acl, payload, embedding, fts)
                VALUES (:id, :tenant_id, :doc_id, :chunk_index, :acl, CAST(:payload AS jsonb), CAST(:embedding AS vector),
                        to_tsvector('{self.cfg}', :text))
                ON CONFLICT (id) DO UPDATE SET tenant_id=EXCLUDED.tenant_id, doc_id=EXCLUDED.doc_id, chunk_index=EXCLUDED.chunk_index,
                  acl=EXCLUDED.acl, payload=EXCLUDED.payload, embedding=EXCLUDED.embedding, fts=EXCLUDED.fts"""
        )
        rows = []
        for c, dv in zip(chunks, dense, strict=True):
            payload = chunk_payload(c, doc_payload)
            rows.append({
                "id": c.id, "tenant_id": c.tenant_id, "doc_id": c.doc_id, "chunk_index": c.chunk_index,
                "acl": list(payload.get("acl") or []), "payload": json.dumps(payload), "embedding": _vec(dv), "text": c.embed_text,
            })
        for i in range(0, len(rows), batch_size):
            with self.engine.begin() as cx:
                cx.execute(stmt, rows[i : i + batch_size])

    def delete_document(self, tenant_id: str, doc_id: str) -> None:
        with self.engine.begin() as cx:
            cx.execute(sa.text(f"DELETE FROM {self.collection} WHERE tenant_id=:t AND doc_id=:d"), {"t": tenant_id, "d": doc_id})

    def delete_chunks_from(self, tenant_id: str, doc_id: str, min_index: int) -> None:
        with self.engine.begin() as cx:
            cx.execute(
                sa.text(f"DELETE FROM {self.collection} WHERE tenant_id=:t AND doc_id=:d AND chunk_index >= :i"),
                {"t": tenant_id, "d": doc_id, "i": min_index},
            )

    def set_document_payload(self, tenant_id: str, doc_id: str, payload: dict[str, Any]) -> None:
        sets = "payload = payload || CAST(:p AS jsonb)" + (", acl = :acl" if "acl" in payload else "")
        params: dict[str, Any] = {"t": tenant_id, "d": doc_id, "p": json.dumps(payload)}
        if "acl" in payload:
            params["acl"] = list(payload["acl"])
        with self.engine.begin() as cx:
            cx.execute(sa.text(f"UPDATE {self.collection} SET {sets} WHERE tenant_id=:t AND doc_id=:d"), params)

    # ---------- reads ----------
    @staticmethod
    def _where(tenant_id: str, access_tokens: list[str] | None, doc_ids: list[str] | None, metadata_filter: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
        clauses, params = ["tenant_id = :tenant"], {"tenant": tenant_id}
        if access_tokens is not None:
            clauses.append("acl && CAST(:tokens AS text[])")
            params["tokens"] = list(access_tokens)
        if doc_ids:
            clauses.append("doc_id = ANY(CAST(:doc_ids AS text[]))")
            params["doc_ids"] = list(doc_ids)
        for n, (k, v) in enumerate(check_metadata_filter(metadata_filter).items()):
            # jsonb containment matches scalars and also arrays that contain the value (e.g. brands).
            clauses.append(f"(payload -> 'metadata' -> :mk{n}) @> CAST(:mv{n} AS jsonb)")
            params[f"mk{n}"], params[f"mv{n}"] = k, json.dumps(v)
        return " AND ".join(clauses), params

    def _dense(self, where: str, params: dict[str, Any], dense: list[float], limit: int) -> list[VectorHit]:
        sql = sa.text(
            f"""SELECT id, payload, 1 - (embedding <=> CAST(:q AS vector)) AS score FROM {self.collection}
                WHERE {where} ORDER BY embedding <=> CAST(:q AS vector) LIMIT :limit"""
        )
        with self.engine.begin() as cx:
            cx.execute(sa.text("SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true)"))
            rows = cx.execute(sql, {**params, "q": _vec(dense), "limit": limit}).mappings().all()
        hits = [VectorHit(id=r["id"], score=float(r["score"]), payload=r["payload"]) for r in rows]
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def _lexical(self, where: str, params: dict[str, Any], query_text: str, limit: int) -> list[VectorHit]:
        words = list(dict.fromkeys(w.lower() for w in _WORD.findall(query_text)))[:64]
        if not words:
            return []
        sql = sa.text(
            f"""SELECT id, payload, ts_rank_cd(fts, q) AS score
                FROM {self.collection}, to_tsquery('{self.cfg}', :tsq) AS q
                WHERE {where} AND fts @@ q ORDER BY score DESC LIMIT :limit"""
        )
        tsq = " | ".join(f"'{w}'" for w in words)
        with self.engine.connect() as cx:
            rows = cx.execute(sql, {**params, "tsq": tsq, "limit": limit}).mappings().all()
        return [VectorHit(id=r["id"], score=float(r["score"]), payload=r["payload"]) for r in rows]

    def search(
        self, tenant_id: str, access_tokens: list[str] | None, query_text: str, dense: list[float] | None,
        sparse: tuple[list[int], list[float]] | None, mode: SearchMode, limit: int, prefetch_limit: int | None = None,
        doc_ids: list[str] | None = None, metadata_filter: dict[str, Any] | None = None,
    ) -> list[VectorHit]:
        where, params = self._where(tenant_id, access_tokens, doc_ids, metadata_filter)
        if mode == "dense":
            return self._dense(where, params, dense, limit)  # type: ignore[arg-type]
        if mode == "sparse":
            return self._lexical(where, params, query_text, limit)
        n = max(prefetch_limit or limit, limit)
        lexical = self._lexical(where, params, query_text, n)
        if not lexical:
            return self._dense(where, params, dense, limit)  # type: ignore[arg-type]
        return rrf([self._dense(where, params, dense, n), lexical], limit)  # type: ignore[arg-type]

    def get_chunks(self, tenant_id: str, access_tokens: list[str] | None, doc_id: str, indices: list[int] | None = None, limit: int = 1000) -> list[dict[str, Any]]:
        where, params = self._where(tenant_id, access_tokens, [doc_id], None)
        if indices is not None:
            where += " AND chunk_index = ANY(CAST(:idx AS integer[]))"
            params["idx"] = list(indices)
        sql = sa.text(f"SELECT id, payload FROM {self.collection} WHERE {where} ORDER BY chunk_index LIMIT :limit")
        with self.engine.connect() as cx:
            rows = cx.execute(sql, {**params, "limit": limit}).mappings().all()
        return [{"id": r["id"], **r["payload"]} for r in rows]

    def get_chunk(self, tenant_id: str, access_tokens: list[str] | None, chunk_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as cx:
            r = cx.execute(sa.text(f"SELECT id, payload FROM {self.collection} WHERE id=:id"), {"id": chunk_id}).mappings().first()
        if not r or not acl_allows(r["payload"], tenant_id, access_tokens):
            return None
        return {"id": r["id"], **r["payload"]}

    def close(self) -> None:
        self.engine.dispose()
