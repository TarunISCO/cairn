"""Metadata connectors: tenants, API keys, documents, query log, feedback and evaluation runs.

The built-in ``sql`` connector uses SQLAlchemy Core, so any SQLAlchemy-supported database works by URL
(PostgreSQL and MySQL are tested; SQL Server and Oracle via their drivers). It holds a connection pool and no
process-wide lock, so API replicas and workers scale horizontally against the same database.
"""

from __future__ import annotations

import hashlib
import logging
import secrets
import uuid
from abc import ABC, abstractmethod
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects import mysql

from cairn.config import Settings
from cairn.connectors.registry import Registry
from cairn.models import DocumentInfo, Principal

log = logging.getLogger("cairn.metadata")


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(ts: datetime | None) -> str | None:
    if ts is None:
        return None
    if ts.tzinfo is None:  # MySQL / SQL Server return naive UTC
        ts = ts.replace(tzinfo=UTC)
    return ts.astimezone(UTC).isoformat(timespec="seconds")


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


class MetadataStore(ABC):
    """Interface every metadata connector implements."""

    # tenants & keys
    @abstractmethod
    def create_tenant(self, name: str) -> dict[str, Any]: ...
    @abstractmethod
    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def get_tenant_by_name(self, name: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def list_tenants(self) -> list[dict[str, Any]]: ...
    @abstractmethod
    def set_tenant_ingestion_defaults(self, tenant_id: str, defaults: dict[str, Any]) -> None: ...
    @abstractmethod
    def create_api_key(
        self, tenant_id: str, user_id: str, groups: list[str], role: str, name: str | None = None
    ) -> tuple[str, dict[str, Any]]: ...
    @abstractmethod
    def get_api_key(self, key_id: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def list_api_keys(self, tenant_id: str) -> list[dict[str, Any]]: ...
    @abstractmethod
    def revoke_api_key(self, tenant_id: str, key_id: str) -> bool: ...
    @abstractmethod
    def authenticate(self, raw_key: str) -> Principal | None: ...

    # documents
    @abstractmethod
    def insert_document(self, doc: dict[str, Any]) -> DocumentInfo: ...
    @abstractmethod
    def update_document(self, tenant_id: str, doc_id: str, **fields: Any) -> DocumentInfo | None: ...
    @abstractmethod
    def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None: ...
    @abstractmethod
    def get_document_by_external_id(self, tenant_id: str, external_id: str) -> DocumentInfo | None: ...
    @abstractmethod
    def list_documents(self, tenant_id: str) -> list[DocumentInfo]: ...
    @abstractmethod
    def delete_document(self, tenant_id: str, doc_id: str) -> bool: ...
    @abstractmethod
    def find_stale_documents(self, statuses: list[str], updated_before: datetime | None) -> list[tuple[str, str]]:
        """(tenant_id, doc_id) of documents in ``statuses`` last updated before ``updated_before`` (None = any time)."""

    # query log, feedback, monitoring, evaluation
    @abstractmethod
    def log_query(self, entry: dict[str, Any]) -> None: ...
    @abstractmethod
    def query_exists(self, tenant_id: str, query_id: str) -> bool: ...
    @abstractmethod
    def add_feedback(self, tenant_id: str, user_id: str, query_id: str, rating: int, chunk_id: str | None, comment: str | None) -> str: ...
    @abstractmethod
    def metrics(self, tenant_id: str, days: int = 7) -> dict[str, Any]: ...
    @abstractmethod
    def save_eval_run(self, tenant_id: str, dataset_name: str, k: int, summary: Any, details: Any) -> str: ...
    @abstractmethod
    def previous_eval_run(self, tenant_id: str, dataset_name: str, k: int, exclude_id: str) -> dict[str, Any] | None: ...
    @abstractmethod
    def list_eval_runs(self, tenant_id: str) -> list[dict[str, Any]]: ...

    # lifecycle
    @abstractmethod
    def ping(self) -> None:
        """Raise if the backend is unreachable."""

    @abstractmethod
    def close(self) -> None: ...


METADATA: Registry[MetadataStore] = Registry("metadata")


def build_metadata_store(s: Settings) -> MetadataStore:
    return METADATA.create(s.metadata_provider, s)


# ---------------------------------------------------------------------------------------------------- SQL connector
_TS = sa.DateTime(timezone=True).with_variant(mysql.DATETIME(fsp=6), "mysql", "mariadb")
_ID = sa.String(64)

schema = sa.MetaData()

tenants = sa.Table(
    "cairn_tenants", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("name", sa.String(100), nullable=False, unique=True),
    sa.Column("ingestion_defaults", sa.JSON, nullable=False),
    sa.Column("created_at", _TS, nullable=False),
)

api_keys = sa.Table(
    "cairn_api_keys", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("key_hash", sa.String(64), nullable=False, unique=True),
    sa.Column("key_prefix", sa.String(16), nullable=False),
    sa.Column("tenant_id", _ID, nullable=False, index=True),
    sa.Column("user_id", sa.String(200), nullable=False),
    sa.Column("groups", sa.JSON, nullable=False),
    sa.Column("role", sa.String(20), nullable=False),
    sa.Column("name", sa.String(200)),
    sa.Column("created_at", _TS, nullable=False),
    sa.Column("revoked", sa.Boolean, nullable=False, default=False),
    sa.Column("last_used_at", _TS),
)

documents = sa.Table(
    "cairn_documents", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("tenant_id", _ID, nullable=False),
    sa.Column("external_id", sa.String(255)),
    sa.Column("title", sa.String(500), nullable=False),
    sa.Column("filename", sa.String(500), nullable=False),
    sa.Column("content_type", sa.String(200)),
    sa.Column("sha256", sa.String(64), nullable=False),
    sa.Column("acl", sa.JSON, nullable=False),
    sa.Column("metadata", sa.JSON, nullable=False),
    sa.Column("options", sa.JSON, nullable=False),
    sa.Column("status", sa.String(20), nullable=False),
    sa.Column("error", sa.Text),
    sa.Column("warnings", sa.JSON, nullable=False),
    sa.Column("chunk_count", sa.Integer, nullable=False, default=0),
    sa.Column("page_count", sa.Integer),
    sa.Column("image_count", sa.Integer, nullable=False, default=0),
    sa.Column("figure_count", sa.Integer, nullable=False, default=0),
    sa.Column("detected_brands", sa.JSON, nullable=False),
    sa.Column("created_at", _TS, nullable=False),
    sa.Column("updated_at", _TS, nullable=False),
    sa.Index("ix_cairn_documents_tenant_created", "tenant_id", "created_at"),
    sa.Index("ix_cairn_documents_status_updated", "status", "updated_at"),
)
# Unique per tenant when set. Postgres/MySQL allow repeated NULLs natively; SQL Server needs a filtered index.
sa.Index(
    "ux_cairn_documents_external", documents.c.tenant_id, documents.c.external_id, unique=True,
    mssql_where=documents.c.external_id.isnot(None),
)

query_log = sa.Table(
    "cairn_query_log", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("tenant_id", _ID, nullable=False),
    sa.Column("user_id", sa.String(200), nullable=False),
    sa.Column("endpoint", sa.String(20), nullable=False),
    sa.Column("query", sa.Text, nullable=False),
    sa.Column("mode", sa.String(10), nullable=False),
    sa.Column("reranked", sa.Boolean, nullable=False),
    sa.Column("top_k", sa.Integer, nullable=False),
    sa.Column("latency_ms", sa.Float, nullable=False),
    sa.Column("n_results", sa.Integer, nullable=False),
    sa.Column("top_score", sa.Float),
    sa.Column("abstained", sa.Boolean, nullable=False, default=False),
    sa.Column("created_at", _TS, nullable=False),
    sa.Index("ix_cairn_query_log_tenant_time", "tenant_id", "created_at"),
)

feedback = sa.Table(
    "cairn_feedback", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("tenant_id", _ID, nullable=False),
    sa.Column("user_id", sa.String(200), nullable=False),
    sa.Column("query_id", _ID, nullable=False),
    sa.Column("rating", sa.Integer, nullable=False),
    sa.Column("chunk_id", _ID),
    sa.Column("comment", sa.Text),
    sa.Column("created_at", _TS, nullable=False),
    sa.Index("ix_cairn_feedback_tenant_time", "tenant_id", "created_at"),
)

eval_runs = sa.Table(
    "cairn_eval_runs", schema,
    sa.Column("id", _ID, primary_key=True),
    sa.Column("tenant_id", _ID, nullable=False),
    sa.Column("dataset_name", sa.String(200), nullable=False),
    sa.Column("k", sa.Integer, nullable=False),
    sa.Column("summary", sa.JSON, nullable=False),
    sa.Column("details", sa.JSON, nullable=False),
    sa.Column("created_at", _TS, nullable=False),
    sa.Index("ix_cairn_eval_runs_tenant", "tenant_id", "dataset_name", "created_at"),
)

schema_version = sa.Table(
    "cairn_schema_version", schema,
    sa.Column("id", sa.Integer, primary_key=True, autoincrement=False),
    sa.Column("version", sa.Integer, nullable=False),
    sa.Column("applied_at", _TS, nullable=False),
)

# Ordered schema migrations applied after the baseline (version 1 = tables above). Append, never edit.
_MIGRATIONS: list[tuple[int, str]] = []
SCHEMA_VERSION = 1 + len(_MIGRATIONS)

_JSON_FIELDS = {"acl", "metadata", "warnings", "options", "detected_brands"}
_UPDATABLE = {
    "title", "filename", "content_type", "sha256", "acl", "metadata", "status", "error", "warnings",
    "chunk_count", "page_count", "image_count", "figure_count", "options", "detected_brands",
}
_LAST_USED_DEBOUNCE = timedelta(seconds=60)


@METADATA.register("sql", "postgres", "postgresql", "mysql", "mssql", "oracle")
class SqlMetadataStore(MetadataStore):
    def __init__(self, s: Settings, url: str | None = None, auto_migrate: bool = True):
        url = url or s.database_url
        kwargs: dict[str, Any] = {"pool_pre_ping": True, "echo": s.db_echo, "future": True}
        if not url.startswith("sqlite"):
            kwargs.update(pool_size=s.db_pool_size, max_overflow=s.db_max_overflow, pool_recycle=1800)
        self.engine = sa.create_engine(url, **kwargs)
        self.dialect = self.engine.dialect.name
        if auto_migrate:
            self.migrate()

    # ---------- schema ----------
    def migrate(self) -> None:
        try:
            schema.create_all(self.engine, checkfirst=True)
        except sa.exc.DBAPIError:
            # Another replica created the tables concurrently; verify they are there now.
            schema.create_all(self.engine, checkfirst=True)
        with self.engine.begin() as cx:
            row = cx.execute(sa.select(schema_version.c.version).where(schema_version.c.id == 1)).first()
            current = row[0] if row else 1
            for version, ddl in _MIGRATIONS:
                if version > current:
                    cx.execute(sa.text(ddl))
                    current = version
            if row is None:
                try:
                    with cx.begin_nested():
                        cx.execute(schema_version.insert().values(id=1, version=current, applied_at=utcnow()))
                except sa.exc.IntegrityError:
                    pass
            else:
                cx.execute(schema_version.update().where(schema_version.c.id == 1).values(version=current, applied_at=utcnow()))

    def ping(self) -> None:
        with self.engine.connect() as cx:
            cx.execute(sa.text("SELECT 1"))

    def close(self) -> None:
        self.engine.dispose()

    def _one(self, stmt: Any) -> Any:
        with self.engine.connect() as cx:
            return cx.execute(stmt).mappings().first()

    def _all(self, stmt: Any) -> list[Any]:
        with self.engine.connect() as cx:
            return list(cx.execute(stmt).mappings().all())

    def _write(self, stmt: Any) -> int:
        with self.engine.begin() as cx:
            return cx.execute(stmt).rowcount

    # ---------- tenants & keys ----------
    @staticmethod
    def _tenant(r: Any) -> dict[str, Any]:
        return {"id": r["id"], "name": r["name"], "created_at": iso(r["created_at"]), "ingestion_defaults": r["ingestion_defaults"] or {}}

    def create_tenant(self, name: str) -> dict[str, Any]:
        tid = "t_" + uuid.uuid4().hex[:12]
        self._write(tenants.insert().values(id=tid, name=name, ingestion_defaults={}, created_at=utcnow()))
        return {"id": tid, "name": name}

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        r = self._one(sa.select(tenants).where(tenants.c.id == tenant_id))
        return self._tenant(r) if r else None

    def get_tenant_by_name(self, name: str) -> dict[str, Any] | None:
        r = self._one(sa.select(tenants).where(tenants.c.name == name))
        return self._tenant(r) if r else None

    def list_tenants(self) -> list[dict[str, Any]]:
        return [self._tenant(r) for r in self._all(sa.select(tenants).order_by(tenants.c.created_at))]

    def set_tenant_ingestion_defaults(self, tenant_id: str, defaults: dict[str, Any]) -> None:
        self._write(tenants.update().where(tenants.c.id == tenant_id).values(ingestion_defaults=defaults))

    @staticmethod
    def _key(r: Any) -> dict[str, Any]:
        return {
            "id": r["id"], "key_prefix": r["key_prefix"], "tenant_id": r["tenant_id"], "user_id": r["user_id"],
            "groups": list(r["groups"] or []), "role": r["role"], "name": r["name"], "created_at": iso(r["created_at"]),
            "revoked": bool(r["revoked"]), "last_used_at": iso(r["last_used_at"]),
        }

    def create_api_key(
        self, tenant_id: str, user_id: str, groups: list[str], role: str, name: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        if not self.get_tenant(tenant_id):
            raise KeyError(f"tenant {tenant_id} not found")
        raw = "cairn_" + secrets.token_urlsafe(32)
        kid = "k_" + uuid.uuid4().hex[:12]
        self._write(
            api_keys.insert().values(
                id=kid, key_hash=hash_key(raw), key_prefix=raw[:12], tenant_id=tenant_id, user_id=user_id,
                groups=list(groups), role=role, name=name, created_at=utcnow(), revoked=False,
            )
        )
        return raw, self.get_api_key(kid)  # type: ignore[return-value]

    def get_api_key(self, key_id: str) -> dict[str, Any] | None:
        r = self._one(sa.select(api_keys).where(api_keys.c.id == key_id))
        return self._key(r) if r else None

    def list_api_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        rows = self._all(sa.select(api_keys).where(api_keys.c.tenant_id == tenant_id).order_by(api_keys.c.created_at))
        return [self._key(r) for r in rows]

    def revoke_api_key(self, tenant_id: str, key_id: str) -> bool:
        stmt = api_keys.update().where(api_keys.c.id == key_id, api_keys.c.tenant_id == tenant_id).values(revoked=True)
        return self._write(stmt) > 0

    def authenticate(self, raw_key: str) -> Principal | None:
        r = self._one(sa.select(api_keys).where(api_keys.c.key_hash == hash_key(raw_key), api_keys.c.revoked.is_(False)))
        if not r:
            return None
        now = utcnow()
        last = r["last_used_at"]
        if last is not None and last.tzinfo is None:
            last = last.replace(tzinfo=UTC)
        if last is None or now - last > _LAST_USED_DEBOUNCE:  # avoid a database write on every request
            self._write(api_keys.update().where(api_keys.c.id == r["id"]).values(last_used_at=now))
        return Principal(tenant_id=r["tenant_id"], user_id=r["user_id"], groups=list(r["groups"] or []), role=r["role"], key_id=r["id"])

    # ---------- documents ----------
    @staticmethod
    def _doc(r: Any) -> DocumentInfo:
        d = dict(r)
        d["created_at"], d["updated_at"] = iso(d["created_at"]), iso(d["updated_at"])
        for k in ("acl", "warnings", "detected_brands"):
            d[k] = list(d[k] or [])
        for k in ("metadata", "options"):
            d[k] = dict(d[k] or {})
        return DocumentInfo(**d)

    def insert_document(self, doc: dict[str, Any]) -> DocumentInfo:
        ts = utcnow()
        self._write(
            documents.insert().values(
                id=doc["id"], tenant_id=doc["tenant_id"], external_id=doc.get("external_id"), title=doc["title"],
                filename=doc["filename"], content_type=doc.get("content_type"), sha256=doc["sha256"], acl=list(doc["acl"]),
                metadata=doc.get("metadata") or {}, options=doc.get("options") or {}, status=doc.get("status", "pending"),
                warnings=[], detected_brands=[], chunk_count=0, image_count=0, figure_count=0, created_at=ts, updated_at=ts,
            )
        )
        return self.get_document(doc["tenant_id"], doc["id"])  # type: ignore[return-value]

    def update_document(self, tenant_id: str, doc_id: str, **fields: Any) -> DocumentInfo | None:
        for k in fields:
            if k not in _UPDATABLE:
                raise ValueError(f"cannot update field {k}")
        values = {k: (v if k not in _JSON_FIELDS else (list(v) if isinstance(v, list | tuple) else v)) for k, v in fields.items()}
        values["updated_at"] = utcnow()
        self._write(documents.update().where(documents.c.id == doc_id, documents.c.tenant_id == tenant_id).values(**values))
        return self.get_document(tenant_id, doc_id)

    def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        r = self._one(sa.select(documents).where(documents.c.id == doc_id, documents.c.tenant_id == tenant_id))
        return self._doc(r) if r else None

    def get_document_by_external_id(self, tenant_id: str, external_id: str) -> DocumentInfo | None:
        r = self._one(sa.select(documents).where(documents.c.external_id == external_id, documents.c.tenant_id == tenant_id))
        return self._doc(r) if r else None

    def list_documents(self, tenant_id: str) -> list[DocumentInfo]:
        rows = self._all(sa.select(documents).where(documents.c.tenant_id == tenant_id).order_by(documents.c.created_at, documents.c.id))
        return [self._doc(r) for r in rows]

    def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        return self._write(documents.delete().where(documents.c.id == doc_id, documents.c.tenant_id == tenant_id)) > 0

    def find_stale_documents(self, statuses: list[str], updated_before: datetime | None) -> list[tuple[str, str]]:
        stmt = sa.select(documents.c.tenant_id, documents.c.id).where(documents.c.status.in_(statuses))
        if updated_before is not None:
            stmt = stmt.where(documents.c.updated_at < updated_before)
        return [(r["tenant_id"], r["id"]) for r in self._all(stmt.order_by(documents.c.updated_at))]

    # ---------- query log, feedback, monitoring ----------
    def log_query(self, entry: dict[str, Any]) -> None:
        row = {"abstained": False, **entry, "created_at": utcnow()}
        row["reranked"], row["abstained"] = bool(row["reranked"]), bool(row["abstained"])
        self._write(query_log.insert().values(**row))

    def query_exists(self, tenant_id: str, query_id: str) -> bool:
        return self._one(sa.select(query_log.c.id).where(query_log.c.id == query_id, query_log.c.tenant_id == tenant_id)) is not None

    def add_feedback(self, tenant_id: str, user_id: str, query_id: str, rating: int, chunk_id: str | None, comment: str | None) -> str:
        fid = uuid.uuid4().hex
        self._write(
            feedback.insert().values(
                id=fid, tenant_id=tenant_id, user_id=user_id, query_id=query_id, rating=rating, chunk_id=chunk_id,
                comment=comment, created_at=utcnow(),
            )
        )
        return fid

    def metrics(self, tenant_id: str, days: int = 7) -> dict[str, Any]:
        since = utcnow() - timedelta(days=days)
        rows = self._all(
            sa.select(query_log).where(query_log.c.tenant_id == tenant_id, query_log.c.created_at >= since).order_by(query_log.c.created_at)
        )
        lat = sorted(r["latency_ms"] for r in rows)

        def pct(p: float) -> float | None:
            return round(lat[min(int(p * len(lat)), len(lat) - 1)], 1) if lat else None

        scores = [r["top_score"] for r in rows if r["top_score"] is not None]
        answers = [r for r in rows if r["endpoint"] == "answer"]
        fb = self._all(sa.select(feedback.c.rating).where(feedback.c.tenant_id == tenant_id, feedback.c.created_at >= since))

        gaps: dict[str, list[Any]] = {}
        for r in rows:
            if r["n_results"] == 0 or r["abstained"]:
                key = r["query"].strip().lower()
                gaps.setdefault(key, [r["query"], 0])[1] += 1
        top_gaps = sorted(gaps.values(), key=lambda g: -g[1])[:10]

        by_day: dict[str, list[Any]] = defaultdict(list)
        for r in rows:
            by_day[iso(r["created_at"])[:10]].append(r)  # type: ignore[index]
        daily = []
        for day in sorted(by_day):
            items = by_day[day]
            ts = [i["top_score"] for i in items if i["top_score"] is not None]
            daily.append({
                "day": day, "queries": len(items),
                "avg_latency_ms": sum(i["latency_ms"] for i in items) / len(items),
                "avg_top_score": sum(ts) / len(ts) if ts else None,
            })
        evals = self._all(
            sa.select(eval_runs.c.id, eval_runs.c.dataset_name, eval_runs.c.k, eval_runs.c.summary, eval_runs.c.created_at)
            .where(eval_runs.c.tenant_id == tenant_id).order_by(eval_runs.c.created_at.desc()).limit(5)
        )
        return {
            "window_days": days,
            "queries": len(rows),
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": round(lat[-1], 1) if lat else None},
            "zero_result_rate": round(sum(1 for r in rows if r["n_results"] == 0) / len(rows), 4) if rows else None,
            "abstain_rate": round(sum(1 for r in answers if r["abstained"]) / len(answers), 4) if answers else None,
            "avg_top_score": round(sum(scores) / len(scores), 4) if scores else None,
            "feedback": {
                "count": len(fb),
                "positive_rate": round(sum(1 for f in fb if f["rating"] > 0) / len(fb), 4) if fb else None,
            },
            "content_gaps": [{"query": q, "count": n} for q, n in top_gaps],
            "daily": daily,
            "recent_evals": [
                {"id": e["id"], "dataset": e["dataset_name"], "k": e["k"], "summary": e["summary"], "created_at": iso(e["created_at"])}
                for e in evals
            ],
        }

    # ---------- evaluation runs ----------
    def save_eval_run(self, tenant_id: str, dataset_name: str, k: int, summary: Any, details: Any) -> str:
        rid = "ev_" + uuid.uuid4().hex[:12]
        self._write(
            eval_runs.insert().values(
                id=rid, tenant_id=tenant_id, dataset_name=dataset_name, k=k, summary=summary, details=details, created_at=utcnow()
            )
        )
        return rid

    def previous_eval_run(self, tenant_id: str, dataset_name: str, k: int, exclude_id: str) -> dict[str, Any] | None:
        r = self._one(
            sa.select(eval_runs)
            .where(eval_runs.c.tenant_id == tenant_id, eval_runs.c.dataset_name == dataset_name, eval_runs.c.k == k, eval_runs.c.id != exclude_id)
            .order_by(eval_runs.c.created_at.desc())
            .limit(1)
        )
        return {"id": r["id"], "summary": r["summary"], "created_at": iso(r["created_at"])} if r else None

    def list_eval_runs(self, tenant_id: str) -> list[dict[str, Any]]:
        rows = self._all(
            sa.select(eval_runs.c.id, eval_runs.c.dataset_name, eval_runs.c.k, eval_runs.c.summary, eval_runs.c.created_at)
            .where(eval_runs.c.tenant_id == tenant_id).order_by(eval_runs.c.created_at.desc())
        )
        return [{"id": r["id"], "dataset": r["dataset_name"], "k": r["k"], "summary": r["summary"], "created_at": iso(r["created_at"])} for r in rows]
