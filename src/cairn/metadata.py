from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from cairn.models import DocumentInfo, Principal

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
  id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
  id TEXT PRIMARY KEY, key_hash TEXT NOT NULL UNIQUE, key_prefix TEXT NOT NULL, tenant_id TEXT NOT NULL,
  user_id TEXT NOT NULL, groups_json TEXT NOT NULL, role TEXT NOT NULL, name TEXT, created_at TEXT NOT NULL,
  revoked INTEGER NOT NULL DEFAULT 0, last_used_at TEXT
);
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, external_id TEXT, title TEXT NOT NULL, filename TEXT NOT NULL,
  content_type TEXT, sha256 TEXT NOT NULL, acl_json TEXT NOT NULL, metadata_json TEXT NOT NULL, status TEXT NOT NULL,
  error TEXT, warnings_json TEXT NOT NULL DEFAULT '[]', chunk_count INTEGER NOT NULL DEFAULT 0, page_count INTEGER,
  image_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS ux_documents_external ON documents(tenant_id, external_id) WHERE external_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS ix_documents_tenant ON documents(tenant_id);
CREATE TABLE IF NOT EXISTS query_log (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, endpoint TEXT NOT NULL, query TEXT NOT NULL,
  mode TEXT NOT NULL, reranked INTEGER NOT NULL, top_k INTEGER NOT NULL, latency_ms REAL NOT NULL,
  n_results INTEGER NOT NULL, top_score REAL, abstained INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_query_log_tenant_time ON query_log(tenant_id, created_at);
CREATE TABLE IF NOT EXISTS feedback (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, user_id TEXT NOT NULL, query_id TEXT NOT NULL, rating INTEGER NOT NULL,
  chunk_id TEXT, comment TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
  id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, dataset_name TEXT NOT NULL, k INTEGER NOT NULL,
  summary_json TEXT NOT NULL, details_json TEXT NOT NULL, created_at TEXT NOT NULL
);
"""


def now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def hash_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


class MetadataStore:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            self._migrate()

    _MIGRATIONS = {
        "documents": {
            "options_json": "TEXT NOT NULL DEFAULT '{}'",
            "figure_count": "INTEGER NOT NULL DEFAULT 0",
            "detected_brands_json": "TEXT NOT NULL DEFAULT '[]'",
        },
        "tenants": {"ingestion_defaults_json": "TEXT NOT NULL DEFAULT '{}'"},
    }

    def _migrate(self) -> None:
        for table, columns in self._MIGRATIONS.items():
            have = {r["name"] for r in self._conn.execute(f"PRAGMA table_info({table})")}
            for col, ddl in columns.items():
                if col not in have:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} {ddl}")

    def _exec(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self._lock:
            return self._conn.execute(sql, params)

    def _all(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, params).fetchall()

    def _one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, params).fetchone()

    # ---------- tenants & keys ----------
    def create_tenant(self, name: str) -> dict[str, Any]:
        tid = "t_" + uuid.uuid4().hex[:12]
        self._exec("INSERT INTO tenants(id, name, created_at) VALUES (?,?,?)", (tid, name, now_iso()))
        return {"id": tid, "name": name}

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM tenants WHERE id=?", (tenant_id,))
        return self._tenant_row(r) if r else None

    def get_tenant_by_name(self, name: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM tenants WHERE name=?", (name,))
        return self._tenant_row(r) if r else None

    def list_tenants(self) -> list[dict[str, Any]]:
        return [self._tenant_row(r) for r in self._all("SELECT * FROM tenants ORDER BY created_at")]

    @staticmethod
    def _tenant_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d["ingestion_defaults"] = json.loads(d.pop("ingestion_defaults_json", None) or "{}")
        return d

    def set_tenant_ingestion_defaults(self, tenant_id: str, defaults: dict[str, Any]) -> None:
        self._exec("UPDATE tenants SET ingestion_defaults_json=? WHERE id=?", (json.dumps(defaults), tenant_id))

    def create_api_key(
        self, tenant_id: str, user_id: str, groups: list[str], role: str, name: str | None = None
    ) -> tuple[str, dict[str, Any]]:
        if not self.get_tenant(tenant_id):
            raise KeyError(f"tenant {tenant_id} not found")
        raw = "cairn_" + secrets.token_urlsafe(32)
        kid = "k_" + uuid.uuid4().hex[:12]
        self._exec(
            "INSERT INTO api_keys(id,key_hash,key_prefix,tenant_id,user_id,groups_json,role,name,created_at) VALUES (?,?,?,?,?,?,?,?,?)",
            (kid, hash_key(raw), raw[:12], tenant_id, user_id, json.dumps(groups), role, name, now_iso()),
        )
        return raw, self.get_api_key(kid)  # type: ignore[return-value]

    def get_api_key(self, key_id: str) -> dict[str, Any] | None:
        r = self._one("SELECT * FROM api_keys WHERE id=?", (key_id,))
        return self._key_row(r) if r else None

    @staticmethod
    def _key_row(r: sqlite3.Row) -> dict[str, Any]:
        d = dict(r)
        d.pop("key_hash", None)
        d["groups"] = json.loads(d.pop("groups_json"))
        d["revoked"] = bool(d["revoked"])
        return d

    def list_api_keys(self, tenant_id: str) -> list[dict[str, Any]]:
        return [self._key_row(r) for r in self._all("SELECT * FROM api_keys WHERE tenant_id=? ORDER BY created_at", (tenant_id,))]

    def revoke_api_key(self, tenant_id: str, key_id: str) -> bool:
        return self._exec("UPDATE api_keys SET revoked=1 WHERE id=? AND tenant_id=?", (key_id, tenant_id)).rowcount > 0

    def authenticate(self, raw_key: str) -> Principal | None:
        r = self._one("SELECT * FROM api_keys WHERE key_hash=? AND revoked=0", (hash_key(raw_key),))
        if not r:
            return None
        self._exec("UPDATE api_keys SET last_used_at=? WHERE id=?", (now_iso(), r["id"]))
        return Principal(
            tenant_id=r["tenant_id"], user_id=r["user_id"], groups=json.loads(r["groups_json"]), role=r["role"], key_id=r["id"]
        )

    # ---------- documents ----------
    def _doc(self, r: sqlite3.Row) -> DocumentInfo:
        d = dict(r)
        return DocumentInfo(
            **{k: v for k, v in d.items() if not k.endswith("_json")},
            acl=json.loads(d["acl_json"]),
            metadata=json.loads(d["metadata_json"]),
            warnings=json.loads(d["warnings_json"]),
            options=json.loads(d.get("options_json") or "{}"),
            detected_brands=json.loads(d.get("detected_brands_json") or "[]"),
        )

    def insert_document(self, doc: dict[str, Any]) -> DocumentInfo:
        ts = now_iso()
        self._exec(
            """INSERT INTO documents(id,tenant_id,external_id,title,filename,content_type,sha256,acl_json,metadata_json,
               options_json,status,created_at,updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                doc["id"], doc["tenant_id"], doc.get("external_id"), doc["title"], doc["filename"], doc.get("content_type"),
                doc["sha256"], json.dumps(doc["acl"]), json.dumps(doc.get("metadata") or {}), json.dumps(doc.get("options") or {}),
                doc.get("status", "pending"), ts, ts,
            ),
        )
        return self.get_document(doc["tenant_id"], doc["id"])  # type: ignore[return-value]

    _UPDATABLE = {
        "title", "filename", "content_type", "sha256", "acl", "metadata", "status", "error", "warnings",
        "chunk_count", "page_count", "image_count", "figure_count", "options", "detected_brands",
    }

    def update_document(self, tenant_id: str, doc_id: str, **fields: Any) -> DocumentInfo | None:
        sets, vals = [], []
        for k, v in fields.items():
            if k not in self._UPDATABLE:
                raise ValueError(f"cannot update field {k}")
            if k in ("acl", "metadata", "warnings", "options", "detected_brands"):
                k, v = f"{k}_json", json.dumps(v)
            sets.append(f"{k}=?")
            vals.append(v)
        sets.append("updated_at=?")
        vals.append(now_iso())
        self._exec(f"UPDATE documents SET {', '.join(sets)} WHERE id=? AND tenant_id=?", (*vals, doc_id, tenant_id))
        return self.get_document(tenant_id, doc_id)

    def get_document(self, tenant_id: str, doc_id: str) -> DocumentInfo | None:
        r = self._one("SELECT * FROM documents WHERE id=? AND tenant_id=?", (doc_id, tenant_id))
        return self._doc(r) if r else None

    def get_document_by_external_id(self, tenant_id: str, external_id: str) -> DocumentInfo | None:
        r = self._one("SELECT * FROM documents WHERE external_id=? AND tenant_id=?", (external_id, tenant_id))
        return self._doc(r) if r else None

    def list_documents(self, tenant_id: str) -> list[DocumentInfo]:
        return [self._doc(r) for r in self._all("SELECT * FROM documents WHERE tenant_id=? ORDER BY created_at", (tenant_id,))]

    def delete_document(self, tenant_id: str, doc_id: str) -> bool:
        return self._exec("DELETE FROM documents WHERE id=? AND tenant_id=?", (doc_id, tenant_id)).rowcount > 0

    # ---------- query log, feedback, monitoring ----------
    def log_query(self, entry: dict[str, Any]) -> None:
        self._exec(
            """INSERT INTO query_log(id,tenant_id,user_id,endpoint,query,mode,reranked,top_k,latency_ms,n_results,top_score,
               abstained,created_at) VALUES (:id,:tenant_id,:user_id,:endpoint,:query,:mode,:reranked,:top_k,:latency_ms,
               :n_results,:top_score,:abstained,:created_at)""",
            {"abstained": 0, "created_at": now_iso(), **entry},
        )

    def query_exists(self, tenant_id: str, query_id: str) -> bool:
        return self._one("SELECT 1 FROM query_log WHERE id=? AND tenant_id=?", (query_id, tenant_id)) is not None

    def add_feedback(self, tenant_id: str, user_id: str, query_id: str, rating: int, chunk_id: str | None, comment: str | None) -> str:
        fid = uuid.uuid4().hex
        self._exec(
            "INSERT INTO feedback(id,tenant_id,user_id,query_id,rating,chunk_id,comment,created_at) VALUES (?,?,?,?,?,?,?,?)",
            (fid, tenant_id, user_id, query_id, rating, chunk_id, comment, now_iso()),
        )
        return fid

    def metrics(self, tenant_id: str, days: int = 7) -> dict[str, Any]:
        since = (datetime.now(UTC) - timedelta(days=days)).isoformat(timespec="seconds")
        rows = self._all("SELECT * FROM query_log WHERE tenant_id=? AND created_at>=? ORDER BY created_at", (tenant_id, since))
        lat = sorted(r["latency_ms"] for r in rows)

        def pct(p: float) -> float | None:
            return round(lat[min(int(p * len(lat)), len(lat) - 1)], 1) if lat else None

        scores = [r["top_score"] for r in rows if r["top_score"] is not None]
        zero = [r for r in rows if r["n_results"] == 0]
        answers = [r for r in rows if r["endpoint"] == "answer"]
        fb = self._all("SELECT rating FROM feedback WHERE tenant_id=? AND created_at>=?", (tenant_id, since))
        gaps = self._all(
            """SELECT query, COUNT(*) AS n FROM query_log WHERE tenant_id=? AND created_at>=? AND (n_results=0 OR abstained=1)
               GROUP BY lower(query) ORDER BY n DESC LIMIT 10""",
            (tenant_id, since),
        )
        daily = self._all(
            """SELECT substr(created_at,1,10) AS day, COUNT(*) AS queries, AVG(latency_ms) AS avg_latency_ms,
               AVG(top_score) AS avg_top_score FROM query_log WHERE tenant_id=? AND created_at>=? GROUP BY day ORDER BY day""",
            (tenant_id, since),
        )
        evals = self._all(
            "SELECT id, dataset_name, k, summary_json, created_at FROM eval_runs WHERE tenant_id=? ORDER BY created_at DESC LIMIT 5",
            (tenant_id,),
        )
        return {
            "window_days": days,
            "queries": len(rows),
            "latency_ms": {"p50": pct(0.5), "p95": pct(0.95), "max": round(lat[-1], 1) if lat else None},
            "zero_result_rate": round(len(zero) / len(rows), 4) if rows else None,
            "abstain_rate": round(sum(r["abstained"] for r in answers) / len(answers), 4) if answers else None,
            "avg_top_score": round(sum(scores) / len(scores), 4) if scores else None,
            "feedback": {
                "count": len(fb),
                "positive_rate": round(sum(1 for f in fb if f["rating"] > 0) / len(fb), 4) if fb else None,
            },
            "content_gaps": [{"query": g["query"], "count": g["n"]} for g in gaps],
            "daily": [dict(d) for d in daily],
            "recent_evals": [
                {"id": e["id"], "dataset": e["dataset_name"], "k": e["k"], "summary": json.loads(e["summary_json"]), "created_at": e["created_at"]}
                for e in evals
            ],
        }

    # ---------- evaluation runs ----------
    def save_eval_run(self, tenant_id: str, dataset_name: str, k: int, summary: Any, details: Any) -> str:
        rid = "ev_" + uuid.uuid4().hex[:12]
        self._exec(
            "INSERT INTO eval_runs(id,tenant_id,dataset_name,k,summary_json,details_json,created_at) VALUES (?,?,?,?,?,?,?)",
            (rid, tenant_id, dataset_name, k, json.dumps(summary), json.dumps(details), now_iso()),
        )
        return rid

    def previous_eval_run(self, tenant_id: str, dataset_name: str, k: int, exclude_id: str) -> dict[str, Any] | None:
        r = self._one(
            "SELECT * FROM eval_runs WHERE tenant_id=? AND dataset_name=? AND k=? AND id<>? ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (tenant_id, dataset_name, k, exclude_id),
        )
        return {"id": r["id"], "summary": json.loads(r["summary_json"]), "created_at": r["created_at"]} if r else None

    def list_eval_runs(self, tenant_id: str) -> list[dict[str, Any]]:
        rows = self._all("SELECT id,dataset_name,k,summary_json,created_at FROM eval_runs WHERE tenant_id=? ORDER BY created_at DESC", (tenant_id,))
        return [{"id": r["id"], "dataset": r["dataset_name"], "k": r["k"], "summary": json.loads(r["summary_json"]), "created_at": r["created_at"]} for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
