"""Conformance tests: every connector implementation must behave identically. Each runs against a real container."""

from __future__ import annotations

import threading
import time
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from cairn.connectors import build_cache, build_metadata_store, build_object_store, build_queue
from cairn.connectors.storage import LocalObjectStore

from conftest import INFRA, fresh_database, make_settings, require


# ---------------------------------------------------------------- metadata (SQL databases)
@pytest.fixture(params=["postgres", "mysql"])
def meta(request, tmp_path):
    if request.param != "postgres":
        require(request.param)
    store = build_metadata_store(make_settings(tmp_path, database_url=fresh_database(request.param)))
    yield store
    store.close()


def test_metadata_tenants_and_keys(meta):
    t = meta.create_tenant("acme")
    assert meta.get_tenant(t["id"])["name"] == "acme" and meta.get_tenant_by_name("acme")["id"] == t["id"]
    meta.set_tenant_ingestion_defaults(t["id"], {"images": "describe"})
    assert meta.get_tenant(t["id"])["ingestion_defaults"] == {"images": "describe"}

    raw, info = meta.create_api_key(t["id"], user_id="nora", groups=["clinical"], role="reader")
    p = meta.authenticate(raw)
    assert p and p.tenant_id == t["id"] and p.user_id == "nora" and p.groups == ["clinical"] and p.role == "reader"
    assert meta.authenticate(raw + "x") is None
    assert [k["id"] for k in meta.list_api_keys(t["id"])] == [info["id"]]
    assert meta.revoke_api_key(t["id"], info["id"]) and meta.authenticate(raw) is None


def test_metadata_documents_and_analytics(meta):
    t = meta.create_tenant("acme")["id"]
    doc = meta.insert_document({
        "id": "d_1", "tenant_id": t, "external_id": "ext-1", "title": "Manual", "filename": "m.pdf", "content_type": "application/pdf",
        "sha256": "abc", "acl": ["group:biomed"], "metadata": {"model": "VP-300", "rev": 3}, "options": {"images": "attach"},
    })
    assert doc.status == "pending" and doc.metadata == {"model": "VP-300", "rev": 3}
    meta.update_document(t, "d_1", status="ready", chunk_count=12, warnings=["w"], detected_brands=["Acme"])
    got = meta.get_document_by_external_id(t, "ext-1")
    assert got.status == "ready" and got.chunk_count == 12 and got.warnings == ["w"] and got.detected_brands == ["Acme"]
    assert [d.id for d in meta.list_documents(t)] == ["d_1"]
    assert meta.get_document("other-tenant", "d_1") is None

    meta.update_document(t, "d_1", status="processing")
    future = datetime.now(timezone.utc) + timedelta(minutes=1)
    assert meta.find_stale_documents(["processing"], future) == [(t, "d_1")]
    assert meta.find_stale_documents(["processing"], future - timedelta(hours=1)) == []

    meta.log_query({"id": "q1", "tenant_id": t, "user_id": "u", "endpoint": "search", "query": "occlusion", "mode": "hybrid",
                    "reranked": False, "top_k": 5, "n_results": 0, "top_score": None, "latency_ms": 12.5})
    assert meta.query_exists(t, "q1") and not meta.query_exists(t, "nope")
    meta.add_feedback(t, "u", "q1", -1, None, "missing")
    m = meta.metrics(t)
    assert m["queries"] == 1 and m["content_gaps"][0]["query"] == "occlusion"

    run = meta.save_eval_run(t, "ds", 5, {"hybrid": {"recall": 0.5}}, [{"q": 1}])
    assert meta.previous_eval_run(t, "ds", 5, exclude_id="none")["id"] == run
    assert len(meta.list_eval_runs(t)) == 1
    assert meta.delete_document(t, "d_1") and meta.get_document(t, "d_1") is None


# ---------------------------------------------------------------- object storage
@pytest.fixture(params=["local", "s3", "azure"])
def storage(request, tmp_path):
    if request.param == "azure":
        require("azurite")
    overrides = {
        "local": {"storage_provider": "local", "storage_path": tmp_path / "files"},
        "s3": {},
        "azure": {"storage_provider": "azure", "azure_storage_connection_string": INFRA["azurite"],
                  "azure_storage_container": "cairn-test", "azure_storage_create_container": True},
    }[request.param]
    store = build_object_store(make_settings(tmp_path, **overrides))
    yield store
    store.close()


def test_storage_roundtrip(storage):
    storage.ping()
    storage.put("t1/d1/source.pdf", b"%PDF-1.7 data", "application/pdf")
    storage.put("t1/d1/images/p1.png", b"\x89PNG", "image/png")
    storage.put("t1/d2/source.md", b"# hi")
    assert storage.get("t1/d1/source.pdf") == b"%PDF-1.7 data"
    assert storage.get("t1/missing") is None and not storage.exists("t1/missing") and storage.exists("t1/d2/source.md")
    assert sorted(storage.list("t1/d1/")) == ["t1/d1/images/p1.png", "t1/d1/source.pdf"]
    storage.put("t1/d1/source.pdf", b"v2")  # overwrite
    assert storage.get("t1/d1/source.pdf") == b"v2"
    storage.delete_prefix("t1/d1/")
    assert storage.list("t1/d1/") == [] and storage.get("t1/d2/source.md") == b"# hi"
    with pytest.raises(ValueError):
        storage.put("t1/../escape", b"x")


def test_storage_prefix_isolation(tmp_path):
    a = build_object_store(make_settings(tmp_path))
    b = build_object_store(make_settings(tmp_path))
    a.put("k", b"a")
    assert b.get("k") is None and a.get("k") == b"a"


def test_local_storage_blocks_traversal(tmp_path):
    store = LocalObjectStore(make_settings(tmp_path, storage_provider="local", storage_path=tmp_path / "root"))
    with pytest.raises(ValueError):
        store.put("../../etc/passwd", b"x")


# ---------------------------------------------------------------- cache
@pytest.fixture(params=["memory", "redis"])
def cache(request, tmp_path):
    c = build_cache(make_settings(tmp_path, cache_provider=request.param))
    yield c
    c.close()


def test_cache_semantics(cache):
    cache.ping()
    assert cache.get("missing") is None
    cache.set("k", b"\x00binary\xff")
    assert cache.get("k") == b"\x00binary\xff"
    cache.delete("k")
    assert cache.get("k") is None
    assert [cache.incr("n", ttl_s=60) for _ in range(3)] == [1, 2, 3]
    cache.set("ttl", b"v", ttl_s=1)
    time.sleep(1.3)
    assert cache.get("ttl") is None


# ---------------------------------------------------------------- job queues
QUEUE_CASES = {
    "inline": {},
    "redis": {"queue_provider": "redis"},
    "sqs": {"queue_provider": "sqs", "aws_endpoint_url": INFRA["elasticmq"], "aws_region": "us-east-1",
            "aws_access_key_id": "x", "aws_secret_access_key": "x"},
    "azure-servicebus": {"queue_provider": "azure-servicebus", "azure_servicebus_connection_string": INFRA["servicebus"]},
}


def _queue_settings(tmp_path, kind):
    if kind == "sqs":
        require("elasticmq")
    if kind == "azure-servicebus":
        require("servicebus")
    name = "cairn-ingest" if kind == "azure-servicebus" else f"q-{uuid.uuid4().hex[:8]}"  # emulator queues are pre-declared
    return make_settings(tmp_path, queue_name=name, queue_max_attempts=3, worker_concurrency=2, **QUEUE_CASES[kind])


def _drain(q, seconds=3.0):
    stop = threading.Event()
    t = threading.Thread(target=q.consume, args=(lambda job, attempt, final: None, stop), daemon=True)
    t.start()
    time.sleep(seconds)
    stop.set()
    t.join(15)


@pytest.mark.parametrize("kind", list(QUEUE_CASES))
def test_queue_retries_and_dead_letters(tmp_path, kind):
    q = build_queue(_queue_settings(tmp_path, kind))
    if kind == "inline":
        q.backoff_s = 0.01
    if kind == "azure-servicebus":
        _drain(q)  # shared emulator queue: discard leftovers from earlier runs
    calls: dict[str, list[tuple[int, bool]]] = {}
    lock = threading.Lock()
    done = threading.Event()

    def handler(job, attempt, final):
        with lock:
            calls.setdefault(job["doc_id"], []).append((attempt, final))
            if len(calls.get("ok", [])) == 1 and len(calls.get("flaky", [])) == 2 and len(calls.get("bad", [])) == 3:
                done.set()
        if job["doc_id"] == "bad" or (job["doc_id"] == "flaky" and attempt == 1):
            raise RuntimeError("transient")

    stop = threading.Event()
    q.attach(handler)
    threads = [] if kind == "inline" else [threading.Thread(target=q.consume, args=(handler, stop), daemon=True) for _ in range(2)]
    for t in threads:
        t.start()
    try:
        q.ping()
        for doc in ("ok", "flaky", "bad"):
            q.enqueue({"type": "process_document", "tenant_id": "t", "doc_id": doc})
        assert done.wait(60), f"jobs not processed as expected: {calls}"
        time.sleep(0.5)  # let the final ack / dead-letter land
        assert calls["ok"] == [(1, False)]
        assert calls["flaky"] == [(1, False), (2, False)]
        assert calls["bad"] == [(1, False), (2, False), (3, True)]
        stats = q.stats()
        if "dead" in stats:
            assert stats["dead"] >= 1
    finally:
        stop.set()
        for t in threads:
            t.join(15)
        q.close()


def test_redis_queue_reclaims_jobs_of_crashed_worker(tmp_path):
    s = _queue_settings(tmp_path, "redis")
    q = build_queue(s)
    q.visibility_ms = 300  # treat anything unacknowledged for 300 ms as abandoned
    q.enqueue({"type": "process_document", "tenant_id": "t", "doc_id": "orphan"})
    # A worker that read the message then died before acknowledging it:
    assert q.r.xreadgroup(q.GROUP, "dead-worker", {q.stream: ">"}, count=1)
    time.sleep(0.5)
    seen = []
    stop = threading.Event()

    def handler(job, attempt, final):
        seen.append((job["doc_id"], attempt))
        stop.set()

    q.consume(handler, stop)
    assert seen == [("orphan", 2)]
    assert q.stats()["in_flight"] == 0
    q.close()
