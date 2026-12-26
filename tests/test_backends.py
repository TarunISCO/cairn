"""End-to-end service behaviour on every vector backend, the API → broker → worker flow, and the model connectors
(TEI, OpenAI-compatible, LiteLLM, Bedrock) — all against real containers."""

from __future__ import annotations

import io
import json
import threading
import time

import pytest
from fastapi.testclient import TestClient

from cairn.api.app import create_app
from cairn.models import AnswerRequest, Principal, SearchRequest
from cairn.providers.embeddings import build_embedder
from cairn.providers.llm import build_llm
from cairn.providers.rerank import build_reranker
from cairn.providers.vision import build_vision
from cairn.service import NotFound, RetrievalService

from conftest import INFRA, build_corpus, fresh_database, make_service, make_settings, require

# Vector backend x the rest of the stack. Each row is a deployment profile a customer might run.
BACKENDS = {
    "qdrant+postgres+s3": {},
    "pgvector+postgres+s3": {"vector_provider": "pgvector"},
    "opensearch+mysql+azure": {"vector_provider": "opensearch"},
}


@pytest.fixture(scope="module", params=list(BACKENDS))
def stack(request, tmp_path_factory, samples):
    tmp = tmp_path_factory.mktemp("stack")
    overrides = dict(BACKENDS[request.param])
    if overrides.get("vector_provider") == "opensearch":
        require("opensearch", "mysql", "azurite")
        overrides.update(
            opensearch_url=INFRA["opensearch"], database_url=fresh_database("mysql"), storage_provider="azure",
            azure_storage_connection_string=INFRA["azurite"], azure_storage_container="cairn-test",
            azure_storage_create_container=True,
        )
    svc = make_service(tmp, settings=make_settings(tmp, **overrides))
    yield build_corpus(svc, samples)
    svc.close()


def _ext_ids(corpus, principal, query, **kw):
    return {h.citation.external_id for h in corpus.service.search(principal, SearchRequest(query=query, top_k=20, **kw)).hits}


@pytest.mark.parametrize("mode", ["hybrid", "dense", "sparse"])
def test_backend_search_modes_respect_acl(stack, mode):
    nurse, quality = stack.user("nora", "clinical"), stack.user("quinn", "quality")
    assert _ext_ids(stack, nurse, "VP-300 infusion pump door latch recall", mode=mode) <= {"vp300-quick-reference"}
    assert "fsn-2026-014" in _ext_ids(stack, quality, "door latch recall serial numbers", mode=mode)
    assert "fsn-2026-014" in _ext_ids(stack, stack.admin, "door latch recall serial numbers", mode=mode)


def test_backend_exact_code_lookup_and_citations(stack):
    hits = stack.service.search(stack.user("anita", "biomed"), SearchRequest(query="E-517", mode="sparse", top_k=3)).hits
    assert hits and "E-517" in hits[0].text
    c = hits[0].citation
    assert c.external_id == "vp300-service-manual" and c.page_start and c.section


def test_backend_filters_context_and_isolation(stack):
    svc, admin = stack.service, stack.admin
    manual = stack.docs["vp300-service-manual"]
    only = _ext_ids(stack, admin, "occlusion alarm", doc_ids=[manual])
    assert only == {"vp300-service-manual"}
    hit = svc.search(admin, SearchRequest(query="occlusion alarm", doc_ids=[manual], top_k=1)).hits[0]
    ctx = svc.chunk_context(admin, hit.citation.chunk_id, window=1)
    assert ctx["chunk"]["id"] == hit.citation.chunk_id and ctx["neighbours"]
    chunks = svc.document_chunks(admin, manual, 0, 500)
    assert [c["chunk_index"] for c in chunks] == sorted(c["chunk_index"] for c in chunks)

    outsider = Principal(tenant_id=svc.meta.create_tenant("other-co")["id"], user_id="eve", role="admin")
    assert svc.search(outsider, SearchRequest(query="E-517 occlusion")).hits == []


def test_backend_metadata_filter_acl_update_versioning_delete(stack, samples):
    svc, admin = stack.service, stack.admin
    s = samples["fsn-2026-014"]
    doc = svc.ingest(admin, "notice.md", b"# Notice\n\nThe walrus valve needs replacing.\n", acl=["quality"],
                     external_id="walrus", metadata={"site": "berlin", "rev": 1})
    assert doc.status == "ready"
    nurse = stack.user("nora", "clinical")
    q = SearchRequest(query="walrus valve", top_k=5, doc_ids=[doc.id])
    assert svc.search(nurse, q).hits == []
    assert _ext_ids(stack, admin, "walrus valve", metadata_filter={"site": "berlin"}) == {"walrus"}
    assert _ext_ids(stack, admin, "walrus valve", metadata_filter={"site": "paris"}) == set()

    # ACL / metadata change without re-indexing propagates to the vector payloads.
    svc.update_document_access(admin, doc.id, acl=["clinical"], metadata={"site": "paris", "rev": 2})
    assert [h.citation.external_id for h in svc.search(nurse, q).hits] == ["walrus"]
    assert _ext_ids(stack, admin, "walrus valve", metadata_filter={"site": "paris"}) == {"walrus"}

    # A longer version, then a shorter one: stale tail chunks must disappear.
    long = s.path.read_bytes() * 6
    assert svc.ingest(admin, "notice.md", long, acl=["*"], external_id="walrus").chunk_count > 1
    v3 = svc.ingest(admin, "notice.md", b"# Notice v3\n\nOnly the narwhal seal remains.", acl=["*"], external_id="walrus")
    assert v3.id == doc.id and v3.chunk_count == 1
    assert [c["text"] for c in svc.document_chunks(admin, doc.id)][0].count("narwhal") == 1
    assert len(svc.document_chunks(admin, doc.id)) == 1
    assert svc.search(admin, SearchRequest(query="door latch", mode="sparse", doc_ids=[doc.id])).hits == []

    svc.delete_document(admin, doc.id)
    assert svc.search(admin, SearchRequest(query="narwhal seal", mode="sparse")).hits == []
    assert svc.storage.list(f"{admin.tenant_id}/{doc.id}/") == []
    with pytest.raises(NotFound):
        svc.get_document(admin, doc.id)


def test_backend_readiness(stack):
    assert set(stack.service.readiness().values()) == {"ok"}


# ---------------------------------------------------------------- API → broker → separate worker process model
@pytest.mark.parametrize("queue", ["redis", "sqs"])
def test_api_enqueues_and_separate_worker_ingests(tmp_path, samples, queue):
    extra = {"queue_provider": "redis"}
    if queue == "sqs":
        require("elasticmq")
        extra = {"queue_provider": "sqs", "aws_endpoint_url": INFRA["elasticmq"], "aws_region": "us-east-1",
                 "aws_access_key_id": "x", "aws_secret_access_key": "x"}
    import uuid

    settings = make_settings(tmp_path, queue_name=f"ingest-{uuid.uuid4().hex[:8]}", **extra)
    api_svc = make_service(tmp_path, settings=settings)
    worker_svc = make_service(tmp_path, settings=settings)  # a different "pod": shares only the external infra
    stop = threading.Event()
    worker = threading.Thread(target=worker_svc.run_worker, args=(stop, 2), daemon=True)
    worker.start()
    try:
        with TestClient(create_app(api_svc)) as client:
            key = client.post("/v1/admin/tenants", json={"name": "acme"}, headers={"X-Admin-Key": "platform-secret"}).json()["admin_api_key"]
            h = {"X-API-Key": key}
            assert client.get("/readyz").status_code == 200
            s = samples["vp300-service-manual"]
            r = client.post("/v1/documents", files={"file": (s.path.name, s.path.read_bytes())}, headers=h)
            assert r.status_code == 202 and r.json()["status"] == "pending"
            doc_id = r.json()["id"]
            deadline = time.time() + 60
            while time.time() < deadline:
                status = client.get(f"/v1/documents/{doc_id}", headers=h).json()["status"]
                if status in ("ready", "failed"):
                    break
                time.sleep(0.3)
            assert status == "ready"
            hits = client.post("/v1/search", json={"query": "E-517", "mode": "sparse"}, headers=h).json()["hits"]
            assert hits and "E-517" in hits[0]["text"]
            img = client.get(f"/v1/documents/{doc_id}/chunks", headers=h).json()
            assert img
    finally:
        stop.set()
        worker.join(20)
        api_svc.close()
        worker_svc.close()


def test_readyz_reports_broken_connector(tmp_path):
    svc = make_service(tmp_path, settings=make_settings(tmp_path, redis_url="redis://127.0.0.1:1/0"))
    with TestClient(create_app(svc)) as client:
        r = client.get("/readyz")
        assert r.status_code == 503 and r.json()["checks"]["cache"] != "ok"
        assert client.get("/livez").status_code == 200
    svc.close()


# ---------------------------------------------------------------- model connectors
def test_tei_embeddings_and_reranker_end_to_end(tmp_path, samples):
    require("tei_embed", "tei_rerank")
    s = make_settings(
        tmp_path, embedding_provider="tei", embedding_base_url=INFRA["tei_embed"],
        reranker_provider="tei", reranker_base_url=INFRA["tei_rerank"],
    )
    emb = build_embedder(s)
    assert emb.dim == 384 and "bge-small" in emb.name
    q, d1, d2 = emb.embed_query("pump alarm"), *emb.embed_documents(["infusion pump alarm", "quarterly revenue"])
    dot = lambda a, b: sum(x * y for x, y in zip(a, b))  # noqa: E731
    assert dot(q, d1) > dot(q, d2)
    rr = build_reranker(s, None)
    scores = rr.score("how to clear an occlusion alarm", ["Clear the occlusion by opening the door.", "Invoice totals for Q3."])
    assert scores[0] > scores[1]
    many = ["Invoice totals for Q3."] * 39 + ["Clear the occlusion by opening the door."]  # > TEI max batch (32)
    many_scores = rr.score("how to clear an occlusion alarm", many)
    assert len(many_scores) == 40 and max(range(40), key=many_scores.__getitem__) == 39
    assert len(emb.embed_documents(["pump"] * 70)) == 70

    svc = RetrievalService(s, embedder=emb, reranker=rr, build_missing_providers=False)
    try:
        corpus = build_corpus(svc, {"vp300-service-manual": samples["vp300-service-manual"]})
        resp = svc.search(corpus.user("anita", "biomed"), SearchRequest(query="what should I check for downstream occlusion alarms"))
        assert resp.reranked and resp.hits and "occlusion" in resp.hits[0].text.lower()
    finally:
        svc.close()


@pytest.mark.parametrize("via", ["openai-compatible", "litellm"])
def test_openai_compatible_llm_embeddings_and_vision(tmp_path, samples, via):
    if via == "litellm":
        require("litellm")
        base, key = INFRA["litellm"], "sk-cairn-test"
    else:
        base, key = INFRA["mock_openai"], "unused"
    s = make_settings(
        tmp_path,
        embedding_provider=via, embedding_model="mock-embed", embedding_base_url=base, embedding_api_key=key,
        llm_provider=via, llm_model="mock-chat", llm_base_url=base, llm_api_key=key,
        vision_provider=via, vision_model="mock-chat", vision_base_url=base, vision_api_key=key,
        reranker_provider="llm",
    )
    emb, llm = build_embedder(s), build_llm(s)
    assert emb.dim == 64
    svc = RetrievalService(s, embedder=emb, llm=llm, reranker=build_reranker(s, llm), vision=build_vision(s), build_missing_providers=False)
    try:
        tenant = svc.meta.create_tenant("t")
        admin = Principal(tenant_id=tenant["id"], user_id="a", role="admin")
        sample = samples["vp300-service-manual"]
        doc = svc.ingest(admin, sample.path.name, sample.path.read_bytes(), options={"images": "describe"})
        assert doc.status == "ready", doc.error
        assert doc.figure_count >= 1
        hits = svc.search(admin, SearchRequest(query="pump pressure vs flow rate chart", mode="sparse")).hits
        assert any("Pump pressure vs flow rate" in h.text for h in hits)
        ans = svc.answer(admin, AnswerRequest(query="downstream occlusion alarm"))
        assert not ans.abstained and ans.answer.startswith("Mock answer") and ans.citations
    finally:
        svc.close()


def test_cohere_compatible_reranker(tmp_path):
    s = make_settings(tmp_path, reranker_provider="cohere-compatible", reranker_base_url=INFRA["mock_openai"], reranker_api_key="x")
    scores = build_reranker(s, None).score("pump occlusion alarm", ["pump occlusion alarm guide", "holiday calendar"])
    assert scores[0] > scores[1]


def test_bedrock_connectors_with_stubbed_aws(tmp_path):
    from botocore.response import StreamingBody
    from botocore.stub import ANY, Stubber

    s = make_settings(tmp_path, embedding_provider="bedrock", llm_provider="bedrock", vision_provider="bedrock",
                      aws_region="us-east-1", aws_access_key_id="x", aws_secret_access_key="x")
    emb, llm, vision = build_embedder(s), build_llm(s), build_vision(s)

    body = json.dumps({"embedding": [0.6, 0.8]}).encode()
    with Stubber(emb.client) as stub:
        stub.add_response("invoke_model", {"body": StreamingBody(io.BytesIO(body), len(body)), "contentType": "application/json"},
                          {"modelId": "amazon.titan-embed-text-v2:0", "body": ANY, "contentType": "application/json", "accept": "application/json"})
        assert emb.embed_documents(["hello"]) == [[0.6, 0.8]]

    converse = {"output": {"message": {"role": "assistant", "content": [{"text": "grounded answer [1]"}]}},
                "stopReason": "end_turn", "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2}, "metrics": {"latencyMs": 1}}
    with Stubber(llm.client) as stub:
        stub.add_response("converse", converse)
        assert llm.complete("sys", "user") == "grounded answer [1]"
    with Stubber(vision.client) as stub:
        stub.add_response("converse", converse)
        from test_options_vision import png

        assert vision.describe(png((10, 20, 30)), "sys", "describe") == "grounded answer [1]"
    with Stubber(llm.client) as stub:
        stub.add_client_error("converse", service_error_code="AccessDeniedException", http_status_code=403)
        from cairn.errors import ProviderConfigError

        with pytest.raises(ProviderConfigError):
            llm.complete("sys", "user")
