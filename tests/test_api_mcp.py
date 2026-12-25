import asyncio

import pytest
from fastapi.testclient import TestClient

from cairn.api.app import create_app
from cairn.mcp_server import build_server

from conftest import make_service

ADMIN = {"X-Admin-Key": "platform-secret"}


@pytest.fixture(scope="module")
def api(tmp_path_factory, samples):
    service = make_service(tmp_path_factory.mktemp("api"))
    with TestClient(create_app(service)) as client:
        tenant = client.post("/v1/admin/tenants", json={"name": "medco"}, headers=ADMIN).json()
        admin_key = tenant["admin_api_key"]

        def key(user_id, groups=(), role="reader"):
            r = client.post("/v1/api-keys", json={"user_id": user_id, "groups": list(groups), "role": role}, headers={"X-API-Key": admin_key})
            assert r.status_code == 201, r.text
            return r.json()["api_key"]

        keys = {"admin": admin_key, "biomed": key("anita", ["biomed"]), "nurse": key("nora", ["clinical"]), "service": key("gw", role="service")}
        for ext_id, s in samples.items():
            r = client.post(
                "/v1/documents?wait=true",
                files={"file": (s.path.name, s.path.read_bytes())},
                data={"acl": ",".join(s.acl), "external_id": ext_id},
                headers={"X-API-Key": admin_key},
            )
            assert r.status_code == 202 and r.json()["status"] == "ready", r.text
        yield client, keys
    service.close()


def test_auth_required(api):
    client, keys = api
    assert client.get("/v1/documents").status_code == 401
    assert client.get("/v1/documents", headers={"X-API-Key": "cairn_wrong"}).status_code == 401
    assert client.get("/v1/me", headers={"Authorization": f"Bearer {keys['nurse']}"}).json()["user_id"] == "nora"
    assert client.post("/v1/admin/tenants", json={"name": "x-co"}).status_code == 401
    assert client.get("/v1/metrics", headers={"X-API-Key": keys["nurse"]}).status_code == 403


def test_search_respects_acl(api):
    client, keys = api
    q = {"query": "downstream occlusion E-203", "top_k": 10}
    biomed = client.post("/v1/search", json=q, headers={"X-API-Key": keys["biomed"]}).json()
    nurse = client.post("/v1/search", json=q, headers={"X-API-Key": keys["nurse"]}).json()
    assert "vp300-service-manual" in {h["citation"]["external_id"] for h in biomed["hits"][:3]}
    assert {h["citation"]["external_id"] for h in nurse["hits"]} <= {"vp300-quick-reference"}
    r = client.post("/v1/feedback", json={"query_id": biomed["query_id"], "rating": 1}, headers={"X-API-Key": keys["biomed"]})
    assert r.status_code == 201


def test_service_key_on_behalf_of(api):
    client, keys = api
    q = {"query": "door latch recall serial numbers", "top_k": 10}
    as_quality = client.post("/v1/search", json=q, headers={"X-API-Key": keys["service"], "X-Cairn-User": "q", "X-Cairn-Groups": "quality"}).json()
    as_clinical = client.post("/v1/search", json=q, headers={"X-API-Key": keys["service"], "X-Cairn-User": "n", "X-Cairn-Groups": "clinical"}).json()
    assert "fsn-2026-014" in {h["citation"]["external_id"] for h in as_quality["hits"]}
    assert "fsn-2026-014" not in {h["citation"]["external_id"] for h in as_clinical["hits"]}
    # Non-service keys cannot impersonate.
    r = client.post("/v1/search", json=q, headers={"X-API-Key": keys["nurse"], "X-Cairn-User": "q", "X-Cairn-Groups": "quality"})
    assert r.status_code == 403


def test_documents_endpoints(api):
    client, keys = api
    h = {"X-API-Key": keys["admin"]}
    docs = client.get("/v1/documents", headers=h).json()
    manual = next(d for d in docs if d["external_id"] == "vp300-service-manual")
    assert manual["page_count"] == 7 and manual["image_count"] >= 1
    chunks = client.get(f"/v1/documents/{manual['id']}/chunks", headers=h).json()
    ref = next(c for c in chunks if c["image_refs"])["image_refs"][0]
    img = client.get(f"/v1/documents/{manual['id']}/images/{ref}", headers=h)
    assert img.status_code == 200 and img.content[:4] == b"\x89PNG"
    assert client.get(f"/v1/documents/{manual['id']}/images/..%2Fsource.pdf", headers=h).status_code == 404
    assert client.get(f"/v1/documents/{manual['id']}", headers={"X-API-Key": keys["nurse"]}).status_code == 404
    bad = client.post("/v1/documents", files={"file": ("x.exe", b"MZ")}, headers=h)
    assert bad.status_code == 415
    assert client.get("/ui").status_code == 200


def test_eval_and_metrics_endpoints(api):
    client, keys = api
    h = {"X-API-Key": keys["admin"]}
    body = {"dataset_name": "smoke", "k": 5, "cases": [{"query": "E-517", "relevant": [{"doc": "vp300-service-manual", "contains": "E-517"}]}]}
    r = client.post("/v1/eval", json=body, headers=h)
    assert r.status_code == 200 and r.json()["summary"]["sparse"]["hit_rate"] == 1.0
    m = client.get("/v1/metrics", headers=h).json()
    assert m["queries"] >= 1 and m["recent_evals"]


def _call(server, name, args):
    from mcp import Client

    async def run():
        async with Client(server) as c:
            res = await c.call_tool(name, args)
            return "\n".join(getattr(part, "text", "") for part in res.content)

    return asyncio.run(run())


def test_mcp_tools(api):
    client, keys = api
    original = dict(client.headers)
    client.headers.update({"X-API-Key": keys["service"], "X-Cairn-User": "anita", "X-Cairn-Groups": "biomed"})
    try:
        server = build_server(client)
        out = _call(server, "search_knowledge", {"query": "E-620 pressure sensor calibration", "top_k": 3})
        assert "query_id:" in out and "VP-300" in out and "p. " in out
        chunk_id = out.split("chunk_id=")[1].split(",")[0]
        ctx = _call(server, "read_context", {"chunk_id": chunk_id})
        assert ">> " in ctx
        docs = _call(server, "list_documents", {})
        assert "PM-12" in docs and "FSN-2026-014" not in docs
        ans = _call(server, "answer_question", {"question": "NIBP leak test acceptance criteria"})
        assert "Sources:" in ans
    finally:
        client.headers.clear()
        client.headers.update(original)
