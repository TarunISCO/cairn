import pytest

from cairn.evaluation import score_case
from cairn.models import AnswerRequest, Citation, EvalCase, EvalJudgement, EvalRequest, SearchHit, SearchRequest
from cairn.service import NotFound, PermissionDenied, normalize_acl

from conftest import build_corpus, make_service


def _docs_hit(corpus, principal, query, **kw):
    resp = corpus.service.search(principal, SearchRequest(query=query, top_k=20, **kw))
    return {h.citation.external_id for h in resp.hits}


def test_acl_filters_search_results(corpus):
    nurse = corpus.user("nora", "clinical")
    field = corpus.user("farid", "field-service")
    quality = corpus.user("quinn", "quality")

    assert _docs_hit(corpus, nurse, "VP-300 infusion pump occlusion recall door latch") == {"vp300-quick-reference"}
    field_docs = _docs_hit(corpus, field, "VP-300 recall door latch serial numbers ventilator")
    assert "fsn-2026-014" not in field_docs and "pm12-technical-guide" not in field_docs
    assert "av9-field-bulletin" in field_docs
    assert "fsn-2026-014" in _docs_hit(corpus, quality, "door latch recall serial numbers")
    assert "fsn-2026-014" in _docs_hit(corpus, corpus.admin, "door latch recall serial numbers")


def test_acl_on_documents_and_chunks(corpus):
    nurse = corpus.user("nora", "clinical")
    assert {d.external_id for d in corpus.service.list_documents(nurse)} == {"vp300-quick-reference"}
    with pytest.raises(NotFound):
        corpus.service.get_document(nurse, corpus.docs["fsn-2026-014"])
    hit = corpus.service.search(corpus.admin, SearchRequest(query="door latch recall", top_k=1)).hits[0]
    with pytest.raises(NotFound):
        corpus.service.chunk_context(nurse, hit.citation.chunk_id)
    with pytest.raises(PermissionDenied):
        corpus.service.delete_document(nurse, corpus.docs["vp300-quick-reference"])


def test_tenant_isolation(corpus, samples, tmp_path):
    other = corpus.service.meta.create_tenant("other-co")
    from cairn.models import Principal

    outsider = Principal(tenant_id=other["id"], user_id="eve", role="admin")
    assert corpus.service.search(outsider, SearchRequest(query="E-203 occlusion")).hits == []
    assert corpus.service.list_documents(outsider) == []
    with pytest.raises(NotFound):
        corpus.service.get_document(outsider, corpus.docs["vp300-service-manual"])


def test_exact_code_lookup_with_sparse(corpus):
    biomed = corpus.user("anita", "biomed")
    hits = corpus.service.search(biomed, SearchRequest(query="E-517", mode="sparse", top_k=3)).hits
    assert "E-517" in hits[0].text
    c = hits[0].citation
    assert c.external_id == "vp300-service-manual" and c.page_start and c.section


def test_acl_update_and_reupload(fresh_service, samples):
    corpus = build_corpus(fresh_service, {"fsn-2026-014": samples["fsn-2026-014"]})
    svc, nurse = corpus.service, corpus.user("nora", "clinical")
    doc_id = corpus.docs["fsn-2026-014"]
    assert _docs_hit(corpus, nurse, "door latch recall") == set()

    svc.update_document_access(corpus.admin, doc_id, acl=["clinical"])
    assert svc.get_document(corpus.admin, doc_id).acl == ["group:clinical"]
    assert _docs_hit(corpus, nurse, "door latch recall") == {"fsn-2026-014"}

    # Same content + same external id => no reprocessing, only ACL change.
    same = svc.ingest(corpus.admin, "fsn.md", samples["fsn-2026-014"].path.read_bytes(), acl=["quality"], external_id="fsn-2026-014")
    assert same.id == doc_id and same.acl == ["group:quality"]
    assert _docs_hit(corpus, nurse, "door latch recall") == set()

    # New version replaces old chunks in place.
    new = svc.ingest(corpus.admin, "fsn.md", b"# FSN v2\n\nUpdated notice: replace the zebra gasket.", acl=["*"], external_id="fsn-2026-014")
    assert new.id == doc_id and new.chunk_count == 1
    chunks = svc.document_chunks(corpus.admin, doc_id)
    assert len(chunks) == 1 and "zebra gasket" in chunks[0]["text"]
    assert len(svc.list_documents(corpus.admin)) == 1

    svc.delete_document(corpus.admin, doc_id)
    assert svc.search(corpus.admin, SearchRequest(query="zebra gasket")).hits == []


def test_normalize_acl():
    assert normalize_acl(None) == ["*"]
    assert normalize_acl(["biomed", "user:bob", "group:biomed"]) == ["group:biomed", "user:bob"]
    with pytest.raises(ValueError):
        normalize_acl(["bad token!"])


class FakeLLM:
    name = "fake/test"

    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def complete(self, system, user, max_tokens=None):
        self.prompts.append(user)
        return self.reply


def test_answer_with_citations_and_abstain(tmp_path, samples):
    llm = FakeLLM("Check the downstream pressure transducer offset; it must be within 15 mmHg [2].")
    svc = make_service(tmp_path, llm=llm)
    try:
        corpus = build_corpus(svc, {"vp300-service-manual": samples["vp300-service-manual"]})
        biomed = corpus.user("anita", "biomed")
        resp = svc.answer(biomed, AnswerRequest(query="pump keeps alarming downstream occlusion"))
        assert not resp.abstained
        assert resp.citations == [resp.hits[1].citation]
        assert "<source id=\"1\"" in llm.prompts[0]

        llm.reply = "INSUFFICIENT_EVIDENCE"
        assert svc.answer(biomed, AnswerRequest(query="what is the price of the pump")).abstained

        nurse = corpus.user("nora", "clinical")
        no_access = svc.answer(nurse, AnswerRequest(query="downstream occlusion"))
        assert no_access.abstained and no_access.hits == []

        m = svc.metrics(corpus.admin)
        assert m["queries"] == 3 and m["abstain_rate"] == pytest.approx(2 / 3, abs=0.01)
        assert {g["query"] for g in m["content_gaps"]} >= {"downstream occlusion"}
    finally:
        svc.close()


def _hit(rank, ext_id, text, page=1):
    c = Citation(doc_id="d" + ext_id, title=ext_id, external_id=ext_id, page_start=page, page_end=page, section="S", chunk_id=f"c{rank}")
    return SearchHit(rank=rank, score=1.0 / rank, retrieval_score=1.0, text=text, citation=c, kinds=["paragraph"])


def test_score_case_metrics():
    case = EvalCase(query="q", relevant=[EvalJudgement(doc="a", contains="alpha"), EvalJudgement(doc="b")])
    hits = [_hit(1, "x", "nothing"), _hit(2, "a", "has ALPHA here"), _hit(3, "a", "alpha again"), _hit(4, "b", "beta")]
    s = score_case(case, hits, k=3)
    assert s["hit_rate"] == 1.0
    assert s["recall"] == 0.5  # 'b' only appears at rank 4 > k
    assert s["mrr"] == 0.5
    assert 0 < s["ndcg"] < 1
    assert score_case(case, hits, k=4)["recall"] == 1.0


def test_evaluation_run_and_regression(corpus):
    from cairn.demo import EVAL_CASES

    req = EvalRequest(dataset_name="t", k=5, cases=EVAL_CASES, configs=[{"mode": "sparse", "rerank": False}, {"mode": "hybrid", "rerank": True}])
    result = corpus.service.evaluate(corpus.admin, req)
    assert result["summary"]["sparse"]["hit_rate"] >= 0.9
    assert any("rerank" in s for s in result["skipped"])
    with pytest.raises(PermissionDenied):
        corpus.service.evaluate(corpus.user("anita", "biomed"), req)
