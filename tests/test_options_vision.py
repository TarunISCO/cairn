import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

from cairn.api.app import create_app
from cairn.ingestion.figures import describe_figures
from cairn.models import Element, IngestionOptions, ParsedDocument, SearchRequest
from cairn.providers.vision import VisionModel

from conftest import make_service

CHART = {
    "type": "chart",
    "title": "Occlusion pressure vs. time",
    "description": "Line chart showing occlusion pressure rising until the ZQ-417 alarm threshold.",
    "data_table": "| Minute | Pressure (mmHg) |\n|---|---|\n| 0 | 2 |\n| 5 | 14 |",
    "visible_text": "ZQ-417 threshold",
    "entities": ["VP-300"],
}


class FakeVision(VisionModel):
    provider = "fake"

    def __init__(self, answers=None, fail=False):
        self.model = "v1"
        self.calls = 0
        self.prompts: list[str] = []
        self.answers = answers or {}
        self.fail = fail

    def describe(self, image_png, system, prompt):
        self.calls += 1
        self.prompts.append(prompt)
        if self.fail:
            raise RuntimeError("model offline")
        color = pymupdf.Pixmap(image_png).pixel(1, 1)
        return "```json\n" + json.dumps(self.answers.get(tuple(color), CHART)) + "\n```"


def png(rgb, size=100):
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, size, size), False)
    pix.set_rect(pix.irect, rgb)
    return pix.tobytes("png")


def test_describe_inserts_figure_text_before_chunking(tmp_path, samples):
    vision = FakeVision()
    svc = make_service(tmp_path, vision=vision)
    try:
        tenant = svc.meta.create_tenant("t")
        from cairn.models import Principal

        admin = Principal(tenant_id=tenant["id"], user_id="a", role="admin")
        s = samples["vp300-service-manual"]
        doc = svc.ingest(admin, s.path.name, s.path.read_bytes(), options={"images": "describe"})
        assert doc.status == "ready", doc.error
        assert doc.figure_count >= 1 and doc.options["images"] == "describe"
        assert "Section" in vision.prompts[0] or "Surrounding text" in vision.prompts[0]

        hits = svc.search(admin, SearchRequest(query="ZQ-417 alarm threshold", mode="sparse")).hits
        top = hits[0]
        assert "ZQ-417" in top.text and "| Minute | Pressure (mmHg) |" in top.text
        assert "figure" in top.kinds and top.generated_by == ["fake:v1"] and top.image_refs

        # Reprocessing hits the cache: no new model calls.
        calls = vision.calls
        svc.reprocess_document(admin, doc.id)
        assert svc.process_document(admin.tenant_id, doc.id, keep_title=True).status == "ready"
        assert vision.calls == calls
    finally:
        svc.close()


def test_options_dedupe_ignore_and_missing_vision(fresh_service, samples):
    from cairn.models import Principal

    svc = fresh_service
    tenant = svc.meta.create_tenant("t")
    admin = Principal(tenant_id=tenant["id"], user_id="a", role="admin")
    s = samples["vp300-service-manual"]
    data = s.path.read_bytes()
    doc = svc.ingest(admin, s.path.name, data, external_id="m")
    assert doc.status == "ready" and doc.image_count > 0

    _, needs = svc.create_document(admin, s.path.name, data, external_id="m")
    assert needs is False  # same content, same options
    _, needs = svc.create_document(admin, s.path.name, data, external_id="m", options={"images": "ignore"})
    assert needs is True  # same content, different options -> reprocess
    doc = svc.process_document(admin.tenant_id, doc.id)
    assert doc.image_count == 0 and doc.options["images"] == "ignore"

    doc = svc.ingest(admin, s.path.name, data, external_id="m", options={"images": "describe"})
    assert doc.figure_count == 0 and doc.image_count > 0
    assert any("no vision model" in w for w in doc.warnings)

    with pytest.raises(ValueError):
        svc.create_document(admin, s.path.name, data, options={"images": "transcribe"})


def test_logos_repeats_decorative_and_failures():
    logo, deco, chart = png((200, 0, 0)), png((0, 200, 0)), png((0, 0, 200))
    answers = {
        (200, 0, 0): {"type": "logo", "description": "", "entities": ["Acme Medical"]},
        (0, 200, 0): {"type": "decorative", "description": ""},
    }
    parsed = ParsedDocument(
        title="Doc",
        elements=[
            Element(kind="heading", text="Intro", level=1),
            Element(kind="image", image_ref="a.png", page=1),
            Element(kind="paragraph", text="Figure 1: Pressure curve", page=1),
            Element(kind="image", image_ref="b.png", page=1),
            Element(kind="image", image_ref="c.png", page=2),
            Element(kind="image", image_ref="d.png", page=2),
            Element(kind="image", image_ref="tiny.png", page=2),
        ],
        images={"a.png": logo, "b.png": deco, "c.png": logo, "d.png": chart, "tiny.png": png((1, 1, 1), 10)},
    )
    vision = FakeVision(answers)
    stats = describe_figures(parsed, IngestionOptions(images="describe", charts="describe"), vision)
    assert vision.calls == 3  # logo once, decorative, chart; tiny image never sent
    figures = [e for e in parsed.elements if e.kind == "figure"]
    assert [f.image_ref for f in figures] == ["d.png"]  # logos become metadata, not text
    assert stats.brands == ["Acme Medical"]
    assert "| Minute |" not in figures[0].text  # charts="describe" omits the data table
    assert "Caption: Figure 1" in vision.prompts[0] and "Section: Intro" in vision.prompts[0]
    assert set(parsed.images) == {"d.png"}  # logos, repeats, decorative and tiny images are dropped
    assert stats.described == 1

    # With skip_decorative off, the first logo stays in the text (repeats are still dropped) and is still recorded.
    kept = ParsedDocument(title="D", elements=[Element(kind="image", image_ref="a.png"), Element(kind="image", image_ref="c.png")],
                          images={"a.png": logo, "c.png": logo})
    stats = describe_figures(kept, IngestionOptions(images="describe", skip_decorative=False), FakeVision(answers))
    assert [e.kind for e in kept.elements] == ["figure"] and "Acme Medical" in kept.elements[0].text
    assert stats.brands == ["Acme Medical"]

    failing = ParsedDocument(title="D", elements=[Element(kind="image", image_ref="x.png")], images={"x.png": chart})
    stats = describe_figures(failing, IngestionOptions(images="describe"), FakeVision(fail=True))
    assert stats.failed == 1 and failing.elements[0].kind == "image" and "model offline" in failing.warnings[0]

    # A rendered vector figure that cannot be described keeps its labels as ordinary text.
    labelled = ParsedDocument(title="D", elements=[Element(kind="image", image_ref="v.png", text="Q1 Q2; Failures per quarter")],
                              images={"v.png": chart})
    describe_figures(labelled, IngestionOptions(images="describe"), FakeVision(fail=True))
    assert [(e.kind, e.text) for e in labelled.elements] == [("image", ""), ("paragraph", "Q1 Q2; Failures per quarter")]


def _report_pdf() -> bytes:
    """One page with a logo image, a vector-drawn bar chart (axes, bars, tick labels, axis title) and a ruled table."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_image(pymupdf.Rect(450, 30, 530, 110), stream=png((200, 0, 0)))
    page.insert_text((72, 72), "Quarterly Service Report", fontsize=20)
    page.insert_text((72, 110), "Field failures dropped sharply after the firmware update was rolled out.", fontsize=10)
    x0, y0 = 100, 160
    page.draw_line((x0, y0), (x0, y0 + 160))
    page.draw_line((x0, y0 + 160), (x0 + 300, y0 + 160))
    for i, h in enumerate([120, 90, 50, 30]):
        page.draw_rect(pymupdf.Rect(x0 + 20 + i * 70, y0 + 160 - h, x0 + 60 + i * 70, y0 + 160), color=(0, 0, 1), fill=(0.2, 0.4, 0.8))
        page.insert_text((x0 + 28 + i * 70, y0 + 175), f"Q{i + 1}", fontsize=8)
    for t in range(4):
        page.draw_line((x0 - 4, y0 + 160 - t * 40), (x0, y0 + 160 - t * 40))
        page.insert_text((x0 - 22, y0 + 163 - t * 40), str(t * 40), fontsize=8)
    page.insert_text((x0 + 90, y0 + 190), "Failures per quarter", fontsize=8)
    page.insert_text((72, 390), "Figure 1: Field failures by quarter", fontsize=9)
    page.draw_rect(pymupdf.Rect(70, 440, 520, 480), color=(0, 0, 0))  # bordered callout: not a figure
    page.insert_text((80, 462), "Warning: disconnect power before servicing.", fontsize=10)
    tb = pymupdf.Rect(72, 520, 400, 600)
    for r in range(5):
        page.draw_line((tb.x0, tb.y0 + r * 20), (tb.x1, tb.y0 + r * 20))
    for c in range(3):
        page.draw_line((tb.x0 + c * 164, tb.y0), (tb.x0 + c * 164, tb.y1))
    for r, (a, b) in enumerate([("Code", "Meaning"), ("E-203", "Pump stall"), ("E-310", "Sensor fault"), ("E-404", "No flow")]):
        page.insert_text((tb.x0 + 4, tb.y0 + r * 20 + 14), a, fontsize=9)
        page.insert_text((tb.x0 + 168, tb.y0 + r * 20 + 14), b, fontsize=9)
    return doc.tobytes()


def test_vector_charts_are_rendered_only_for_transcription():
    from cairn.ingestion.pdf import parse_pdf

    data = _report_pdf()
    plain = parse_pdf(data, "r.pdf")
    assert not any("vec" in ref for ref in plain.images)
    assert "Failures per quarter" in [e.text for e in plain.elements]

    parsed = parse_pdf(data, "r.pdf", render_vector_graphics=True)
    vec = [e for e in parsed.elements if e.image_ref and "vec" in e.image_ref]
    assert len(vec) == 1 and len([r for r in parsed.images if "vec" in r]) == 1
    assert vec[0].text.endswith("Failures per quarter") and "Q1 Q2 Q3 Q4" in vec[0].text
    texts = [e.text for e in parsed.elements]
    assert "Failures per quarter" not in texts  # absorbed into the figure, not duplicated
    vec_at = next(i for i, e in enumerate(parsed.elements) if e.image_ref and "vec" in e.image_ref)
    assert vec_at < texts.index("Figure 1: Field failures by quarter")  # chart sits before its caption
    assert "Warning: disconnect power before servicing." in texts  # bordered callout stays text
    assert any(e.kind == "table" and "E-203" in e.text for e in parsed.elements)  # ruled table is not a figure


def test_vector_chart_transcription_and_logo_brands(tmp_path):
    from cairn.models import Principal

    vision = FakeVision({(200, 0, 0): {"type": "logo", "title": "Acme", "entities": ["Acme Medical", "acme medical"]}})
    svc = make_service(tmp_path, vision=vision)
    try:
        admin = Principal(tenant_id=svc.meta.create_tenant("t")["id"], user_id="a", role="admin")
        doc = svc.ingest(admin, "report.pdf", _report_pdf(), options={"images": "describe"}, metadata={"line": "VP"})
        assert doc.status == "ready", doc.error
        assert doc.figure_count == 1 and doc.detected_brands == ["Acme Medical"]
        assert "Text labels inside this figure (from the PDF): 120; 80; 40" in "".join(vision.prompts)

        hit = svc.search(admin, SearchRequest(query="ZQ-417 threshold failures per quarter", mode="sparse")).hits[0]
        assert "figure" in hit.kinds and "Text in figure:" in hit.text and "Failures per quarter" in hit.text
        assert hit.metadata == {"brands": ["Acme Medical"], "line": "VP"}
        assert "Acme" not in hit.text  # the logo is metadata, not content

        by_brand = lambda b: svc.search(admin, SearchRequest(query="failures", metadata_filter={"brands": b})).hits
        assert by_brand("Acme Medical") and not by_brand("Other Corp")
        svc.update_document_access(admin, doc.id, metadata={"line": "VP-2"})  # user metadata edits keep detected brands
        assert by_brand("Acme Medical")[0].metadata == {"brands": ["Acme Medical"], "line": "VP-2"}

        # Without AI transcription nothing is rendered and brands are cleared.
        svc.reprocess_document(admin, doc.id, {"images": "attach"})
        doc = svc.process_document(admin.tenant_id, doc.id)
        assert doc.detected_brands == [] and doc.image_count == 1 and doc.figure_count == 0
    finally:
        svc.close()


def test_ingestion_settings_and_reprocess_api(tmp_path, samples):
    svc = make_service(tmp_path)
    with TestClient(create_app(svc)) as client:
        admin_key = client.post("/v1/admin/tenants", json={"name": "acme"}, headers={"X-Admin-Key": "platform-secret"}).json()["admin_api_key"]
        A = {"X-API-Key": admin_key}
        reader = client.post("/v1/api-keys", json={"user_id": "r", "role": "reader"}, headers=A).json()["api_key"]

        r = client.get("/v1/settings/ingestion", headers={"X-API-Key": reader})
        assert r.status_code == 200 and r.json()["effective"]["images"] == "attach" and r.json()["capabilities"]["vision"] is None
        assert client.put("/v1/settings/ingestion", json={"images": "ignore"}, headers={"X-API-Key": reader}).status_code == 403
        assert client.put("/v1/settings/ingestion", json={"images": "bogus"}, headers=A).status_code == 400
        r = client.put("/v1/settings/ingestion", json={"images": "ignore", "chunk_preset": "small"}, headers=A)
        assert r.status_code == 200 and r.json()["tenant_overrides"] == {"images": "ignore", "chunk_preset": "small"}

        s = samples["vp300-service-manual"]
        up = lambda **data: client.post("/v1/documents?wait=true", files={"file": (s.path.name, s.path.read_bytes())}, data=data, headers=A)
        assert up(options="not json").status_code == 400
        assert up(options='{"unknown": 1}').status_code == 400
        doc = up().json()
        assert doc["options"]["images"] == "ignore" and doc["image_count"] == 0  # tenant default applied
        r = client.post(f"/v1/documents/{doc['id']}/reprocess?wait=true", json={"options": {"images": "attach"}}, headers=A)
        assert r.status_code == 202, r.text
        doc = r.json()
        assert doc["options"] == {**doc["options"], "images": "attach", "chunk_preset": "small"} and doc["image_count"] > 0
        assert client.post(f"/v1/documents/{doc['id']}/reprocess", headers={"X-API-Key": reader}).status_code == 403

        long_md = ("# Guide\n\n## Long section\n\n" + " ".join(f"Sentence {i} describes step {i} of the procedure." for i in range(150))).encode()
        md = client.post("/v1/documents?wait=true", files={"file": ("long.md", long_md)}, headers=A).json()
        r = client.post(f"/v1/documents/{md['id']}/reprocess?wait=true", json={"options": {"chunk_preset": "large"}}, headers=A)
        assert md["chunk_count"] > r.json()["chunk_count"] >= 2
    svc.close()

def test_figure_text_accepts_list_or_string_fields():
    from cairn.ingestion.figures import _figure_text
    from cairn.models import IngestionOptions

    text = _figure_text({"type": "chart", "title": "T", "description": "D",
                         "visible_text": ["ALARM 2.5 bar", "Flow"], "entities": "VP-300"}, IngestionOptions())
    assert "Text in image: ALARM 2.5 bar; Flow" in text
    assert "Shows: VP-300" in text and "[" not in text.split("\n", 1)[1]
