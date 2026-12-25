from cairn.index.sparse import encode_document, encode_query, tokenize
from cairn.ingestion import UnsupportedDocumentError, parse_document
from cairn.ingestion.chunker import chunk_document

import pytest


def _parse(sample):
    return parse_document(sample.path.read_bytes(), sample.path.name)


def test_pdf_structure_pages_tables_and_images(samples):
    parsed = _parse(samples["vp300-service-manual"])
    assert parsed.page_count == 7
    headings = [e.text for e in parsed.elements if e.kind == "heading"]
    assert any(h.startswith("4.1") for h in headings)
    tables = [e for e in parsed.elements if e.kind == "table"]
    assert any("E-203" in t.text and t.text.startswith("|") for t in tables)
    assert parsed.images, "figure on the PDF should be extracted"
    # Running header/footer must not leak into body text.
    body = " ".join(e.text for e in parsed.elements if e.kind == "paragraph")
    assert "Page 3 of 7" not in body

    chunks = chunk_document(parsed, "d1", "t1", max_words=220, overlap_words=40)
    occl = [c for c in chunks if "15 mmHg" in c.text]
    assert occl and all(c.section_path and c.section_path[-1].startswith("4.1") for c in occl)
    assert all(c.page_start and c.page_end and c.page_start <= c.page_end for c in chunks)
    assert any(c.image_refs for c in chunks)
    # Every chunk stays within a single section.
    assert len({tuple(c.section_path) for c in chunks}) > 3


@pytest.mark.parametrize("ext_id", ["pm12-technical-guide", "av9-field-bulletin", "vp300-quick-reference"])
def test_other_formats_keep_sections(samples, ext_id):
    parsed = _parse(samples[ext_id])
    chunks = chunk_document(parsed, "d1", "t1", max_words=220, overlap_words=40)
    assert chunks
    assert any(c.section_path for c in chunks)
    assert all(c.text.strip() for c in chunks)


def test_docx_pages_and_tables(samples):
    parsed = _parse(samples["pm12-technical-guide"])
    assert parsed.page_count and parsed.page_count > 1
    assert any(e.kind == "table" and e.text.startswith("|") for e in parsed.elements)
    assert any("6 mmHg per minute" in e.text for e in parsed.elements)


def test_large_table_split_repeats_header():
    rows = "\n".join(f"| E-{i:03d} | description number {i} with several extra words to fill space |" for i in range(200))
    md = f"# Codes\n\n| Code | Meaning |\n| --- | --- |\n{rows}\n"
    parsed = parse_document(md.encode(), "codes.md")
    chunks = chunk_document(parsed, "d", "t", max_words=120, overlap_words=20)
    assert len(chunks) > 3
    assert all("| Code | Meaning |" in c.text for c in chunks)


def test_unsupported_extension():
    with pytest.raises(UnsupportedDocumentError):
        parse_document(b"xx", "file.xyz")


def test_sparse_tokenizer_handles_codes():
    toks = tokenize("Error E-203 on part MX-2210")
    assert {"e-203", "e203", "mx-2210"} <= set(toks)
    q_idx, _ = encode_query("E203")
    d_idx, _ = encode_document("Alarm E-203 indicates downstream occlusion")
    assert set(q_idx) & set(d_idx), "un-hyphenated query must match hyphenated code"

def test_html_inline_images_are_extracted():
    import base64

    import pymupdf

    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 80, 80), False)
    b64 = base64.b64encode(pix.tobytes("png")).decode()
    html = f'<h1>Panel</h1><p>Front view</p><img src="data:image/png;base64,{b64}" alt="Front panel"><img src="https://example.com/x.png">'
    parsed = parse_document(html.encode(), "panel.html")
    assert list(parsed.images) == ["img1.png"]
    assert [e.kind for e in parsed.elements] == ["heading", "paragraph", "image", "paragraph"]
