from __future__ import annotations

import io
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from cairn.ingestion.text_utils import clean_text, rows_to_markdown
from cairn.models import Element, ParsedDocument

_HEADING = re.compile(r"^heading\s*(\d)$", re.I)


def parse_docx(data: bytes, filename: str) -> ParsedDocument:
    doc = Document(io.BytesIO(data))
    elements: list[Element] = []
    images: dict[str, bytes] = {}
    title = (doc.core_properties.title or "").strip()
    page = 1
    has_page_info = False
    # Word-rendered breaks are authoritative when present; otherwise fall back to explicit page breaks.
    use_rendered = doc.element.body.find(".//" + qn("w:lastRenderedPageBreak")) is not None

    for child in doc.element.body.iterchildren():
        tag = child.tag.split("}")[-1]
        if tag == "p":
            if use_rendered:
                breaks = len(child.findall(".//" + qn("w:lastRenderedPageBreak")))
            else:
                breaks = sum(1 for br in child.findall(".//" + qn("w:br")) if br.get(qn("w:type")) == "page")
            if breaks:
                has_page_info = True
                page += breaks
            para = Paragraph(child, doc)
            for blip in child.findall(".//" + qn("a:blip")):
                rid = blip.get(qn("r:embed"))
                part = doc.part.related_parts.get(rid) if rid else None
                if part is not None:
                    ext = Path(getattr(part, "partname", "img.png")).suffix.lstrip(".") or "png"
                    ref = f"img{len(images) + 1}.{ext}"
                    images[ref] = part.blob
                    elements.append(Element(kind="image", page=page, image_ref=ref))
            text = clean_text(para.text)
            if not text:
                continue
            style = (para.style.name if para.style is not None else "") or ""
            if style.lower() == "title":
                title = title or text
                elements.append(Element(kind="heading", text=text, level=1, page=page))
            elif m := _HEADING.match(style):
                elements.append(Element(kind="heading", text=text, level=int(m.group(1)) + 1, page=page))
            elif "list" in style.lower() or child.find(".//" + qn("w:numPr")) is not None:
                if elements and elements[-1].kind == "list":
                    elements[-1].text += "\n- " + text
                else:
                    elements.append(Element(kind="list", text="- " + text, page=page))
            else:
                elements.append(Element(kind="paragraph", text=text, page=page))
        elif tag == "tbl":
            table = Table(child, doc)
            rows = []
            for row in table.rows:
                cells, prev = [], None
                for cell in row.cells:  # merged cells repeat the same object
                    cells.append("" if cell._tc is prev else cell.text)
                    prev = cell._tc
                rows.append(cells)
            md = rows_to_markdown(rows)
            if md:
                elements.append(Element(kind="table", text=md, page=page))

    if not has_page_info:
        for e in elements:
            e.page = None
    if not title:
        title = next((e.text for e in elements if e.kind == "heading"), Path(filename).stem)
    return ParsedDocument(
        title=title,
        elements=elements,
        page_count=page if has_page_info else None,
        images=images,
        warnings=[] if has_page_info else ["DOCX has no page-break information; citations use sections only"],
    )
