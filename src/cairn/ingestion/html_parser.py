from __future__ import annotations

import base64
import binascii
import re
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag

from cairn.ingestion.text_utils import clean_text, rows_to_markdown
from cairn.models import Element, ParsedDocument

_DROP = ["script", "style", "noscript", "nav", "footer", "aside", "form", "svg", "iframe"]
_HEADINGS = {f"h{i}": i for i in range(1, 7)}
_BLOCKS = {"p", "pre", "blockquote", "dt", "dd", "figcaption", "summary", "address"}
_DATA_URI = re.compile(r"^data:image/(png|jpeg|jpg|gif|webp|bmp|svg\+xml);base64,(.+)$", re.S | re.I)


def parse_html(data: bytes, filename: str) -> ParsedDocument:
    soup = BeautifulSoup(data, "lxml")
    for tag in soup(_DROP):
        tag.decompose()
    title = clean_text(soup.title.get_text()) if soup.title else ""
    elements: list[Element] = []
    images: dict[str, bytes] = {}

    def text_of(node: Tag) -> str:
        return clean_text(node.get_text(" "))

    def walk(node: Tag) -> None:
        for child in node.children:
            if isinstance(child, NavigableString):
                text = clean_text(str(child))
                if text and child.parent is not None and child.parent.name not in ("html", "head"):
                    elements.append(Element(kind="paragraph", text=text))
                continue
            if not isinstance(child, Tag):
                continue
            name = child.name
            if name in _HEADINGS:
                text = text_of(child)
                if text:
                    elements.append(Element(kind="heading", text=text, level=_HEADINGS[name]))
            elif name == "table":
                rows = [[text_of(c) for c in tr.find_all(["th", "td"])] for tr in child.find_all("tr")]
                caption = child.find("caption")
                md = rows_to_markdown(rows)
                if md:
                    elements.append(Element(kind="table", text=(f"{text_of(caption)}\n\n" if caption else "") + md))
            elif name in ("ul", "ol"):
                items = [text_of(li) for li in child.find_all("li", recursive=False)]
                items = [i for i in items if i]
                if items:
                    elements.append(Element(kind="list", text="\n".join(f"- {i}" for i in items)))
            elif name == "pre":
                text = child.get_text().strip()
                if text:
                    elements.append(Element(kind="code", text=text))
            elif name in _BLOCKS:
                text = text_of(child)
                if text:
                    elements.append(Element(kind="paragraph", text=text))
            elif name == "img":
                alt = clean_text(child.get("alt", ""))
                src = str(child.get("src") or "")
                m = _DATA_URI.match(src)
                if m:
                    try:
                        blob = base64.b64decode(m.group(2), validate=False)
                    except (binascii.Error, ValueError):
                        blob = b""
                    if blob:
                        ref = f"img{len(images) + 1}.{m.group(1).replace('jpeg', 'jpg').replace('svg+xml', 'svg')}"
                        if not ref.endswith(".svg"):
                            images[ref] = blob
                            elements.append(Element(kind="image", image_ref=ref))
                if alt:
                    elements.append(Element(kind="paragraph", text=f"[Figure: {alt}]"))
            elif name in ("br", "hr", "head", "title", "meta", "link"):
                continue
            else:
                walk(child)

    walk(soup.body or soup)
    if not title:
        title = next((e.text for e in elements if e.kind == "heading"), Path(filename).stem)
    return ParsedDocument(title=title, elements=elements, images=images)
