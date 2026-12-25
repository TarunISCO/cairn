from __future__ import annotations

import re
from pathlib import Path

from cairn.ingestion.text_utils import clean_text
from cairn.models import Element, ParsedDocument

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET = re.compile(r"^\s*([-*+]|\d+[.)])\s+")


def parse_text(data: bytes, filename: str) -> ParsedDocument:
    """Parse Markdown or plain text (plain text is Markdown without headings)."""
    text = data.decode("utf-8", errors="replace").replace("\r\n", "\n")
    elements: list[Element] = []
    buf: list[str] = []
    buf_kind = "paragraph"
    in_code = False

    def flush() -> None:
        nonlocal buf, buf_kind
        if buf:
            body = "\n".join(buf) if buf_kind in ("table", "code", "list") else clean_text(" ".join(buf))
            if body.strip():
                elements.append(Element(kind=buf_kind, text=body.strip()))
        buf, buf_kind = [], "paragraph"

    for line in text.split("\n"):
        if line.strip().startswith("```"):
            if in_code:
                flush()
                in_code = False
            else:
                flush()
                in_code, buf_kind = True, "code"
            continue
        if in_code:
            buf.append(line)
            continue
        if m := _MD_HEADING.match(line):
            flush()
            elements.append(Element(kind="heading", text=clean_text(m.group(2)), level=len(m.group(1))))
            continue
        if not line.strip():
            flush()
            continue
        kind = "table" if line.lstrip().startswith("|") else "list" if _BULLET.match(line) else "paragraph"
        if kind != buf_kind and buf and not (buf_kind == "list" and kind == "paragraph"):
            flush()
        if not buf:
            buf_kind = kind
        buf.append(line.rstrip())
    flush()

    title = next((e.text for e in elements if e.kind == "heading" and e.level == 1), None) or Path(filename).stem
    return ParsedDocument(title=title, elements=elements)
