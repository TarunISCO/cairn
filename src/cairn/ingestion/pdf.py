from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from cairn.ingestion.text_utils import clean_text
from cairn.models import Element, ParsedDocument

_BULLET = re.compile(r"^\s*([•\-–\*▪◦●]|\d{1,2}[.)]|[a-z][.)])\s+")
_MARGIN = 0.07
_MIN_IMAGE_PX = 60


def _norm_margin_line(text: str) -> str:
    return re.sub(r"\d+", "#", text.strip().lower())


def _block_lines(block: dict) -> list[tuple[str, float, bool]]:
    """Return (text, max font size, all-bold) per line."""
    out = []
    for line in block.get("lines", []):
        spans = [s for s in line.get("spans", []) if s.get("text", "").strip()]
        if not spans:
            continue
        text = "".join(s["text"] for s in line["spans"])
        size = max(s["size"] for s in spans)
        bold = all((s["flags"] & 16) or "bold" in s.get("font", "").lower() for s in spans)
        out.append((text, size, bold))
    return out


def parse_pdf(data: bytes, filename: str, ocr: str = "auto") -> ParsedDocument:
    doc = pymupdf.open(stream=data, filetype="pdf")
    warnings: list[str] = []
    pages: list[dict] = []
    size_chars: Counter[float] = Counter()
    margin_counts: Counter[str] = Counter()
    ocr_failed = False

    for page in doc:
        height = page.rect.height
        page_dict = page.get_text("dict", sort=False)
        blocks = page_dict["blocks"]
        text_chars = sum(len(s["text"]) for b in blocks if b["type"] == 0 for ln in b["lines"] for s in ln["spans"])
        scanned = text_chars == 0 and any(b["type"] == 1 for b in blocks)
        if (ocr == "force" or (ocr == "auto" and scanned)) and not ocr_failed:
            try:
                # Pages that already have a text layer only get their images OCR'd (full=False).
                tp = page.get_textpage_ocr(full=text_chars == 0, dpi=200)
                blocks = page.get_text("dict", textpage=tp)["blocks"] + [b for b in blocks if b["type"] == 1]
                warnings.append(f"page {page.number + 1}: processed with OCR")
            except Exception:
                ocr_failed = True
                warnings.append("OCR requested but Tesseract is not available; install it to read scanned pages")
        elif scanned and ocr == "off":
            warnings.append(f"page {page.number + 1}: appears scanned; OCR is turned off for this document")
        try:
            tables = [(t.bbox, t.to_markdown()) for t in page.find_tables().tables]
        except Exception as exc:  # table detection is best-effort
            tables = []
            warnings.append(f"page {page.number + 1}: table detection failed ({exc})")
        seen_margin = set()
        for b in blocks:
            if b["type"] != 0:
                continue
            for text, size, _ in _block_lines(b):
                size_chars[round(size, 1)] += len(text)
            y0, y1 = b["bbox"][1], b["bbox"][3]
            if y1 < height * _MARGIN or y0 > height * (1 - _MARGIN):
                key = _norm_margin_line(" ".join(t for t, _, _ in _block_lines(b)))
                if key and key not in seen_margin:
                    seen_margin.add(key)
                    margin_counts[key] += 1
        pages.append({"number": page.number + 1, "height": height, "blocks": blocks, "tables": tables})

    body_size = size_chars.most_common(1)[0][0] if size_chars else 10.0
    page_total = len(pages)
    repeated_margin = {k for k, c in margin_counts.items() if page_total >= 2 and c >= max(2, page_total * 0.5)}

    def is_margin_noise(block: dict, height: float) -> bool:
        y0, y1 = block["bbox"][1], block["bbox"][3]
        if not (y1 < height * _MARGIN or y0 > height * (1 - _MARGIN)):
            return False
        text = " ".join(t for t, _, _ in _block_lines(block))
        return _norm_margin_line(text) in repeated_margin or bool(re.fullmatch(r"(page\s*)?\d+(\s*(of|/)\s*\d+)?", text.strip().lower()))

    # Heading levels: distinct sizes noticeably larger than body text, largest = level 1
    heading_sizes = sorted({s for s in size_chars if s >= body_size + 1.5}, reverse=True)

    def heading_level(lines: list[tuple[str, float, bool]], text: str) -> int | None:
        if not lines or len(text) > 120 or len(text.split()) > 16 or text.endswith((".", ":", ";", ",")):
            return None
        size = max(sz for _, sz, _ in lines)
        if size >= body_size + 1.5:
            closest = min(heading_sizes, key=lambda h: abs(h - size)) if heading_sizes else size
            return min(heading_sizes.index(closest) + 1 if heading_sizes else 1, 4)
        if all(b for _, _, b in lines) and size >= body_size - 0.5 and len(lines) <= 2:
            return min(len(heading_sizes) + 1, 5)
        return None

    elements: list[Element] = []
    images: dict[str, bytes] = {}
    for p in pages:
        pno, height = p["number"], p["height"]
        pending_tables = sorted(p["tables"], key=lambda t: t[0][1])
        table_boxes = [pymupdf.Rect(t[0]) for t in p["tables"]]

        def flush_tables_before(y: float) -> None:
            while pending_tables and pending_tables[0][0][1] <= y:
                md = clean_text(pending_tables.pop(0)[1].replace("<br>", " "))
                if md:
                    elements.append(Element(kind="table", text=md, page=pno))

        for b in p["blocks"]:
            rect = pymupdf.Rect(b["bbox"])
            flush_tables_before(rect.y0)
            if any(tb.contains(pymupdf.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)) for tb in table_boxes):
                continue
            if b["type"] == 1:
                if rect.width >= _MIN_IMAGE_PX and rect.height >= _MIN_IMAGE_PX and b.get("image"):
                    ref = f"p{pno}_img{len(images) + 1}.{b.get('ext', 'png')}"
                    images[ref] = b["image"]
                    elements.append(Element(kind="image", page=pno, image_ref=ref))
                continue
            if is_margin_noise(b, height):
                continue
            lines = _block_lines(b)
            if not lines:
                continue
            text = clean_text(" ".join(t.strip() for t, _, _ in lines))
            level = heading_level(lines, text)
            if level is not None:
                elements.append(Element(kind="heading", text=text, level=level, page=pno))
                continue
            # Split blocks that contain several bullet items
            items: list[str] = []
            for t, _, _ in lines:
                if _BULLET.match(t) or not items:
                    items.append(t.strip())
                else:
                    items[-1] += " " + t.strip()
            if len(items) > 1 or _BULLET.match(items[0]):
                elements.append(Element(kind="list", text="\n".join(clean_text(i) for i in items), page=pno))
            else:
                elements.append(Element(kind="paragraph", text=text, page=pno))
        flush_tables_before(float("inf"))

    title = (doc.metadata or {}).get("title") or ""
    if not title.strip():
        first_heading = next((e.text for e in elements if e.kind == "heading"), None)
        title = first_heading or Path(filename).stem
    return ParsedDocument(title=title.strip(), elements=elements, page_count=page_total, warnings=warnings, images=images)
