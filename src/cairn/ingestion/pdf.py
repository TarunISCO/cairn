from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pymupdf

from cairn.ingestion.text_utils import clean_text
from cairn.models import Element, ParsedDocument

_BULLET = re.compile(r"^\s*([•\-–\*▪◦●]|\d{1,2}[.)]|[a-z][.)])\s+")
_CAPTION = re.compile(r"^(fig(ure)?|chart|diagram|graph|exhibit)\.?\s*[\dA-Z]", re.I)
_MARGIN = 0.07
_MIN_IMAGE_PX = 60
# Vector figures (charts/diagrams drawn with PDF path operators rather than embedded as images)
_VEC_MIN_W, _VEC_MIN_H = 100, 60  # points
_VEC_MIN_ITEMS = 6  # lines/rects/curves; a bordered text box or a rule has far fewer
_VEC_MAX_INNER_WORDS = 80  # more running text than this inside a box means it is a text panel, not a figure
_VEC_LABEL_PAD = 18  # axis titles, tick labels and legends sit just outside the plotted area
_VEC_LABEL_MAX_WORDS = 20
_VEC_DPI = 150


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


def _area(r: pymupdf.Rect) -> float:
    return max(0.0, r.width) * max(0.0, r.height)


def _overlap(a: pymupdf.Rect, b: pymupdf.Rect) -> float:
    """Intersection area as a share of the smaller rectangle."""
    inter = pymupdf.Rect(a) & b
    smaller = min(_area(a), _area(b))
    return _area(inter) / smaller if smaller and not inter.is_empty else 0.0


def _center(r: pymupdf.Rect) -> pymupdf.Point:
    return pymupdf.Point((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)


def _inside(r: pymupdf.Rect, region: pymupdf.Rect, tol: float = 1.0) -> bool:
    c = _center(r)
    return region.x0 - tol <= c.x <= region.x1 + tol and region.y0 - tol <= c.y <= region.y1 + tol


def parse_pdf(data: bytes, filename: str, ocr: str = "auto", render_vector_graphics: bool = False) -> ParsedDocument:
    """Parse a PDF into structured elements.

    ``render_vector_graphics`` additionally detects charts and diagrams drawn with vector paths (which have no
    embedded image to extract), renders each region to PNG and emits it as an image element whose ``text`` holds
    the labels found inside it. Only worth doing when the images will be transcribed by a vision model.
    """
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

    def vector_figures(page: pymupdf.Page, blocks: list[dict], table_boxes: list[pymupdf.Rect], height: float) -> list[dict]:
        """Locate line-art charts/diagrams on a page and render them; returns [{rect, png, labels, absorbed}]."""
        try:
            page_area = _area(page.rect)
            drawings = [d for d in page.get_drawings() if _area(d["rect"]) < page_area * 0.5]  # skip page backgrounds
            if len(drawings) < _VEC_MIN_ITEMS:
                return []
            clusters = page.cluster_drawings(drawings=drawings, x_tolerance=8, y_tolerance=8)
        except Exception as exc:
            warnings.append(f"page {page.number + 1}: vector graphics detection failed ({exc})")
            return []
        image_boxes = [pymupdf.Rect(b["bbox"]) for b in blocks if b["type"] == 1]
        found: list[dict] = []
        absorbed: set[int] = set()
        for c in sorted(clusters, key=lambda r: (r.y0, r.x0)):
            if c.width < _VEC_MIN_W or c.height < _VEC_MIN_H or _area(c) > page_area * 0.9:
                continue
            # Ruled tables are vector graphics too; find_tables already turns those into markdown.
            if any(_overlap(c, b) > 0.3 for b in [*table_boxes, *image_boxes, *(f["rect"] for f in found)]):
                continue
            if sum(len(d["items"]) for d in drawings if _inside(d["rect"], c)) < _VEC_MIN_ITEMS:
                continue
            inner = [i for i, b in enumerate(blocks) if b["type"] == 0 and i not in absorbed and _inside(pymupdf.Rect(b["bbox"]), c)]
            inner_words = sum(len(" ".join(t for t, _, _ in _block_lines(blocks[i])).split()) for i in inner)
            if inner_words > _VEC_MAX_INNER_WORDS:
                continue  # a bordered text panel or callout, not a figure
            region = pymupdf.Rect(c)
            take = list(inner)
            # Grow outwards a few times so an axis title below the tick labels is reached through them.
            for _ in range(3):
                near = pymupdf.Rect(region) + (-_VEC_LABEL_PAD, -_VEC_LABEL_PAD, _VEC_LABEL_PAD, _VEC_LABEL_PAD)
                added = False
                for i, b in enumerate(blocks):
                    if b["type"] != 0 or i in absorbed or i in take:
                        continue
                    r = pymupdf.Rect(b["bbox"])
                    if not _overlap(r, near) > 0.5 or is_margin_noise(b, height):
                        continue
                    lines = _block_lines(b)
                    text = clean_text(" ".join(t.strip() for t, _, _ in lines))
                    # Axis titles, tick labels and legends are short; captions, headings and sentences stay in the text flow.
                    words = len(text.split())
                    if (
                        not lines or words > _VEC_LABEL_MAX_WORDS or _CAPTION.match(text) or (words > 6 and text.endswith("."))
                        or heading_level(lines, text) is not None
                    ):
                        continue
                    take.append(i)
                    added = True
                for i in take:
                    region |= pymupdf.Rect(blocks[i]["bbox"])
                if not added:
                    break
            clip = (region + (-4, -4, 4, 4)) & page.rect
            try:
                png = page.get_pixmap(clip=clip, dpi=_VEC_DPI).tobytes("png")
            except Exception as exc:
                warnings.append(f"page {page.number + 1}: could not render vector figure ({exc})")
                continue
            ordered = sorted(take, key=lambda i: (round(blocks[i]["bbox"][1]), blocks[i]["bbox"][0]))
            labels = "; ".join(t for t in (clean_text(" ".join(t.strip() for t, _, _ in _block_lines(blocks[i]))) for i in ordered) if t)
            absorbed.update(take)
            found.append({"rect": region, "png": png, "labels": labels, "absorbed": set(take)})
        return found

    elements: list[Element] = []
    images: dict[str, bytes] = {}
    vector_count = 0
    for p in pages:
        pno, height = p["number"], p["height"]
        table_boxes = [pymupdf.Rect(t[0]) for t in p["tables"]]
        vectors = vector_figures(doc[pno - 1], p["blocks"], table_boxes, height) if render_vector_graphics else []
        skip_blocks = {i for v in vectors for i in v["absorbed"]}
        # Tables and rendered vector figures are interleaved with text by their top edge.
        pending: list[tuple[float, str, object]] = sorted(
            [(t[0][1], "table", t[1]) for t in p["tables"]] + [(v["rect"].y0, "vector", v) for v in vectors], key=lambda x: x[0]
        )

        def flush_tables_before(y: float) -> None:
            nonlocal vector_count
            while pending and pending[0][0] <= y:
                _, kind, payload = pending.pop(0)
                if kind == "table":
                    md = clean_text(str(payload).replace("<br>", " "))
                    if md:
                        elements.append(Element(kind="table", text=md, page=pno))
                else:
                    vector_count += 1
                    ref = f"p{pno}_vec{vector_count}.png"
                    images[ref] = payload["png"]  # type: ignore[index]
                    elements.append(Element(kind="image", page=pno, image_ref=ref, text=payload["labels"]))  # type: ignore[index]

        for bi, b in enumerate(p["blocks"]):
            if bi in skip_blocks:
                continue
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
