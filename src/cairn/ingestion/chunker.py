from __future__ import annotations

import re
import uuid

from cairn.ingestion.text_utils import word_count
from cairn.models import Chunk, Element, ParsedDocument

_NS = uuid.UUID("6f1c1d1e-8a5b-4f7e-9c61-2b0e4b9a7d10")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def _split_long(el: Element, max_words: int) -> list[Element]:
    if word_count(el.text) <= max_words:
        return [el]
    if el.kind == "table":
        lines = el.text.split("\n")
        header, rows = lines[:2], lines[2:]
        parts, cur = [], []
        for row in rows:
            if cur and word_count("\n".join(header + cur + [row])) > max_words:
                parts.append(cur)
                cur = []
            cur.append(row)
        if cur:
            parts.append(cur)
        return [Element(kind="table", text="\n".join(header + p), page=el.page) for p in parts]
    units = el.text.split("\n") if el.kind in ("list", "code", "figure") else _SENTENCE.split(el.text)
    out, cur = [], []
    for u in units:
        if cur and word_count(" ".join(cur + [u])) > max_words:
            out.append(cur)
            cur = []
        if word_count(u) > max_words:  # pathological single unit: hard split by words
            words = u.split()
            out.extend([" ".join(words[i : i + max_words])] for i in range(0, len(words), max_words))
            continue
        cur.append(u)
    if cur:
        out.append(cur)
    sep = "\n" if el.kind in ("list", "code", "figure") else " "
    return [
        Element(kind=el.kind, text=sep.join(part), page=el.page, image_ref=el.image_ref, generated_by=el.generated_by)
        for part in out
    ]


def chunk_document(
    parsed: ParsedDocument, doc_id: str, tenant_id: str, max_words: int = 220, overlap_words: int = 40
) -> list[Chunk]:
    """Structure-aware chunking: chunks never cross section boundaries, tables stay intact
    (split by rows with repeated headers when large), and every chunk carries its section path and pages."""
    chunks: list[Chunk] = []
    stack: list[tuple[int, str]] = []
    cur: list[Element] = []
    pending_images: list[str] = []

    def path() -> list[str]:
        return [t for _, t in stack if t != parsed.title]

    def context(p: list[str]) -> str:
        return " > ".join([parsed.title, *p])

    def emit(elements: list[Element]) -> None:
        nonlocal pending_images
        if not any(e.text.strip() for e in elements):
            return
        pages = [e.page for e in elements if e.page is not None]
        p = path()
        idx = len(chunks)
        chunks.append(
            Chunk(
                id=str(uuid.uuid5(_NS, f"{tenant_id}:{doc_id}:{idx}")),
                doc_id=doc_id,
                tenant_id=tenant_id,
                chunk_index=idx,
                text="\n\n".join(e.text for e in elements if e.text.strip()),
                context=context(p),
                section_path=p,
                page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None,
                kinds=sorted({e.kind for e in elements}),
                image_refs=list(dict.fromkeys([*pending_images, *(e.image_ref for e in elements if e.kind == "figure" and e.image_ref)])),
                generated_by=sorted({e.generated_by for e in elements if e.generated_by}),
            )
        )
        pending_images = []

    def flush(overlap: bool = False) -> None:
        nonlocal cur
        emit(cur)
        carry: list[Element] = []
        if overlap and overlap_words > 0:
            for e in reversed(cur):
                if e.kind not in ("paragraph", "list") or word_count(" ".join(x.text for x in carry)) + word_count(e.text) > overlap_words:
                    break
                carry.insert(0, e)
        cur = carry

    for raw in parsed.elements:
        if raw.kind == "image":
            if raw.image_ref:
                pending_images.append(raw.image_ref)
            continue
        if raw.kind == "heading":
            flush()
            level = raw.level or 1
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, raw.text))
            continue
        for el in _split_long(raw, max_words):
            if el.kind == "table":
                lead_words = word_count(" ".join(e.text for e in cur))
                if cur and lead_words <= 60 and lead_words + word_count(el.text) <= max_words * 1.5:
                    emit([*cur, el])  # keep a short lead-in ("The following specifications…") with its table
                    cur = []
                else:
                    flush()
                    emit([el])
                continue
            if cur and word_count(" ".join(e.text for e in cur)) + word_count(el.text) > max_words:
                flush(overlap=True)
            cur.append(el)
    flush()
    if pending_images and chunks:
        chunks[-1].image_refs.extend(pending_images)
    return chunks
