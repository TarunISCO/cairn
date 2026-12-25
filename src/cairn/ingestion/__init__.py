from __future__ import annotations

from pathlib import Path

from cairn.ingestion.chunker import chunk_document
from cairn.models import ParsedDocument

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".html", ".htm", ".md", ".markdown", ".txt"}

_CONTENT_TYPES = {
    "application/pdf": ".pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
    "text/html": ".html",
    "text/markdown": ".md",
    "text/plain": ".txt",
}


class UnsupportedDocumentError(ValueError):
    pass


def detect_extension(filename: str, content_type: str | None = None) -> str:
    ext = Path(filename).suffix.lower()
    if ext in SUPPORTED_EXTENSIONS:
        return ext
    if content_type:
        mapped = _CONTENT_TYPES.get(content_type.split(";")[0].strip().lower())
        if mapped:
            return mapped
    raise UnsupportedDocumentError(
        f"Unsupported document type '{ext or content_type}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def parse_document(
    data: bytes, filename: str, content_type: str | None = None, ocr: str = "auto", render_vector_graphics: bool = False
) -> ParsedDocument:
    ext = detect_extension(filename, content_type)
    if ext == ".pdf":
        from cairn.ingestion.pdf import parse_pdf

        return parse_pdf(data, filename, ocr=ocr, render_vector_graphics=render_vector_graphics)
    if ext == ".docx":
        from cairn.ingestion.docx_parser import parse_docx

        return parse_docx(data, filename)
    if ext in (".html", ".htm"):
        from cairn.ingestion.html_parser import parse_html

        return parse_html(data, filename)
    from cairn.ingestion.text_parser import parse_text

    return parse_text(data, filename)


__all__ = ["SUPPORTED_EXTENSIONS", "UnsupportedDocumentError", "chunk_document", "detect_extension", "parse_document"]
