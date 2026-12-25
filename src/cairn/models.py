from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ElementKind = Literal["heading", "paragraph", "list", "table", "image", "code"]
SearchMode = Literal["hybrid", "dense", "sparse"]
Role = Literal["admin", "writer", "reader", "service"]


class Element(BaseModel):
    """A structural unit extracted from a document, in reading order."""

    kind: ElementKind
    text: str = ""
    level: int | None = None  # heading level (1 = top)
    page: int | None = None  # 1-based page number when the format has pages
    image_ref: str | None = None  # stored image file name for kind == "image"


class ParsedDocument(BaseModel):
    title: str
    elements: list[Element]
    page_count: int | None = None
    warnings: list[str] = Field(default_factory=list)
    images: dict[str, bytes] = Field(default_factory=dict, exclude=True)  # image_ref -> PNG bytes


class Chunk(BaseModel):
    id: str
    doc_id: str
    tenant_id: str
    chunk_index: int
    text: str
    context: str  # "Title > Section > Subsection" prefix used for embedding and display
    section_path: list[str]
    page_start: int | None = None
    page_end: int | None = None
    kinds: list[str]
    image_refs: list[str] = Field(default_factory=list)

    @property
    def embed_text(self) -> str:
        return f"{self.context}\n\n{self.text}" if self.context else self.text


class Principal(BaseModel):
    tenant_id: str
    user_id: str
    groups: list[str] = Field(default_factory=list)
    role: Role = "reader"
    key_id: str | None = None

    @property
    def bypasses_acl(self) -> bool:
        return self.role == "admin"

    def access_tokens(self) -> list[str]:
        return ["*", f"user:{self.user_id}", *(f"group:{g}" for g in self.groups)]

    def can_write(self) -> bool:
        return self.role in ("admin", "writer")


class Citation(BaseModel):
    doc_id: str
    title: str
    filename: str | None = None
    external_id: str | None = None
    page_start: int | None = None
    page_end: int | None = None
    section: str
    chunk_id: str

    @property
    def label(self) -> str:
        pages = ""
        if self.page_start:
            pages = f", p. {self.page_start}"
            if self.page_end and self.page_end != self.page_start:
                pages += f"-{self.page_end}"
        return f"{self.title}{pages} — {self.section}" if self.section else f"{self.title}{pages}"


class SearchHit(BaseModel):
    rank: int
    score: float
    retrieval_score: float
    rerank_score: float | None = None
    text: str
    citation: Citation
    kinds: list[str]
    image_refs: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=100)
    mode: SearchMode = "hybrid"
    rerank: bool = True
    doc_ids: list[str] | None = None
    metadata_filter: dict[str, str | int | bool] | None = None


class SearchResponse(BaseModel):
    query_id: str
    query: str
    mode: SearchMode
    reranked: bool
    latency_ms: float
    hits: list[SearchHit]


class AnswerRequest(SearchRequest):
    top_k: int | None = Field(default=6, ge=1, le=30)


class AnswerResponse(BaseModel):
    query_id: str
    answer: str
    abstained: bool
    citations: list[Citation]
    hits: list[SearchHit]
    llm_provider: str
    latency_ms: float


class DocumentInfo(BaseModel):
    id: str
    tenant_id: str
    external_id: str | None
    title: str
    filename: str
    content_type: str | None
    sha256: str
    acl: list[str]
    metadata: dict[str, Any]
    status: Literal["pending", "processing", "ready", "failed"]
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    chunk_count: int = 0
    page_count: int | None = None
    image_count: int = 0
    created_at: str
    updated_at: str


class EvalJudgement(BaseModel):
    doc: str  # doc id, external id, filename or title
    page: int | None = None
    contains: str | None = None
    section: str | None = None


class EvalCase(BaseModel):
    id: str | None = None
    query: str
    relevant: list[EvalJudgement]


class EvalRequest(BaseModel):
    dataset_name: str = "default"
    cases: list[EvalCase]
    k: int = Field(default=5, ge=1, le=50)
    configs: list[dict[str, Any]] = Field(
        default_factory=lambda: [
            {"mode": "dense", "rerank": False},
            {"mode": "sparse", "rerank": False},
            {"mode": "hybrid", "rerank": False},
            {"mode": "hybrid", "rerank": True},
        ]
    )
