from __future__ import annotations

import json
import logging
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, Field

from cairn import __version__
from cairn.config import Settings, get_settings
from cairn.ingestion import UnsupportedDocumentError
from cairn.models import AnswerRequest, AnswerResponse, DocumentInfo, EvalRequest, Principal, Role, SearchRequest, SearchResponse
from cairn.providers import ProviderConfigError, ProviderError
from cairn.service import NotFound, PermissionDenied, RetrievalService

STATIC_DIR = Path(__file__).parent / "static"
log = logging.getLogger("cairn.api")


# ---------------------------------------------------------------- request bodies
class DocumentPatch(BaseModel):
    acl: list[str] | None = None
    metadata: dict[str, Any] | None = None
    title: str | None = None


class ReprocessIn(BaseModel):
    options: dict[str, Any] | None = Field(default=None, description="Ingestion option overrides; omitted keys keep current values")


class FeedbackIn(BaseModel):
    query_id: str
    rating: int = Field(description="+1 helpful, -1 not helpful")
    chunk_id: str | None = None
    comment: str | None = Field(default=None, max_length=2000)


class TenantIn(BaseModel):
    name: str = Field(min_length=2, max_length=100, pattern=r"^[\w\-. ]+$")


class ApiKeyIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w.@\-]+$")
    groups: list[str] = Field(default_factory=list)
    role: Role = "reader"
    name: str | None = None


# ---------------------------------------------------------------- dependencies
def get_service(request: Request) -> RetrievalService:
    return request.app.state.service


def get_principal(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
    authorization: Annotated[str | None, Header()] = None,
    x_cairn_user: Annotated[str | None, Header()] = None,
    x_cairn_groups: Annotated[str | None, Header()] = None,
) -> Principal:
    raw = x_api_key or (authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else None)
    if not raw:
        raise HTTPException(401, "missing API key (X-API-Key or Authorization: Bearer)")
    principal = get_service(request).meta.authenticate(raw)
    if not principal:
        raise HTTPException(401, "invalid or revoked API key")
    if x_cairn_user or x_cairn_groups:
        # Service keys let a customer's application (or MCP gateway) enforce its end-users' permissions.
        if principal.role != "service":
            raise HTTPException(403, "only 'service' keys may act on behalf of users")
        if not x_cairn_user:
            raise HTTPException(400, "X-Cairn-User is required when acting on behalf of a user")
        groups = [g.strip() for g in (x_cairn_groups or "").split(",") if g.strip()]
        principal = Principal(tenant_id=principal.tenant_id, user_id=x_cairn_user, groups=groups, role="reader", key_id=principal.key_id)
    return principal


def require_tenant_admin(principal: Annotated[Principal, Depends(get_principal)]) -> Principal:
    if principal.role != "admin":
        raise HTTPException(403, "admin key required")
    return principal


def require_platform_admin(request: Request, x_admin_key: Annotated[str | None, Header()] = None) -> None:
    expected = get_service(request).s.admin_api_key
    if not expected:
        raise HTTPException(503, "platform admin API disabled (set CAIRN_ADMIN_API_KEY)")
    if not x_admin_key or not secrets.compare_digest(x_admin_key, expected):
        raise HTTPException(401, "invalid admin key")


Svc = Annotated[RetrievalService, Depends(get_service)]
User = Annotated[Principal, Depends(get_principal)]
Admin = Annotated[Principal, Depends(require_tenant_admin)]


def _parse_list(value: str | None) -> list[str] | None:
    if value is None or not value.strip():
        return None
    value = value.strip()
    if value.startswith("["):
        return [str(v) for v in json.loads(value)]
    return [v.strip() for v in value.split(",") if v.strip()]


def _parse_options(value: str | None) -> dict[str, Any] | None:
    if value is None or not value.strip():
        return None
    try:
        opts = json.loads(value)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"options must be a JSON object ({exc.msg})") from exc
    if not isinstance(opts, dict):
        raise HTTPException(400, "options must be a JSON object")
    return opts


def _submit(svc: RetrievalService, doc: DocumentInfo, keep_title: bool) -> DocumentInfo:
    try:
        svc.submit_processing(doc.tenant_id, doc.id, keep_title)
    except Exception as exc:
        log.exception("could not queue %s", doc.id)
        svc.meta.update_document(doc.tenant_id, doc.id, status="failed", error=f"could not queue for processing: {type(exc).__name__}")
        raise HTTPException(503, "the ingestion queue is unavailable; the document was stored — reprocess it later") from exc
    return doc


# ---------------------------------------------------------------- app factory
def create_app(service: RetrievalService | None = None, settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if getattr(app.state, "service", None) is None:
            app.state.service = RetrievalService(settings or get_settings())
            app.state.owns_service = True
        svc: RetrievalService = app.state.service
        if not svc.queue.durable:
            # In-process queue: jobs did not survive the restart, so pick up interrupted documents.
            try:
                svc.recover_stale_jobs(include_pending=True)
            except Exception:
                log.exception("could not recover interrupted ingestion jobs")
        yield
        if getattr(app.state, "owns_service", False):
            app.state.service.close()

    app = FastAPI(
        title="Cairn — Retrieval-as-a-Service",
        version=__version__,
        description="Permission-aware hybrid retrieval with citations over enterprise documents.",
        lifespan=lifespan,
    )
    app.state.service = service
    app.state.owns_service = False

    @app.exception_handler(PermissionDenied)
    async def _denied(_: Request, exc: PermissionDenied):
        return JSONResponse({"detail": str(exc) or "forbidden"}, status_code=403)

    @app.exception_handler(NotFound)
    async def _missing(_: Request, exc: NotFound):
        return JSONResponse({"detail": f"not found: {exc}"}, status_code=404)

    @app.exception_handler(UnsupportedDocumentError)
    async def _unsupported(_: Request, exc: UnsupportedDocumentError):
        return JSONResponse({"detail": str(exc)}, status_code=415)

    @app.exception_handler(ValueError)
    async def _bad(_: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ProviderError)
    async def _provider(_: Request, exc: ProviderError):
        status = 500 if isinstance(exc, ProviderConfigError) else 502
        return JSONResponse({"detail": str(exc)}, status_code=status)

    # ------------------------------------------------------------ system & UI
    @app.get("/", include_in_schema=False)
    def root():
        return RedirectResponse("/ui")

    @app.get("/ui", include_in_schema=False)
    def ui():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/healthz", tags=["system"])
    def healthz(svc: Svc):
        return {"status": "ok", "version": __version__, **svc.info()}

    @app.get("/livez", tags=["system"])
    def livez():
        """Liveness: the process is up (no dependency checks)."""
        return {"status": "ok"}

    @app.get("/readyz", tags=["system"])
    def readyz(svc: Svc):
        """Readiness: every connector (metadata DB, vector store, storage, cache, queue) answers."""
        checks = svc.readiness()
        ok = all(v == "ok" for v in checks.values())
        return JSONResponse({"status": "ready" if ok else "unavailable", "checks": checks}, status_code=200 if ok else 503)

    @app.get("/v1/me", tags=["system"])
    def me(principal: User):
        return principal.model_dump()

    # ------------------------------------------------------------ documents
    @app.post("/v1/documents", tags=["documents"], status_code=202, response_model=DocumentInfo)
    async def upload_document(
        svc: Svc,
        principal: User,
        file: Annotated[UploadFile, File()],
        acl: Annotated[str | None, Form(description="Comma list or JSON list: '*', 'group:<g>', 'user:<u>'")] = None,
        title: Annotated[str | None, Form()] = None,
        external_id: Annotated[str | None, Form(description="Your stable id; re-uploading replaces the document")] = None,
        metadata: Annotated[str | None, Form(description="JSON object, filterable at query time")] = None,
        options: Annotated[
            str | None,
            Form(description='JSON object of ingestion options, e.g. {"images": "describe", "ocr": "auto"}; see GET /v1/settings/ingestion'),
        ] = None,
        wait: Annotated[bool, Query(description="Process synchronously and return the final status")] = False,
    ):
        data = await file.read()
        meta = json.loads(metadata) if metadata else None
        if meta is not None and not isinstance(meta, dict):
            raise HTTPException(400, "metadata must be a JSON object")
        opts = _parse_options(options)
        doc, needs = svc.create_document(
            principal, file.filename or "document", data, content_type=file.content_type, acl=_parse_list(acl),
            title=title, external_id=external_id, metadata=meta, options=opts,
        )
        if not needs:
            return doc
        if wait:
            from starlette.concurrency import run_in_threadpool

            return await run_in_threadpool(svc.process_document, principal.tenant_id, doc.id, bool(title))
        return _submit(svc, doc, bool(title))

    @app.get("/v1/documents", tags=["documents"], response_model=list[DocumentInfo])
    def list_documents(
        svc: Svc, principal: User, response: Response,
        limit: int | None = Query(None, ge=1, le=1000), offset: int = Query(0, ge=0),
    ):
        docs = svc.list_documents(principal)
        response.headers["X-Total-Count"] = str(len(docs))
        return docs[offset : offset + limit] if limit is not None else docs[offset:]

    @app.get("/v1/documents/{doc_id}", tags=["documents"], response_model=DocumentInfo)
    def get_document(svc: Svc, principal: User, doc_id: str):
        return svc.get_document(principal, doc_id)

    @app.patch("/v1/documents/{doc_id}", tags=["documents"], response_model=DocumentInfo)
    def patch_document(svc: Svc, principal: User, doc_id: str, body: DocumentPatch):
        return svc.update_document_access(principal, doc_id, acl=body.acl, metadata=body.metadata, title=body.title)

    @app.delete("/v1/documents/{doc_id}", tags=["documents"], status_code=204)
    def delete_document(svc: Svc, principal: User, doc_id: str):
        svc.delete_document(principal, doc_id)

    @app.post("/v1/documents/{doc_id}/reprocess", tags=["documents"], status_code=202, response_model=DocumentInfo)
    async def reprocess_document(
        svc: Svc, principal: User, doc_id: str, body: ReprocessIn | None = None,
        wait: Annotated[bool, Query(description="Process synchronously and return the final status")] = False,
    ):
        doc = svc.reprocess_document(principal, doc_id, body.options if body else None)
        if wait:
            from starlette.concurrency import run_in_threadpool

            return await run_in_threadpool(svc.process_document, principal.tenant_id, doc.id, True)
        return _submit(svc, doc, True)

    # ------------------------------------------------------------ ingestion settings
    @app.get("/v1/settings/ingestion", tags=["settings"])
    def get_ingestion_settings(svc: Svc, principal: User):
        return svc.ingestion_settings(principal)

    @app.put("/v1/settings/ingestion", tags=["settings"])
    def put_ingestion_settings(svc: Svc, principal: Admin, body: dict[str, Any]):
        return svc.set_tenant_ingestion_defaults(principal, body)

    @app.get("/v1/documents/{doc_id}/chunks", tags=["documents"])
    def document_chunks(svc: Svc, principal: User, doc_id: str, start: int = Query(0, ge=0), limit: int = Query(50, ge=1, le=500)):
        return svc.document_chunks(principal, doc_id, start, limit)

    @app.get("/v1/documents/{doc_id}/images/{ref}", tags=["documents"])
    def document_image(svc: Svc, principal: User, doc_id: str, ref: str):
        data, media_type = svc.document_image(principal, doc_id, ref)
        return Response(data, media_type=media_type, headers={"Cache-Control": "private, max-age=3600"})

    @app.get("/v1/chunks/{chunk_id}", tags=["retrieval"])
    def chunk_context(svc: Svc, principal: User, chunk_id: str, window: int = Query(1, ge=0, le=5)):
        return svc.chunk_context(principal, chunk_id, window)

    # ------------------------------------------------------------ retrieval
    @app.post("/v1/search", tags=["retrieval"], response_model=SearchResponse)
    def search(svc: Svc, principal: User, body: SearchRequest):
        return svc.search(principal, body)

    @app.post("/v1/answer", tags=["retrieval"], response_model=AnswerResponse)
    def answer(svc: Svc, principal: User, body: AnswerRequest):
        return svc.answer(principal, body)

    @app.post("/v1/feedback", tags=["quality"], status_code=201)
    def feedback(svc: Svc, principal: User, body: FeedbackIn):
        return {"id": svc.feedback(principal, body.query_id, body.rating, body.chunk_id, body.comment)}

    # ------------------------------------------------------------ quality & monitoring
    @app.get("/v1/metrics", tags=["quality"])
    def metrics(svc: Svc, principal: Admin, days: int = Query(7, ge=1, le=365)):
        return svc.metrics(principal, days)

    @app.post("/v1/eval", tags=["quality"])
    def run_eval(svc: Svc, principal: Admin, body: EvalRequest, include_details: bool = False):
        result = svc.evaluate(principal, body)
        if not include_details:
            result.pop("details", None)
        return result

    @app.get("/v1/eval/runs", tags=["quality"])
    def eval_runs(svc: Svc, principal: Admin):
        return svc.meta.list_eval_runs(principal.tenant_id)

    # ------------------------------------------------------------ tenant key management
    @app.get("/v1/api-keys", tags=["admin"])
    def list_keys(svc: Svc, principal: Admin):
        return svc.meta.list_api_keys(principal.tenant_id)

    @app.post("/v1/api-keys", tags=["admin"], status_code=201)
    def create_key(svc: Svc, principal: Admin, body: ApiKeyIn):
        raw, info = svc.meta.create_api_key(principal.tenant_id, body.user_id, body.groups, body.role, body.name)
        return {"api_key": raw, **info}

    @app.delete("/v1/api-keys/{key_id}", tags=["admin"], status_code=204)
    def revoke_key(svc: Svc, principal: Admin, key_id: str):
        if not svc.meta.revoke_api_key(principal.tenant_id, key_id):
            raise HTTPException(404, "key not found")

    # ------------------------------------------------------------ platform operator
    platform = [Depends(require_platform_admin)]

    @app.post("/v1/admin/tenants", tags=["platform"], status_code=201, dependencies=platform)
    def create_tenant(svc: Svc, body: TenantIn):
        if svc.meta.get_tenant_by_name(body.name):
            raise HTTPException(409, "tenant already exists")
        tenant = svc.meta.create_tenant(body.name)
        raw, info = svc.meta.create_api_key(tenant["id"], "admin", [], "admin", "bootstrap admin key")
        return {"tenant": tenant, "admin_api_key": raw, "key": info}

    @app.get("/v1/admin/tenants", tags=["platform"], dependencies=platform)
    def list_tenants(svc: Svc):
        return svc.meta.list_tenants()

    @app.post("/v1/admin/tenants/{tenant_id}/api-keys", tags=["platform"], status_code=201, dependencies=platform)
    def create_tenant_key(svc: Svc, tenant_id: str, body: ApiKeyIn):
        if not svc.meta.get_tenant(tenant_id):
            raise HTTPException(404, "tenant not found")
        raw, info = svc.meta.create_api_key(tenant_id, body.user_id, body.groups, body.role, body.name)
        return {"api_key": raw, **info}

    return app
