# Cairn — Enterprise Readiness Review

An independent review of what Cairn needs to become a dependable enterprise
knowledge-retrieval platform. It covers the product from every angle: end users,
security, identity, scalability, performance, retrieval quality, ingestion,
operations, deployment, testing and commercial readiness.

Severity legend:

| Tag | Meaning |
| --- | --- |
| **Blocker** | Prevents a production enterprise deployment or a security review sign-off |
| **Important** | Expected by enterprise buyers; needed within the first contracts |
| **Nice-to-have** | Differentiator or polish |

Each section is tracked as a GitHub issue labelled `enterprise-readiness`.

---

## What is already strong

- ACLs are enforced **inside the vector query** (tenant + group filter), not after retrieval, so
  unauthorised chunks never leave the index.
- Every answer carries **citations** (document, page, section, chunk) and the answer endpoint can abstain.
- Hybrid retrieval (dense + BM25 sparse) with optional reranking and an evaluation harness
  (hit rate, MRR, nDCG, latency).
- Layered ingestion options (tenant default → per-upload override) including AI transcription of
  images, raster charts and vector-drawn charts, with a persistent vision cache.
- Provider abstraction for embeddings, LLMs, rerankers and vision models.
- MCP server so agents can use the knowledge layer directly.

---

## Live findings (measured against a running instance)

| Finding | Evidence | Severity |
| --- | --- | --- |
| Concurrency collapse | 20 concurrent searches: slowest 3.3 s vs 241 ms single — global locks around SQLite and embedded Qdrant serialise requests | Blocker |
| Non-English tokenisation broken | `prüfen` → `pr` + `fen`; Korean / Japanese text produces **zero** sparse tokens | Blocker for non-English customers |
| No rate limiting / brute-force protection | 60 consecutive invalid keys all answered 401 with no throttling | Blocker |
| `limit` ignored on document listing | `GET /v1/documents?limit=1` returned every document | Important |
| No security headers | No CSP, HSTS, X-Frame-Options, X-Content-Type-Options, Referrer-Policy | Important |
| Stuck jobs never recovered | Documents in `processing` at shutdown stay there forever | Blocker |

---

## 1. Identity and access

| Gap | Severity | Recommendation |
| --- | --- | --- |
| API keys are the only authentication method — no SSO (OIDC/SAML) | Blocker | OIDC login for the UI, JWT bearer validation for the API (Entra ID, Okta, Google, Keycloak) |
| No directory sync — groups are frozen on the key at creation | Blocker | SCIM 2.0 provisioning; resolve groups from token claims at request time |
| No key expiry, rotation or scopes | Important | `expires_at`, scoped keys (`read`, `write`, `admin`), rotation endpoint, last-used reporting |
| Service keys can impersonate any user via headers | Important | Restrict on-behalf-of to keys with an explicit `impersonate` scope; log every impersonation |
| Any writer can set any ACL on any document | Important | Document ownership + ACL-admin role; reject ACL groups the caller is not a member of |
| Single static platform-admin key from an env var | Important | Admin users via SSO with roles; break-glass key stored in a secret manager |
| No user / key / group management UI | Important | Admin console screens |

## 2. Security and compliance

| Gap | Severity | Recommendation |
| --- | --- | --- |
| No rate limiting or quotas (per key, per tenant, per IP) | Blocker | Token-bucket limiter backed by the cache connector (Redis); 429 + `Retry-After` |
| No audit log for admin, ACL and document actions | Blocker | Append-only audit table / stream, exportable to SIEM |
| Raw query text and user ids stored with no retention or redaction | Important | Configurable retention, PII redaction, per-tenant opt-out |
| No malware scanning; parsers run in-process (malicious PDF, zip bomb) | Important | ClamAV / cloud AV hook; parse in a sandboxed worker with memory/time limits |
| No encryption at rest for originals | Important | Object storage with SSE / customer-managed keys (KMS, Key Vault) |
| Uploads read fully into memory | Important | Stream to object storage; enforce size limit while streaming |
| Provider error text returned to clients | Important | Generic client message, detailed server log with request id |
| No CORS / CSP / security headers | Important | Middleware with configurable allowed origins and a strict CSP |
| API key stored in browser `localStorage` | Important | SSO session cookie (HttpOnly, SameSite) for the UI |
| No GDPR tooling (export, erasure, tenant offboarding) | Important | Tenant export + hard-delete workflow across DB, vectors, storage, cache |
| No SOC 2 / ISO 27001 evidence (SBOM, vuln scanning, change control) | Important | SBOM, pip-audit, container scanning, signed images in CI |

## 3. Scalability and architecture

| Gap | Severity | Recommendation |
| --- | --- | --- |
| SQLite with a process-wide lock is the metadata store in every mode | Blocker | **Connector:** SQLAlchemy-based metadata store (Postgres, MySQL, SQL Server, Oracle by URL) |
| Embedded Qdrant (serialised) is the default vector store | Blocker | **Connector:** vector store interface — Qdrant server/cloud, pgvector, OpenSearch/Elasticsearch |
| Original files and images on local disk | Blocker | **Connector:** object storage — S3-compatible, Azure Blob, GCS (S3 interop), mounted volume |
| Ingestion runs in FastAPI `BackgroundTasks` — no queue, retries, priority or concurrency control | Blocker | **Connector:** job queue — Redis Streams, AWS SQS, Azure Service Bus; separate `cairn worker` processes |
| Models (fastembed) run inside the API process | Important | **Connector:** model servers — TEI / Infinity / any OpenAI-compatible server, Bedrock, LiteLLM |
| Vision cache is a local directory | Important | **Connector:** cache — Redis/Valkey, in-memory fallback |
| No horizontal scaling story; app is stateful | Blocker | Stateless API + workers once every dependency is behind a connector |
| One collection per embedding model; switching models needs manual re-ingest | Important | Re-embed migration job with blue/green collection switch |
| `list_documents` has no pagination and filters ACLs in Python | Important | Server-side pagination and ACL filtering in SQL |
| Metrics computed from the metadata DB on each request | Nice-to-have | Pre-aggregated counters / Prometheus |

## 4. Performance and optimisation

| Gap | Severity | Recommendation |
| --- | --- | --- |
| `authenticate` writes `last_used_at` on every request | Important | Debounce (write at most once per minute) or async |
| No query-embedding cache | Nice-to-have | Cache embeddings for repeated queries |
| BM25 uses a fixed `AVGDL=150` and crc32 hashing (collisions) | Important | Corpus statistics per collection; wider hash or vocabulary |
| Single uvicorn worker in the image | Important | Multiple workers / gunicorn, sized from CPU |
| No load or performance tests | Important | k6 / Locust scenarios with SLO thresholds in CI |

## 5. Retrieval quality and features

| Gap | Severity | Recommendation |
| --- | --- | --- |
| English-only stopwords, stemming and default embedding model | Blocker for EU/APAC | Unicode-aware tokeniser, language detection, multilingual embedding models |
| No source connectors (SharePoint, Confluence, Google Drive, S3, email) or incremental sync | Important | Source-connector framework with delta sync and ACL mapping |
| No document versioning, history or rollback | Important | Version table; search the latest by default |
| No query rewriting, synonyms or acronym expansion | Important | Per-tenant glossary + LLM query rewriting |
| No conversational follow-ups or chat history | Important | Conversation endpoint with condensed follow-up queries |
| Metadata filters are exact-match only; no facets or date ranges | Important | Range, `in`, prefix filters and facet counts |
| Fusion weights fixed; no per-tenant tuning | Nice-to-have | Tunable weights and evaluation-driven tuning |
| No answer streaming | Important | Server-sent events for `/v1/answer` |
| Abstention only applies when reranking is on | Nice-to-have | Calibrated thresholds for every mode |
| No collections or workspaces inside a tenant | Important | Collection entity with its own ACL defaults |
| No document expiry or retention | Nice-to-have | `expires_at` and retention policies |
| Evaluation needs hand-made datasets; no LLM-judged faithfulness | Important | Synthetic question generation and LLM-as-judge metrics |
| User feedback collected but unused | Nice-to-have | Feed into evaluation sets and tuning |

## 6. Ingestion coverage

| Gap | Severity | Recommendation |
| --- | --- | --- |
| No PPTX, XLSX or CSV | Important | Planned phases 4–5 |
| No layout model for complex PDFs (multi-column, nested tables) | Important | Docling extractor (planned phase 6) |
| No email (EML/MSG) or image-file ingestion | Nice-to-have | Extractors + OCR / vision |
| Vision transcription only tested with a stub model | Important | Validate with a real VLM (e.g. Qwen2.5-VL, GPT-4o) and record quality benchmarks |

## 7. Operations and observability

| Gap | Severity | Recommendation |
| --- | --- | --- |
| No structured JSON logging or request ids | Blocker | JSON logs with request / tenant / trace ids |
| No OpenTelemetry tracing | Important | OTel spans around ingest, embed, search, rerank, LLM |
| No Prometheus metrics endpoint | Important | `/metrics` with latency histograms, queue depth, error rates |
| `/healthz` does not check dependencies; no readiness/liveness split | Blocker | `/livez` and `/readyz` that probe every connector |
| No backup / restore or disaster-recovery plan | Blocker | Documented backup of DB, vector store and object storage; restore drills |
| No admin console for platform operators | Important | Tenants, usage, jobs, failures, re-runs |

## 8. Commercial readiness

| Gap | Severity | Recommendation |
| --- | --- | --- |
| No usage metering (documents, pages, vision calls, queries, storage) | Blocker for the revenue model | Usage events per tenant, exportable to billing (Stripe, invoicing) |
| No plans, limits or quotas per tenant | Important | Plan entity enforcing document / page / query limits |
| No SLA reporting | Important | Uptime and latency reports per tenant |
| No data-residency options | Important | Region-pinned deployments; connectors make this a configuration choice |

## 9. Deployment and CI/CD

| Gap | Severity | Recommendation |
| --- | --- | --- |
| `qdrant:latest`, unpinned images, no Qdrant API key | Important | Pinned images and secrets on every service |
| No Helm chart or Kubernetes manifests; no infrastructure as code | Important | Helm chart (api, worker, optional infra), Terraform examples |
| CI runs only unit tests — no lint, types, security scan, coverage or integration tests | Important | ruff, mypy, pip-audit, CodeQL, container scan, compose-backed integration tests |
| No release pipeline or image publishing | Important | Tagged releases publishing signed images to GHCR |
| No dependency lockfile | Important | `uv lock` / pip-tools |

## 10. User experience

| Gap | Severity | Recommendation |
| --- | --- | --- |
| Login by pasting an API key | Blocker | SSO login |
| No document viewer with highlighted citations | Important | In-app PDF viewer jumping to the cited page and region |
| No bulk / folder upload or upload progress | Important | Multi-file drag-and-drop with per-file progress |
| No search filters, facets, saved searches or history | Important | Filter panel and history |
| No chat-style answer experience | Important | Conversation view with streaming answers |
| No settings screen for tenant defaults | Important | Planned phase 7 |
| No i18n, accessibility audit, dark mode or mobile testing | Nice-to-have | WCAG 2.1 AA audit, i18n framework, theme toggle |
| No onboarding | Nice-to-have | Guided first-run flow with sample documents |

## 11. Testing

| Gap | Severity | Recommendation |
| --- | --- | --- |
| Tests run against in-memory fakes only | Important | Integration tests against real infrastructure in containers |
| Live end-to-end checks live outside the repo | Important | Move into `tests/e2e` and run in CI against the compose stack |
| No UI end-to-end tests | Nice-to-have | Playwright suite |
| No security tests | Important | Authz matrix tests, OWASP ZAP baseline scan |

---

## Roadmap

**Stage 1 — Production foundation (blockers)**
1. Connector architecture for every dependency: metadata DB, vector store, object storage, cache,
   job queue, embeddings, reranker, LLM, vision. No database inside the app container.
2. Queue + worker processes with retries and stuck-job recovery.
3. Rate limiting, audit log, security headers, request ids and JSON logs, `/livez` + `/readyz`.
4. Multilingual tokenisation.

**Stage 2 — Enterprise identity and compliance**
1. OIDC SSO, JWT validation, SCIM, scoped and expiring keys.
2. Retention, redaction, GDPR export / erasure, malware scanning, encryption with customer keys.
3. Usage metering and plan quotas.

**Stage 3 — Product depth**
1. PPTX / XLSX / CSV ingestion and the Docling extractor.
2. Source connectors (SharePoint, Confluence, Drive, S3) with incremental sync.
3. Streaming conversational answers, filters and facets, document viewer, settings screen.

**Stage 4 — Scale and operations**
1. Helm chart, Terraform examples, release pipeline with signed images.
2. OpenTelemetry, Prometheus, admin console, SLA reports.
3. Load tests, UI end-to-end tests, security scanning in CI.
