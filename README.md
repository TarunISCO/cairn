# Cairn

**Grounded answers from your technical documents.** Like the stone cairns that mark a trail, every answer Cairn gives points back to exactly where it came from.

[![CI](https://github.com/TarunISCO/cairn/actions/workflows/ci.yml/badge.svg)](https://github.com/TarunISCO/cairn/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/license-AGPL--3.0-blue.svg)](LICENSE)

Cairn is a self-hostable **knowledge retrieval platform** for organisations whose knowledge lives in documents: service manuals, technical guides, engineering specifications, SOPs, policies and training material. It turns those documents into a permission-aware, cited and measurable knowledge layer. Applications, internal copilots and AI agents use it over REST or the Model Context Protocol (MCP), and people use it through the web UI.

It isn't another RAG framework to assemble. It's the infrastructure a team runs: ingestion, structure-preserving indexing, hybrid search, reranking, grounded answers, access control, evaluation and quality monitoring, delivered as one stateless service that plugs into the databases, storage and model providers you already use.

---

## Contents

- [Why Cairn](#why-cairn)
- [Who it's for](#who-its-for)
- [Capabilities](#capabilities)
- [How it works](#how-it-works)
- [Quickstart](#quickstart)
- [Deploying to production](#deploying-to-production)
- [Using Cairn](#using-cairn): [Web UI](#web-ui), [REST API](#rest-api), [MCP](#mcp-for-ai-assistants-and-agents), [CLI](#cli)
- [Document processing](#document-processing)
- [Security and access control](#security-and-access-control)
- [Quality: evaluation and monitoring](#quality-evaluation-and-monitoring)
- [Operations](#operations)
- [Configuration reference](#configuration-reference)
- [Development](#development)
- [Roadmap and known limitations](#roadmap-and-known-limitations)
- [Licence](#licence)

---

## Why Cairn

Keyword search fails on technical documents. Users ask "the pump keeps alarming downstream occlusion but the tubing looks fine" while the manual says "error E-203: occlusion sensor fault". Generic RAG prototypes fail differently: they lose tables and figures, mix up sections, ignore who's allowed to see what, and give no way to tell whether retrieval is getting better or worse.

Cairn is built for the details that decide whether a knowledge system is trusted:

| Problem | What Cairn does |
|---|---|
| Answers that can't be checked | Every hit and every generated sentence cites document, page range, section path and chunk. Answers abstain when the evidence is weak. |
| Lost structure | Headings, page numbers, tables (kept as Markdown with headers repeated) and figures are preserved; chunks never cross sections. |
| Diagrams and charts are invisible to search | Optional AI transcription turns images, charts and vector-drawn PDF figures into searchable text, including the underlying data tables. |
| Part numbers and error codes | Hybrid search pairs semantic vectors with BM25 and a tokenizer that matches `E-203`, `E203` and `MX-2210` exactly. |
| Confidential documents | Per-document ACLs are enforced inside the vector query, so restricted text never reaches a reranker, an LLM or a response. |
| "Is it working?" | Built-in evaluation (hit@k, recall, MRR, nDCG) with regression detection, plus live metrics and content-gap reports from real queries. |
| Lock-in to one cloud or model vendor | Every dependency is a connector: swap Postgres for SQL Server, Qdrant for OpenSearch or OpenAI for a self-hosted model by configuration. |

## Who it's for

- **Medical equipment, industrial and engineering companies:** service engineers, field technicians and support teams finding procedures, error codes and specifications across thousands of pages.
- **Enterprise software providers:** product documentation and knowledge-base retrieval for support copilots and in-product assistants.
- **Platform and AI teams:** one governed retrieval layer for many internal copilots and agents, instead of a new pipeline per project.
- **Service providers:** run Cairn as a multi-tenant knowledge platform for several customers, with tenant isolation, per-tenant keys and usage data.

## Capabilities

| Area | What you get |
|---|---|
| **Ingestion** | PDF (font-based heading detection, tables to Markdown, figures, removal of repeated headers and footers, OCR for scanned pages when Tesseract is available), DOCX (styles, tables, images, page breaks), HTML (navigation and footers stripped), Markdown and plain text. Re-uploading with the same `external_id` replaces in place; unchanged content is never re-embedded. |
| **Images and charts** | Per upload: ignore images, attach them to results, or **transcribe them with AI**. Charts become a summary plus a data table, and diagrams and photos become descriptions, inserted where the image appears. Logos are recorded as brand metadata instead of polluting the text. |
| **Chunking** | Structure-aware: chunks stay within one section, tables split by rows with the header repeated, and every chunk carries its `Title > Section > Subsection` context and page range. Presets: `small`, `standard`, `large`. |
| **Retrieval** | `dense`, `sparse` (BM25) or `hybrid` (reciprocal-rank fusion), an optional cross-encoder reranker, document and metadata filters, and neighbouring-chunk context expansion. |
| **Answers** | Grounded generation with `[n]` citations mapped to hits, and abstention (`INSUFFICIENT_EVIDENCE`, no results or a score threshold). Extractive answers when no LLM is configured. |
| **Security** | Multi-tenant isolation, per-document ACLs (`*`, `group:x`, `user:y`) applied inside the vector query, roles (admin, writer, reader, service), on-behalf-of access for integrations, and hashed API keys. ACL changes take effect immediately, without re-indexing. |
| **Quality** | Evaluation harness comparing retrieval configurations, run history with regression detection (usable as a CI gate), live latency and zero-result and abstain rates, user feedback, and content-gap reports. |
| **Interfaces** | REST API (OpenAPI at `/docs`), MCP server (stdio or streamable HTTP), web UI, CLI. |
| **Connectors** | Metadata: PostgreSQL, MySQL, SQL Server, Oracle. Vectors: Qdrant, pgvector, OpenSearch. Files: S3, MinIO, R2, GCS, Azure Blob, mounted volumes. Queue: Redis Streams, SQS, Azure Service Bus. Models: TEI, OpenAI and OpenAI-compatible servers (vLLM, LiteLLM, Infinity, LM Studio), Azure OpenAI, AWS Bedrock, Anthropic, Google Gemini, Voyage, Cohere, Ollama. Plus a plugin API for your own. |

## How it works

```
 upload ─▶ api ─▶ object storage + queue ─▶ worker(s): parse (headings, pages, tables, images, charts)
                                                       ─▶ structure-aware chunks ─▶ embed ─▶ vector store
 REST / MCP / UI ─▶ api: dense + BM25 ─▶ RRF fusion ─▶ rerank ─▶ cited hits / grounded answer
                         └── tenant + ACL filter applied inside the vector-store query ──┘

 ┌─────────── every dependency is a connector, chosen by configuration ───────────┐
 │ metadata DB   PostgreSQL · MySQL · SQL Server · Oracle                         │
 │ vector store  Qdrant · pgvector · OpenSearch                                   │
 │ object store  S3 · MinIO · R2 · GCS · Azure Blob · mounted volume              │
 │ cache         Redis · Valkey · ElastiCache · Azure Cache                       │
 │ queue         Redis Streams · SQS · Azure Service Bus                          │
 │ models        TEI · OpenAI(-compatible) · Azure · Bedrock · Anthropic · …      │
 └────────────────────────────────────────────────────────────────────────────────┘
```

1. **Upload.** The API checks permissions, stores the original in object storage, records the document as `pending` and puts a job on the queue. It responds at once, or waits with `?wait=true`.
2. **Process.** A worker parses the file, optionally transcribes figures, chunks it by structure, embeds the chunks and writes them with their ACL and metadata to the vector store. The document becomes `ready`, or `failed` with a reason. Retries, a visibility timeout and dead-lettering make this safe across crashes.
3. **Retrieve.** A query is embedded and run as dense and BM25 searches restricted to the caller's tenant and ACL tokens, fused with RRF, optionally reranked, and returned with citations. `/v1/answer` passes only those permitted passages to the LLM.
4. **Measure.** Every query is logged with latency, scores and abstention; feedback and evaluation runs are stored alongside, and `/v1/metrics` reports on them.

The `api` and `worker` containers are stateless and scale horizontally. Everything persistent lives in the services behind the connectors.

## Quickstart

Requirements: Docker with Compose v2 and about 8 GB of free RAM (the CPU reranker uses about 5 GB). No API keys needed.

```bash
git clone https://github.com/TarunISCO/cairn.git
cd cairn
cp .env.example .env                  # optional: passwords, CAIRN_ADMIN_API_KEY, model providers
docker compose up -d --build --wait   # first start downloads two small models
```

Open **http://localhost:8010/ui** (OpenAPI docs at `/docs`, readiness at `/readyz`).

Load the demo tenant: five fictional medical-equipment documents, six users with different permissions, and a 19-question evaluation.

```bash
docker compose exec -e CAIRN_DATA_DIR=/tmp/cairn api cairn demo
docker compose cp api:/tmp/cairn/demo_keys.json data/demo_keys.json
```

Paste a key from `data/demo_keys.json` into the UI and try a question such as *"pump keeps alarming downstream occlusion but tubing looks fine"*. Switch keys to see permissions at work: `nora.nurse` (group `clinical`) only sees the clinical quick reference, while `quinn.quality` can also see the confidential recall notice.

Demo-set results with the bundled models (`bge-small-en-v1.5` embeddings, `bge-reranker-base` cross-encoder, k=5):

| Configuration | hit@5 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| dense | 0.947 | 0.947 | 0.789 | 0.829 |
| sparse (BM25) | 1.000 | 1.000 | 0.807 | 0.856 |
| hybrid | 1.000 | 1.000 | 0.800 | 0.851 |
| hybrid + rerank | 1.000 | 1.000 | **0.921** | **0.942** |

On a machine with little memory, set `CAIRN_RERANKER_PROVIDER=none` in `.env` and remove the `tei-rerank` service from `docker-compose.yml`.

## Deploying to production

**→ The full guide, with per-connector setup, cloud recipes (AWS, Azure, GCP, on-premises), sizing and troubleshooting, is in [docs/SETUP.md](docs/SETUP.md).**

The reference [docker-compose.yml](docker-compose.yml) runs this topology:

| Service | Role | Replace in production with |
|---|---|---|
| `api` | REST API, web UI, MCP-over-HTTP target (stateless) | 2+ replicas behind a load balancer |
| `worker` | ingestion workers (stateless) | 1+ replicas, autoscaled on queue depth |
| `migrate` | one-shot schema migration | a deployment job run before each release |
| `postgres` | metadata | RDS / Aurora, Azure Database, Cloud SQL, or MySQL, SQL Server, Oracle |
| `qdrant` | vector index | Qdrant Cloud, pgvector, Amazon OpenSearch Service |
| `minio` | originals and extracted images | S3, Azure Blob, R2, GCS |
| `valkey` | cache and job queue | ElastiCache, Azure Cache, Memorystore; or SQS or Service Bus for the queue |
| `tei-embed`, `tei-rerank` | embedding and reranking models | any model connector: hosted APIs or GPU inference servers |

Checklist for a production deployment:

- [ ] Managed, backed-up metadata database and vector store; object storage with versioning and encryption.
- [ ] A durable queue (`redis` with persistence, `sqs` or `azure-servicebus`) and at least one `cairn worker`.
- [ ] Secrets (`CAIRN_ADMIN_API_KEY`, database and provider credentials) injected from a secret store.
- [ ] TLS termination in front of the API.
- [ ] `/livez` as the liveness probe and `/readyz` as the readiness probe.
- [ ] `cairn migrate` run before rolling out a new version.
- [ ] An evaluation dataset for your corpus, run with `--fail-on-regression` whenever models, chunking or providers change.

## Using Cairn

### Web UI

Served at `/ui`; sign in with an API key.

- **Search & Ask:** hybrid search or grounded answers with numbered citations. Expand a hit to see its neighbouring passages, open figures, and rate results.
- **Documents:** upload with title, ACL, metadata and processing options (image handling, OCR, chunk size); watch processing status; browse the library and chunks; edit ACLs and metadata; reprocess or delete. Only documents the key can access are listed.
- **Quality** (admins): retrieval health from live traffic (latency, zero-result and abstain rates, feedback, content gaps) and benchmark runs comparing retrieval configurations.

### REST API

Authenticate with `X-API-Key: cairn_…` or `Authorization: Bearer cairn_…`. The full OpenAPI schema is at `/docs`.

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/documents` | Upload (multipart): `file`, `acl` (`*`, `group:biomed,user:alice` or a JSON list), `title`, `external_id`, `metadata` (JSON), `options` (JSON processing options). `?wait=true` processes synchronously. |
| GET | `/v1/documents`, `/v1/documents/{id}` | List or read documents |
| PATCH | `/v1/documents/{id}` | `{"acl": [...], "metadata": {...}, "title": "..."}`, effective immediately |
| DELETE | `/v1/documents/{id}` | Delete the document, its chunks and stored files |
| POST | `/v1/documents/{id}/reprocess` | Re-extract the stored original with new options |
| GET | `/v1/documents/{id}/chunks`, `/v1/documents/{id}/images/{ref}`, `/v1/chunks/{id}?window=1` | Read chunks, images and surrounding context |
| POST | `/v1/search` | `{"query", "top_k", "mode": "hybrid", "rerank": true, "doc_ids", "metadata_filter"}` |
| POST | `/v1/answer` | Same body; returns `answer`, `abstained`, `citations`, `hits` |
| POST | `/v1/feedback` | `{"query_id", "rating": 1 \| -1, "chunk_id", "comment"}` |
| GET/PUT | `/v1/settings/ingestion` | Effective processing defaults and capabilities; admins set tenant defaults |
| GET | `/v1/metrics?days=7` | Admin: latency, zero-result and abstain rates, feedback, content gaps |
| POST/GET | `/v1/eval`, `/v1/eval/runs` | Admin: run or list evaluations |
| GET/POST/DELETE | `/v1/api-keys` | Admin: manage tenant keys |
| POST/GET | `/v1/admin/tenants`, `/v1/admin/tenants/{id}/api-keys` | Platform operator (`X-Admin-Key`) |
| GET | `/livez`, `/readyz`, `/v1/me` | Liveness, per-connector readiness, caller identity |

```bash
curl -s localhost:8010/v1/answer -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"query": "pump keeps alarming downstream occlusion but tubing looks fine", "top_k": 5}'
```

### MCP for AI assistants and agents

The MCP server is a thin client of the REST API, so it inherits every permission check. Tools: `search_knowledge`, `answer_question`, `read_context`, `list_documents`, `read_document` and `send_feedback`.

Claude Desktop (`claude_desktop_config.json`); VS Code's `mcp.json` uses the same `command`/`args`/`env` under `servers`:

```json
{
  "mcpServers": {
    "cairn": {
      "command": "cairn",
      "args": ["mcp"],
      "env": {
        "CAIRN_API_URL": "http://localhost:8010",
        "CAIRN_API_KEY": "cairn_… (a reader key, or a service key plus CAIRN_MCP_USER / CAIRN_MCP_GROUPS)"
      }
    }
  }
}
```

For a shared gateway used by many assistants: `cairn mcp --transport streamable-http --host 0.0.0.0 --port 8765`.

### CLI

| Command | Purpose |
|---|---|
| `cairn serve [--host --port]` | Run the API and UI (default port 8010) |
| `cairn worker [--concurrency N]` | Consume ingestion jobs |
| `cairn migrate` | Create or upgrade the metadata schema |
| `cairn requeue [--pending]` | Re-queue documents whose job was lost |
| `cairn tenant-create NAME` | Create a tenant and print its admin key |
| `cairn key-create --tenant T --user U [--groups g1,g2] [--role reader]` | Create an API key |
| `cairn ingest --tenant T [--acl ...] [--options JSON] [--external-id-from-name] PATHS…` | Bulk-ingest files or folders |
| `cairn eval --tenant T DATASET.json [--k 5] [--fail-on-regression]` | Run an evaluation |
| `cairn mcp [--transport stdio\|streamable-http]` | Run the MCP server |
| `cairn demo` | Create the demo tenant, documents, keys and evaluation |

## Document processing

**Formats:** PDF (text and scanned), DOCX, HTML, Markdown, plain text.

Processing options resolve in this order: system defaults (`CAIRN_INGESTION_DEFAULTS`), then tenant defaults (`PUT /v1/settings/ingestion`), then the per-upload `options` field.

| Option | Values | Default |
|---|---|---|
| `images` | `ignore`, `attach`, `describe` (AI transcription; needs a vision provider) | `attach` |
| `charts` | `describe` (summary only), `extract_data` (summary plus a Markdown data table) | `extract_data` |
| `ocr` | `auto` (pages without a text layer), `force` (every page), `off` | `auto` |
| `skip_decorative` | drop tiny images, logos and repeated decorations from the text; brands from logos are still saved | `true` |
| `max_images` | cap on vision calls per document | `50` |
| `chunk_preset` | `small`, `standard`, `large` | `standard` |

```bash
curl -s "localhost:8010/v1/documents?wait=true" -H "X-API-Key: $KEY" \
     -F file=@manual.pdf -F acl=group:biomed -F 'options={"images": "describe", "chunk_preset": "small"}'
```

With `images: "describe"`, PDF pages are also scanned for **vector-drawn charts and diagrams**. Each is rendered together with its tick labels, axis titles and legend, transcribed, and placed before its caption. The original label text is kept, so no source text is lost even if transcription fails. Organisations identified from logos are listed in the document's `detected_brands` and added to each chunk's metadata as `brands`, so searches can be narrowed with `"metadata_filter": {"brands": "Acme Medical"}`. Hits containing generated text are labelled `generated_by`, so applications can tell transcribed content from source text.

Re-uploading identical content with the same options does nothing; changing options triggers reprocessing.

## Security and access control

- **Tenants** are isolated by a mandatory filter on every query and write. A key can never reach another tenant's data.
- **Document ACLs:** each document has a list of `*` (everyone in the tenant), `group:<name>` or `user:<id>` entries. A caller's access tokens are `*`, `user:<id>` and `group:<g>` for each of their groups. The filter `tenant = caller.tenant AND acl ∈ tokens` is applied **inside the vector-store query** (Qdrant, pgvector or OpenSearch), before ranking, so restricted text never reaches rerankers, LLMs or responses.
- **Roles:** `admin` (keys, settings, metrics; sees all documents in the tenant), `writer` (manage documents), `reader` (search and answer), `service` (integrations).
- **On-behalf-of access:** a `service` key passes `X-Cairn-User` and optionally `X-Cairn-Groups`, and then acts as that end user with reader rights. A customer's SSO-backed application or copilot can thus enforce its own users' permissions without creating a key per user.
- **Keys** are random 256-bit tokens, stored as SHA-256 hashes and shown once. Tenant admins revoke them; revocation is immediate.
- **Platform operations** (`/v1/admin/*`) use a separate operator key (`CAIRN_ADMIN_API_KEY`) and are disabled when it isn't set.
- **Data location:** originals, text and vectors stay in the databases and buckets you choose. With self-hosted models (TEI, vLLM, Ollama), no content leaves your network.

See [docs/ENTERPRISE_READINESS.md](docs/ENTERPRISE_READINESS.md) for the security and compliance roadmap (SSO/OIDC, audit log, rate limits, encryption, PII handling).

## Quality: evaluation and monitoring

```bash
cairn eval --tenant acme-medical datasets/service-manual-eval.json --fail-on-regression
```

A dataset is `{"dataset_name", "k", "cases": [{"query", "relevant": [{"doc", "page", "contains", "section"}]}]}`, where `doc` may be an id, external id, filename or title. Each run compares `dense`, `sparse`, `hybrid` and `hybrid+rerank` on hit@k, recall@k, MRR, nDCG and latency. Runs are stored, and a drop of more than 0.05 against the previous run of the same dataset is flagged as a regression. `--fail-on-regression` exits with code 2, so the run can gate CI when chunking, models or providers change.

In production, `/v1/metrics` and the **Quality** page report p50 and p95 latency, the zero-result rate, the abstain rate and user feedback. Queries that returned nothing or abstained are listed as **content gaps**: what users ask that the documents can't answer.

## Operations

- **Health:** `/livez` (process up) and `/readyz` (metadata, vector store, storage, cache and queue all answer; `503` with the failing connector otherwise).
- **Scaling:** add API replicas for query load and workers for ingestion load. Neither keeps local state.
- **Resilience:** queue jobs are retried with backoff and dead-lettered after `CAIRN_QUEUE_MAX_ATTEMPTS`. Jobs held by a crashed worker are redelivered after the visibility timeout. `cairn requeue` recovers documents whose job was lost.
- **Backups:** back up the metadata database, the vector store and the object storage bucket with their native tools. Because originals are kept, the vector index can also be rebuilt by reprocessing documents.
- **Upgrades:** run `cairn migrate`, then roll out the API and workers.
- **Changing models:** vectors are stored per embedding model, so a new model starts a fresh index without mixing vectors. Reprocess documents to migrate.

## Configuration reference

All settings are `CAIRN_*` environment variables. [.env.example](.env.example) lists them all, and [docs/SETUP.md](docs/SETUP.md) explains each connector.

| Dependency | Selector | Built-in options |
|---|---|---|
| Metadata DB | `CAIRN_DATABASE_URL` | `postgresql+psycopg`, `mysql+pymysql`, `mssql+pyodbc`, `oracle+oracledb` |
| Vector store | `CAIRN_VECTOR_PROVIDER` | `qdrant`, `pgvector`, `opensearch` |
| Object storage | `CAIRN_STORAGE_PROVIDER` | `s3` (AWS, MinIO, R2, GCS), `azure`, `local` |
| Cache | `CAIRN_CACHE_PROVIDER` | `redis` (Redis, Valkey, ElastiCache, Azure Cache), `memory` |
| Queue | `CAIRN_QUEUE_PROVIDER` | `redis`, `sqs`, `azure-servicebus`, `inline` (development) |
| Embeddings | `CAIRN_EMBEDDING_PROVIDER` | `tei`, `openai`, `openai-compatible`, `litellm`, `azure`, `bedrock`, `google`, `voyage`, `cohere`, `ollama` |
| Reranker | `CAIRN_RERANKER_PROVIDER` | `tei`, `cohere`, `cohere-compatible`, `voyage`, `llm`, `none` |
| Answer LLM | `CAIRN_LLM_PROVIDER` | `openai`, `openai-compatible`, `litellm`, `azure`, `bedrock`, `anthropic`, `google`, `ollama`, `none` |
| Vision | `CAIRN_VISION_PROVIDER` | same as the answer LLM |

Other frequently used settings: `CAIRN_ADMIN_API_KEY`, `CAIRN_INGESTION_DEFAULTS`, `CAIRN_ANSWER_MIN_SCORE`, `CAIRN_CHUNK_MAX_WORDS`, `CAIRN_CANDIDATE_K`, `CAIRN_WORKER_CONCURRENCY`, `CAIRN_MAX_UPLOAD_MB`.

New backends can be added as separate packages through entry points (`cairn.vector`, `cairn.queue`, `cairn.llm` and so on); see [docs/SETUP.md §17](docs/SETUP.md#17-writing-your-own-connector).

## Development

Tests run against real infrastructure in separate containers, reached through the same connectors as production:

```bash
python -m venv .venv && . .venv/bin/activate        # Windows: .\.venv\Scripts\activate
pip install -e ".[all]"
docker compose -f docker-compose.test.yml up -d --wait                  # core: Postgres+pgvector, Qdrant, MinIO, Valkey, mock models
docker compose -f docker-compose.test.yml --profile full up -d --wait   # optional: MySQL, SQL Server, OpenSearch, Azurite, ElasticMQ, Service Bus, TEI, LiteLLM
python -m pytest -q
ruff check src tests --select F,E9
docker compose -f docker-compose.test.yml --profile full down -v
```

- The suite stops early if a core service is unreachable; tests for `full`-profile services are skipped when those containers aren't running.
- Each test gets its own database, collection prefix, bucket prefix and cache namespace.
- Service URLs can be overridden with `CAIRN_TEST_*` variables (`CAIRN_TEST_POSTGRES_URL`, `CAIRN_TEST_QDRANT_URL`, `CAIRN_TEST_S3_ENDPOINT`, `CAIRN_TEST_REDIS_URL`, …) to run the suite against other infrastructure.
- CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs lint, the integration suite on Python 3.11–3.13 against the core profile, and an image build smoke test.

Project layout:

```
src/cairn/
  api/            FastAPI app and the web UI (static/index.html)
  connectors/     metadata, vector (qdrant, pgvector, opensearch), storage, cache, queue, plugin registry
  providers/      embedding, LLM, rerank and vision connectors
  ingestion/      PDF, DOCX, HTML and text parsers, figure transcription, structure-aware chunker
  service.py      orchestration: ingestion jobs, retrieval, answers, ACLs
  evaluation.py   evaluation harness
  mcp_server.py   MCP server
  cli.py          command line
tests/            connector conformance, backend matrix and API tests; tests/infra holds test-only services
docs/             SETUP.md (deployment and connectors), ENTERPRISE_READINESS.md (review and roadmap)
```

## Roadmap and known limitations

Tracked in [GitHub issues](https://github.com/TarunISCO/cairn/issues) and [docs/ENTERPRISE_READINESS.md](docs/ENTERPRISE_READINESS.md). The main open items:

- **Formats:** PPTX, XLSX/CSV, email, and an optional layout-model backend (Docling) for complex PDFs. Scanned PDFs need Tesseract in the worker image for OCR.
- **Identity:** OIDC/SAML single sign-on, SCIM group sync, scoped and expiring keys. Identity today comes from API keys plus on-behalf-of headers.
- **Source connectors:** SharePoint, Confluence, Google Drive and S3 sync with ACL mirroring.
- **Governance:** audit log, rate limits and quotas, retention policies, PII redaction.
- **Operations:** OpenTelemetry tracing and Prometheus metrics, a Helm chart and Terraform modules, versioned (Alembic) migrations.
- **Connectors:** SQL Server and Oracle work but aren't yet in CI; OpenSearch uses basic auth (no AWS SigV4); there are no Pub/Sub or Kafka queue connectors.

## Licence

Cairn is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE). If you run a modified version as a network service, you must offer its users the corresponding source code.
