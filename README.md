# Cairn

**Grounded answers from your technical documents.** Like the stone cairns that mark a trail, every answer points back to exactly where it came from.

A dependable, permission-aware **knowledge layer** for enterprise documents: service manuals, technical guides, policies and engineering docs.
Upload documents, and every application, copilot or AI agent gets **cited, access-controlled, measurable** retrieval over REST or MCP.

It isn't another RAG framework. It's the infrastructure you run for a customer: ingestion, structure-preserving indexing, hybrid search, reranking, citations, ACLs, evaluation and quality monitoring, all in one deployable service.

```
 upload ─▶ api ─▶ queue ─▶ worker(s): parse (headings, pages, tables, images, charts) ─▶ structure-aware chunks
                                      │ embed                                              │
                                      ▼                                                    ▼
 REST / MCP / UI ◀── api: dense + BM25 ─ RRF ─▶ rerank ─▶ ACL + tenant filter ◀── vector store
                                                                                      
 ┌─────────── every dependency is a connector (swap by configuration) ───────────┐
 │ metadata DB   Postgres · MySQL · SQL Server · Oracle                          │
 │ vector store  Qdrant · pgvector · OpenSearch                                  │
 │ object store  S3 · MinIO · R2 · GCS · Azure Blob · mounted volume             │
 │ cache         Redis · Valkey · ElastiCache · Azure Cache                      │
 │ queue         Redis Streams · SQS · Azure Service Bus                         │
 │ models        TEI · OpenAI(-compatible) · Azure · Bedrock · Anthropic · …     │
 └───────────────────────────────────────────────────────────────────────────────┘
```

The `api` and `worker` containers are stateless: they hold no database, index or files, only an optional in-process cache. You scale them horizontally and point them at managed services.

## Features

| Area | What you get |
|---|---|
| Ingestion | PDF (font-based headings, `find_tables` → Markdown, figures, repeated header/footer removal), DOCX (styles, tables, images, page breaks), HTML (nav/footer stripped), Markdown and TXT. Re-uploading with the same `external_id` replaces in place; unchanged content is never re-embedded. |
| Chunking | Chunks never cross sections. Tables are split by rows with the header repeated. Each chunk carries `Title > Section > Subsection` context and page range. Passage size presets: `small`, `standard`, `large`. |
| Images & charts | Per-upload choice: ignore images, attach them to results, or **transcribe with AI**. A vision model (OpenAI, Azure, Anthropic, Gemini, Ollama or any OpenAI-compatible server) turns charts, diagrams and photos into searchable text, including data tables for charts, placed where the image appears before chunking. Charts drawn as PDF vector graphics (no embedded image) are detected, rendered with their axis labels and legend, and transcribed too. Logos are recorded as document metadata (`detected_brands`, filterable as `brands`) instead of polluting the text; decorative repeats are filtered. Results are cached per image and model. Hits that contain generated text are labelled `generated_by`. |
| Indexing | Dense and sparse (BM25) indexes in one collection per embedding model, on Qdrant, pgvector (Postgres full-text for the lexical leg) or OpenSearch. Error codes and part numbers such as `E-203`/`E203`/`MX-2210` are tokenized so they match exactly. |
| Ingestion pipeline | The API stores the original in object storage and enqueues a job. `cairn worker` processes consume the queue with retries, a visibility timeout and a dead-letter path, so ingestion survives restarts and scales independently. `cairn requeue --pending` recovers lost jobs. |
| Retrieval | `dense`, `sparse` or `hybrid` (RRF fusion), plus an optional cross-encoder or API reranker. Metadata and document filters. |
| Answers | Grounded generation with `[n]` citations that map to hits, and abstention (`INSUFFICIENT_EVIDENCE`, empty results or low score). Without an LLM, answers are extractive. |
| Citations | Document, page range, section path, chunk id, and image links for figures. |
| Security | Multi-tenant (hard tenant filter in every query). Document ACLs (`*`, `group:x`, `user:y`) are enforced **inside the vector query**. Roles are admin, writer, reader and service. Service keys act **on behalf of** end users (`X-Cairn-User`/`X-Cairn-Groups`). API keys are stored hashed. ACL changes apply instantly without re-indexing. |
| Quality | Eval harness (hit@k, recall@k, MRR, nDCG) comparing configurations, with run history and automatic regression detection (`--fail-on-regression` for CI). Live monitoring covers p50/p95 latency, zero-result rate, abstain rate, user feedback and **content gaps**. |
| Model connectors | Embeddings: Hugging Face TEI, OpenAI and OpenAI-compatible servers (vLLM, LiteLLM, Infinity, LM Studio), Azure OpenAI, AWS Bedrock, Google Gemini, Voyage, Cohere, Ollama. LLM and vision: OpenAI(-compatible), LiteLLM, Azure, Bedrock, Anthropic, Google, Ollama. Rerank: TEI, Cohere and Cohere-compatible (Infinity, LiteLLM, Jina), Voyage, or LLM-based. |
| Interfaces | REST API (OpenAPI at `/docs`), MCP server (stdio or streamable HTTP), a single-page web UI at `/ui`, and a CLI. |

## Quickstart (Docker, no API keys needed)

```powershell
git clone https://github.com/TarunISCO/cairn.git
cd cairn
copy .env.example .env               # optional: set CAIRN_ADMIN_API_KEY, model providers, passwords
docker compose up -d --build --wait  # http://localhost:8010/ui  (OpenAPI: /docs, readiness: /readyz)
docker compose exec -e CAIRN_DATA_DIR=/tmp/cairn api cairn demo
docker compose cp api:/tmp/cairn/demo_keys.json data/demo_keys.json
```

The stack runs these containers:

| Service | Role | Replace in production with |
|---|---|---|
| `api` | REST API, MCP-over-HTTP target and web UI (stateless) | scale horizontally behind a load balancer |
| `worker` | consumes ingestion jobs (stateless) | scale horizontally |
| `migrate` | one-shot schema migration (`cairn migrate`) | a deployment job |
| `postgres` | metadata (tenants, keys, documents, query log, evals) | RDS, Azure Database, Cloud SQL, or MySQL / SQL Server / Oracle |
| `qdrant` | vector index | Qdrant Cloud, pgvector, OpenSearch |
| `minio` | originals and extracted images | S3, Azure Blob, R2, GCS |
| `valkey` | cache and ingestion queue | ElastiCache, Azure Cache, or SQS / Service Bus for the queue |
| `tei-embed`, `tei-rerank` | `bge-small-en-v1.5` embeddings and the `bge-reranker-base` cross-encoder | any embedding or rerank connector |

The CPU reranker needs about 5 GB of RAM (`--max-batch-tokens` bounds it). Set `CAIRN_RERANKER_PROVIDER=none` on small machines.

`cairn demo` generates five fictional documents: an infusion-pump service manual (PDF), a patient-monitor guide (DOCX), a ventilator bulletin (HTML), a clinical quick reference and a confidential recall notice (Markdown). Each has a different ACL. The demo then creates a tenant with six users and runs a 19-query evaluation. Paste a key from `data/demo_keys.json` into the UI to see how results change per user. For example, `nora.nurse` (group clinical) only sees the quick reference, while `quinn.quality` can see the recall notice.

Results on the demo set with the bundled TEI models (k=5):

| config | hit@5 | recall@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| dense | 0.947 | 0.947 | 0.789 | 0.829 |
| sparse | 1.000 | 1.000 | 0.807 | 0.856 |
| hybrid | 1.000 | 1.000 | 0.800 | 0.851 |
| hybrid + rerank | 1.000 | 1.000 | **0.921** | **0.942** |

Provision a customer through the platform admin API (requires `CAIRN_ADMIN_API_KEY`):

```bash
curl -X POST localhost:8010/v1/admin/tenants -H "X-Admin-Key: $CAIRN_ADMIN_API_KEY" \
     -H "Content-Type: application/json" -d '{"name": "acme-medical"}'      # → admin_api_key
```

### Running without Docker

Install the package and point it at your services with `CAIRN_*` variables (see [.env.example](.env.example)):

```powershell
python -m venv .venv
.\.venv\Scripts\pip install -e ".[all]"   # extras: mysql, mssql, oracle, aws, azure, mcp, dev
.\.venv\Scripts\cairn migrate
.\.venv\Scripts\cairn serve               # API + UI on :8010
.\.venv\Scripts\cairn worker              # one or more, on any host
```

`CAIRN_QUEUE_PROVIDER=inline` processes uploads inside the API process and is meant for development only. `cairn worker` refuses to start with it.

## REST API (summary)

Authenticate with `X-API-Key: cairn_…` or `Authorization: Bearer cairn_…`.

| Method | Path | Notes |
|---|---|---|
| POST | `/v1/documents` | multipart `file`, `acl` (`*`, `group:biomed,user:alice` or JSON list), `title`, `external_id`, `metadata` (JSON), `options` (JSON processing options, see below). `?wait=true` indexes synchronously. |
| GET/PATCH/DELETE | `/v1/documents/{id}` | PATCH `{"acl": [...], "metadata": {...}}` takes effect immediately |
| POST | `/v1/documents/{id}/reprocess` | writer: `{"options": {...}}` re-extracts the stored file with new options (merged over the current ones) |
| GET/PUT | `/v1/settings/ingestion` | effective defaults and capabilities (vision, OCR); admins PUT tenant-wide defaults |
| GET | `/v1/documents/{id}/chunks`, `/v1/documents/{id}/images/{ref}`, `/v1/chunks/{id}?window=1` | read and expand context |
| POST | `/v1/search` | `{"query", "top_k", "mode": "hybrid", "rerank": true, "doc_ids", "metadata_filter"}` |
| POST | `/v1/answer` | same body; returns `answer`, `abstained`, `citations`, `hits` |
| POST | `/v1/feedback` | `{"query_id", "rating": 1 \| -1, "chunk_id", "comment"}` |
| GET | `/v1/metrics?days=7` | admin: latency, zero-result and abstain rates, feedback, content gaps, evals |
| POST | `/v1/eval`, GET `/v1/eval/runs` | admin: run or list evaluations |
| GET/POST/DELETE | `/v1/api-keys` | admin: manage tenant keys (roles admin, writer, reader, service) |
| POST/GET | `/v1/admin/tenants`, POST `/v1/admin/tenants/{id}/api-keys` | platform operator (`X-Admin-Key`) |

```bash
curl -s localhost:8010/v1/search -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
     -d '{"query": "pump keeps alarming downstream occlusion but tubing looks fine", "top_k": 3}'
```

### Processing options

Options resolve in this order: system defaults (`CAIRN_INGESTION_DEFAULTS`), then tenant defaults (`PUT /v1/settings/ingestion`), then the per-upload `options` field.

| Option | Values | Default |
|---|---|---|
| `images` | `ignore`, `attach`, `describe` (AI transcription; requires `CAIRN_VISION_PROVIDER`) | `attach` |
| `charts` | `describe` (summary only), `extract_data` (summary plus a Markdown data table) | `extract_data` |
| `ocr` | `auto` (scanned pages only), `force` (also OCR images inside text pages), `off` | `auto` |
| `skip_decorative` | drop tiny images, logos and repeated decorations from the text. Brands shown in logos are still saved on the document | `true` |
| `max_images` | cap on vision calls per document | `50` |
| `chunk_preset` | `small`, `standard`, `large` | `standard` |

```bash
curl -s "localhost:8010/v1/documents?wait=true" -H "X-API-Key: $KEY" \
     -F file=@manual.pdf -F 'options={"images": "describe", "chunk_preset": "small"}'
```

With `images: "describe"`, PDF pages are also scanned for vector-drawn charts and diagrams. Each one is rendered to an image together with its tick labels, axis titles and legend, transcribed, and placed before its caption. The original label text is appended to the transcription, and kept as plain text if transcription fails, so no source text is lost. Ruled tables, bordered text boxes and page backgrounds are not treated as figures.

Organisations identified from logos are listed in the document's `detected_brands` and added to every chunk's metadata as `brands`, so search can be narrowed with `"metadata_filter": {"brands": "Acme Medical"}` (exact match). A user-supplied `brands` metadata key takes precedence.

Re-uploading identical content with the same options is a no-op. Changing options triggers re-processing. CLI: `cairn ingest --tenant t manual.pdf --options '{"images": "describe"}'`.

## MCP access

The MCP server is a thin client of the REST API, so it inherits every permission check. Tools: `search_knowledge`, `answer_question`, `read_context`, `list_documents`, `read_document` and `send_feedback`.

Example Claude Desktop config (`claude_desktop_config.json`); VS Code `mcp.json` uses the same `command`/`args`/`env` under `servers`:

```json
{
  "mcpServers": {
    "cairn": {
      "command": "<path-to-cairn>/.venv/Scripts/cairn",
      "args": ["mcp"],
      "env": {
        "CAIRN_API_URL": "http://localhost:8010",
        "CAIRN_API_KEY": "cairn_… (reader key, or a service key + CAIRN_MCP_USER/CAIRN_MCP_GROUPS)"
      }
    }
  }
}
```

For a shared gateway, use `cairn mcp --transport streamable-http --port 8765`.

## Access-control model

- Each document has an ACL list. `*` means everyone in the tenant, `group:<name>` matches a group of the caller, and `user:<id>` matches a specific user. Bare names are treated as groups.
- A caller's tokens are `*`, `user:<id>` and `group:<g>` for each group. The search filter is `tenant_id == caller.tenant AND acl ∈ tokens`, applied inside the vector-store query (Qdrant, pgvector or OpenSearch) **before** ranking, so restricted text never reaches rerankers or LLMs.
- Tenant `admin` keys bypass ACLs within their tenant. `service` keys are meant for integrations: they must pass `X-Cairn-User` (and optionally `X-Cairn-Groups`) and then act as that reader. This lets a customer's SSO-backed application or copilot enforce its own users' rights.

## Evaluation and monitoring

```powershell
cairn eval --tenant demo-medtech samples/eval/medical_eval.json --fail-on-regression
```

A dataset is `{"dataset_name", "k", "cases": [{"query", "relevant": [{"doc", "page", "contains", "section"}]}]}`. Here `doc` may be an id, external id, filename or title. Every run is stored. A drop of more than 0.05 versus the previous run on the same dataset is reported as a regression, so you can add it to CI when changing chunking, models or providers. In production, `/v1/metrics` surfaces zero-result and abstained queries as **content gaps**: what users ask that the corpus can't answer.

## Configuration

See [.env.example](.env.example) for every variable. The `readyz` endpoint checks each connector (`metadata`, `vector`, `storage`, `cache`, `queue`).

| Dependency | Setting | Built-in connectors |
|---|---|---|
| Metadata DB | `CAIRN_DATABASE_URL` (SQLAlchemy URL) | `postgresql+psycopg`, `mysql+pymysql`, `mssql+pyodbc`, `oracle+oracledb` |
| Vector store | `CAIRN_VECTOR_PROVIDER` | `qdrant`, `pgvector`, `opensearch` |
| Object storage | `CAIRN_STORAGE_PROVIDER` | `s3` (AWS, MinIO, R2, GCS interop), `azure`, `local` (mounted volume or NFS) |
| Cache | `CAIRN_CACHE_PROVIDER` | `redis` (Redis, Valkey, ElastiCache, Azure Cache), `memory` |
| Ingestion queue | `CAIRN_QUEUE_PROVIDER` | `redis` (Streams), `sqs`, `azure-servicebus`, `inline` (dev) |
| Embeddings | `CAIRN_EMBEDDING_PROVIDER` | `tei`, `openai`, `openai-compatible`, `litellm`, `azure`, `bedrock`, `google`, `voyage`, `cohere`, `ollama` |
| Reranker | `CAIRN_RERANKER_PROVIDER` | `tei`, `cohere`, `cohere-compatible`, `voyage`, `llm`, `none` |
| Answer LLM | `CAIRN_LLM_PROVIDER` | `openai`, `openai-compatible`, `litellm`, `azure`, `bedrock`, `anthropic`, `google`, `ollama`, `none` (extractive) |
| Vision | `CAIRN_VISION_PROVIDER` | same as the answer LLM; enables image and chart transcription |

Each model connector also accepts `*_MODEL`, `*_BASE_URL` and `*_API_KEY`. Vectors are stored in one collection per embedding model, so switching models never mixes vectors; re-ingest to migrate. Other useful settings: `CAIRN_INGESTION_DEFAULTS` (JSON processing options), `CAIRN_ANSWER_MIN_SCORE`, `CAIRN_CHUNK_MAX_WORDS`, `CAIRN_WORKER_CONCURRENCY` and `CAIRN_QUEUE_MAX_ATTEMPTS`.

### Adding a connector

Any package can add a backend without changing Cairn by declaring an entry point in the matching group (`cairn.metadata`, `cairn.vector`, `cairn.storage`, `cairn.cache`, `cairn.queue`, `cairn.embeddings`, `cairn.llm`, `cairn.reranker` or `cairn.vision`):

```toml
[project.entry-points."cairn.vector"]
milvus = "cairn_milvus:MilvusStore"   # factory (settings, **kwargs) -> connector
```

Then set `CAIRN_VECTOR_PROVIDER=milvus`. The interfaces live in `src/cairn/connectors` and `src/cairn/providers`, and `tests/test_connectors.py` is the conformance suite to run against a new backend.

## Development

Tests run against real infrastructure in separate containers, reached through the same connectors as production:

```powershell
.\.venv\Scripts\pip install -e ".[all]"
docker compose -f docker-compose.test.yml up -d --wait                  # core: Postgres+pgvector, Qdrant, MinIO, Valkey, mock models
docker compose -f docker-compose.test.yml --profile full up -d --wait   # optional: MySQL, OpenSearch, Azurite, ElasticMQ, Service Bus, TEI, LiteLLM
.\.venv\Scripts\python -m pytest -q
docker compose -f docker-compose.test.yml --profile full down -v
```

The suite stops early if a core service is unreachable. Tests for `full`-profile services are skipped when those containers aren't running. Each test gets its own database, collection prefix, bucket prefix and cache namespace. Service URLs can be overridden with `CAIRN_TEST_*` variables, for example to run the suite against a staging cluster.

Layout: `src/cairn/connectors` (metadata, vector, storage, cache and queue connectors and the plugin registry), `providers` (embedding, LLM, rerank and vision connectors), `ingestion` (parsers, chunker), `service.py` (orchestration and ACLs), `api` (FastAPI and UI), `mcp_server.py`, `evaluation.py` and `cli.py`.

## Current limitations and roadmap

- Scanned PDFs: there is no bundled OCR. Pages without a text layer produce a warning; Tesseract via PyMuPDF is used only if installed.
- AI transcription covers embedded images and vector-drawn PDF charts. Vector detection is heuristic: very dense technical drawings spanning most of a page are skipped. PPTX, XLSX/CSV and a Docling layout backend are next on the roadmap.
- Background ingestion runs on a durable queue (Redis Streams, SQS or Service Bus) with separate `cairn worker` processes. Per-tenant fair scheduling and priority lanes are not implemented yet.
- Schema migrations are created idempotently by `cairn migrate`. Versioned migrations (Alembic) are planned before the first schema change after release.
- Identity comes from API keys plus on-behalf-of headers. Next steps are OIDC/SAML group sync and SharePoint/Confluence/Drive connectors with ACL mirroring.
- Usage metering for billing (documents, pages, queries per tenant) can be derived from `documents` and `query_log`.

## Licence

Cairn is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE). If you run a modified version as a network service, you must offer its users the corresponding source code.
