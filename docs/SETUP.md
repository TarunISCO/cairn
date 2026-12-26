# Cairn setup and connector guide

This guide explains how to deploy Cairn and connect it to each piece of infrastructure it depends on. For a product overview, see the [README](../README.md).

- [1. How Cairn is deployed](#1-how-cairn-is-deployed)
- [2. How configuration works](#2-how-configuration-works)
- [3. Reference recipes](#3-reference-recipes)
- [4. Metadata database](#4-metadata-database)
- [5. Vector store](#5-vector-store)
- [6. Object storage](#6-object-storage)
- [7. Cache](#7-cache)
- [8. Ingestion queue and workers](#8-ingestion-queue-and-workers)
- [9. Embedding models](#9-embedding-models)
- [10. Rerankers](#10-rerankers)
- [11. Answer-generation LLMs](#11-answer-generation-llms)
- [12. Vision models (image and chart transcription)](#12-vision-models-image-and-chart-transcription)
- [13. Tenants, keys and first use](#13-tenants-keys-and-first-use)
- [14. Verifying a deployment](#14-verifying-a-deployment)
- [15. Sizing and scaling](#15-sizing-and-scaling)
- [16. Troubleshooting](#16-troubleshooting)
- [17. Writing your own connector](#17-writing-your-own-connector)

---

## 1. How Cairn is deployed

Cairn ships as one stateless container image that runs in three roles:

| Role | Command | Purpose | Replicas |
|---|---|---|---|
| API | `cairn serve --host 0.0.0.0 --port 8000` (image default) | REST API, web UI, uploads, search, answers | 1–N behind a load balancer |
| Worker | `cairn worker` | Parses, chunks, embeds and indexes uploaded documents | 1–N, scale with ingestion volume |
| Migrate | `cairn migrate` | Creates or upgrades the metadata schema | one-shot job before each release |

The containers keep no database, index or files. Every piece of state lives in a service that Cairn reaches through a **connector**:

```
                 ┌──────────────┐  enqueue   ┌────────────┐  consume  ┌──────────────┐
  clients ─────▶ │  cairn serve │ ─────────▶ │   queue    │ ────────▶ │ cairn worker │
  (UI/REST/MCP)  └──────┬───────┘            └────────────┘           └──────┬───────┘
                        │        metadata DB · vector store · object storage │
                        └──────────────── cache · model endpoints ───────────┘
```

| Dependency | Holds | Connectors |
|---|---|---|
| Metadata database | tenants, hashed API keys, documents, query log, feedback, eval runs | PostgreSQL, MySQL/MariaDB, SQL Server, Oracle |
| Vector store | chunk text, dense vectors and lexical index | Qdrant, pgvector, OpenSearch |
| Object storage | original files and extracted images | S3 and S3-compatible stores, Azure Blob, mounted volume |
| Cache | vision transcription results | Redis-compatible, in-process memory |
| Queue | ingestion jobs | Redis Streams, Amazon SQS, Azure Service Bus, inline (dev) |
| Models | embeddings, reranking, answers, image transcription | TEI, OpenAI and compatible servers, LiteLLM, Azure OpenAI, Bedrock, Anthropic, Google, Voyage, Cohere, Ollama |

### Install options

**Container image (recommended).** `docker build -t cairn .` produces an image with the default connectors plus the `mysql`, `aws`, `azure` and `mcp` extras. It runs as uid 1000 and listens on port 8000. Connectors that need system libraries or extra packages are added in a derived image:

```dockerfile
FROM cairn:latest
USER root
# SQL Server: Microsoft ODBC Driver 18 must be installed first (see Microsoft's Debian instructions), then:
RUN pip install "pyodbc>=5.0"
# Oracle (thin mode, no client libraries needed):
RUN pip install "oracledb>=2.0"
# Azure Blob with managed identity:
RUN pip install azure-identity
USER cairn
```

**Python package.** Python 3.11 or later:

```bash
pip install -e ".[all]"     # or pick extras: mysql, mssql, oracle, aws, azure, mcp, dev
```

| Extra | Adds | Needed for |
|---|---|---|
| (base) | SQLAlchemy, psycopg, qdrant-client, redis, httpx | Postgres, Qdrant, pgvector, OpenSearch, Redis, every HTTP model connector |
| `mysql` | PyMySQL | MySQL / MariaDB metadata |
| `mssql` | pyodbc | SQL Server metadata (also needs the system ODBC driver) |
| `oracle` | python-oracledb | Oracle metadata |
| `aws` | boto3 | S3, SQS, Bedrock |
| `azure` | azure-storage-blob, azure-servicebus | Azure Blob, Service Bus |
| `mcp` | MCP SDK | `cairn mcp` |
| `dev` | pytest, ruff | development |

---

## 2. How configuration works

- Every setting is an environment variable with the `CAIRN_` prefix (`database_url` → `CAIRN_DATABASE_URL`). The complete annotated list is in [.env.example](../.env.example).
- Settings come from the process environment first, then a `.env` file in the working directory.
- Provider credentials also accept their standard names: `OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GOOGLE_API_KEY`/`GEMINI_API_KEY`, `VOYAGE_API_KEY`, `COHERE_API_KEY`, `OLLAMA_BASE_URL`, `AWS_REGION`/`AWS_DEFAULT_REGION`.
- AWS and Azure connectors fall back to their SDKs' standard credential chains (instance roles, IRSA, workload identity, managed identity) when keys are not set. Prefer these to static keys.
- The API and every worker must have **the same** connector settings. Use one shared ConfigMap, secret or `env_file`.
- Keep secrets in your platform's secret store (Kubernetes Secrets, AWS Secrets Manager, Azure Key Vault) and inject them as environment variables. Never bake them into the image.

> **docker-compose.yml note.** The reference compose file sets the connection URLs for its bundled services directly, and those take precedence over `.env`. In that stack, `.env` is used for passwords, `CAIRN_ADMIN_API_KEY`, model providers and credentials. To use external infrastructure, delete the bundled service and its variables from the compose file, or run the image with your own environment.

### Settings shared by all connectors

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_ADMIN_API_KEY` | unset (platform API disabled) | Operator key for `/v1/admin/*` tenant provisioning |
| `CAIRN_HTTP_TIMEOUT_S` | `60` | Timeout for model and OpenSearch HTTP calls |
| `CAIRN_MAX_UPLOAD_MB` | `100` | Upload size limit |
| `CAIRN_DATA_DIR` | `./data` | Working directory for CLI demo files; the default root for `local` storage |

---

## 3. Reference recipes

Each recipe is a complete environment for the API and worker containers. Replace the placeholders.

### Self-hosted, all open source (on-premises or air-gapped)

The same topology as [docker-compose.yml](../docker-compose.yml): PostgreSQL, Qdrant, MinIO, Valkey and Text Embeddings Inference. Add vLLM or Ollama for answers.

```bash
CAIRN_DATABASE_URL=postgresql+psycopg://cairn:<pw>@pg.internal:5432/cairn
CAIRN_VECTOR_PROVIDER=qdrant
CAIRN_QDRANT_URL=https://qdrant.internal:6333
CAIRN_QDRANT_API_KEY=<key>
CAIRN_STORAGE_PROVIDER=s3
CAIRN_S3_ENDPOINT_URL=https://minio.internal:9000
CAIRN_S3_BUCKET=cairn
CAIRN_S3_REGION=us-east-1
CAIRN_S3_ACCESS_KEY_ID=<access-key>
CAIRN_S3_SECRET_ACCESS_KEY=<secret>
CAIRN_CACHE_PROVIDER=redis
CAIRN_QUEUE_PROVIDER=redis
CAIRN_REDIS_URL=redis://:<pw>@valkey.internal:6379/0
CAIRN_EMBEDDING_PROVIDER=tei
CAIRN_EMBEDDING_BASE_URL=http://tei-embed.internal
CAIRN_RERANKER_PROVIDER=tei
CAIRN_RERANKER_BASE_URL=http://tei-rerank.internal
CAIRN_LLM_PROVIDER=openai-compatible          # vLLM
CAIRN_LLM_BASE_URL=http://vllm.internal:8000/v1
CAIRN_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct
CAIRN_VISION_PROVIDER=ollama
CAIRN_OLLAMA_BASE_URL=http://ollama.internal:11434
CAIRN_VISION_MODEL=qwen2.5vl
```

### Fewest moving parts: PostgreSQL and Redis only

pgvector holds the vectors in the same database as the metadata. The vectors can also go to a separate database through `CAIRN_PGVECTOR_URL`.

```bash
CAIRN_DATABASE_URL=postgresql+psycopg://cairn:<pw>@pg:5432/cairn
CAIRN_VECTOR_PROVIDER=pgvector
CAIRN_STORAGE_PROVIDER=local
CAIRN_STORAGE_PATH=/mnt/cairn-files           # a shared volume (NFS/EFS/Azure Files) mounted into the API and every worker
CAIRN_CACHE_PROVIDER=redis
CAIRN_QUEUE_PROVIDER=redis
CAIRN_REDIS_URL=redis://redis:6379/0
CAIRN_EMBEDDING_PROVIDER=openai
CAIRN_OPENAI_API_KEY=<key>
CAIRN_RERANKER_PROVIDER=none
```

### AWS

RDS or Aurora PostgreSQL, Amazon OpenSearch Service, S3, ElastiCache, SQS and Bedrock. Give the task or pod an IAM role (ECS task role or EKS IRSA) instead of keys.

```bash
CAIRN_DATABASE_URL=postgresql+psycopg://cairn:<pw>@<rds-endpoint>:5432/cairn?sslmode=require
CAIRN_VECTOR_PROVIDER=opensearch
CAIRN_OPENSEARCH_URL=https://<domain-endpoint>
CAIRN_OPENSEARCH_USERNAME=<master-user>       # fine-grained access control, internal user database
CAIRN_OPENSEARCH_PASSWORD=<pw>
CAIRN_OPENSEARCH_REPLICAS=1
CAIRN_STORAGE_PROVIDER=s3
CAIRN_S3_BUCKET=<bucket>
CAIRN_AWS_REGION=eu-west-1
CAIRN_CACHE_PROVIDER=redis
CAIRN_REDIS_URL=rediss://<elasticache-endpoint>:6379/0
CAIRN_QUEUE_PROVIDER=sqs
CAIRN_SQS_QUEUE_URL=https://sqs.eu-west-1.amazonaws.com/<acct>/cairn-ingest
CAIRN_SQS_DEAD_LETTER_QUEUE_URL=https://sqs.eu-west-1.amazonaws.com/<acct>/cairn-ingest-dead
CAIRN_EMBEDDING_PROVIDER=bedrock              # amazon.titan-embed-text-v2:0
CAIRN_RERANKER_PROVIDER=cohere                # or tei on ECS/EKS
CAIRN_COHERE_API_KEY=<key>
CAIRN_LLM_PROVIDER=bedrock
CAIRN_VISION_PROVIDER=bedrock
```

### Azure

Azure Database for PostgreSQL (with pgvector), Blob Storage, Azure Cache for Redis, Service Bus and Azure OpenAI.

```bash
CAIRN_DATABASE_URL=postgresql+psycopg://cairn:<pw>@<server>.postgres.database.azure.com:5432/cairn?sslmode=require
CAIRN_VECTOR_PROVIDER=pgvector                # allow-list the VECTOR extension on the server first (§5)
CAIRN_STORAGE_PROVIDER=azure
CAIRN_AZURE_STORAGE_ACCOUNT_URL=https://<account>.blob.core.windows.net   # managed identity; needs azure-identity (§1)
CAIRN_AZURE_STORAGE_CONTAINER=cairn
CAIRN_CACHE_PROVIDER=redis
CAIRN_REDIS_URL=rediss://:<access-key>@<name>.redis.cache.windows.net:6380/0
CAIRN_QUEUE_PROVIDER=azure-servicebus
CAIRN_AZURE_SERVICEBUS_CONNECTION_STRING=Endpoint=sb://<ns>.servicebus.windows.net/;SharedAccessKeyName=...;SharedAccessKey=...
CAIRN_AZURE_SERVICEBUS_QUEUE=cairn-ingest
CAIRN_AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
CAIRN_AZURE_OPENAI_API_KEY=<key>
CAIRN_EMBEDDING_PROVIDER=azure
CAIRN_AZURE_OPENAI_EMBEDDING_DEPLOYMENT=<embedding-deployment>
CAIRN_LLM_PROVIDER=azure
CAIRN_AZURE_OPENAI_CHAT_DEPLOYMENT=<chat-deployment>
CAIRN_VISION_PROVIDER=azure                   # uses the chat deployment unless CAIRN_VISION_MODEL is set
CAIRN_RERANKER_PROVIDER=llm                   # or tei / cohere
```

### Google Cloud

Cloud SQL for PostgreSQL (with pgvector), Cloud Storage through its S3-compatible XML API, Memorystore and Gemini.

```bash
CAIRN_DATABASE_URL=postgresql+psycopg://cairn:<pw>@<cloud-sql-ip>:5432/cairn
CAIRN_VECTOR_PROVIDER=pgvector
CAIRN_STORAGE_PROVIDER=s3
CAIRN_S3_ENDPOINT_URL=https://storage.googleapis.com
CAIRN_S3_BUCKET=<bucket>
CAIRN_S3_REGION=auto
CAIRN_S3_ACCESS_KEY_ID=<HMAC access id>       # Cloud Storage → Settings → Interoperability
CAIRN_S3_SECRET_ACCESS_KEY=<HMAC secret>
CAIRN_CACHE_PROVIDER=redis
CAIRN_QUEUE_PROVIDER=redis
CAIRN_REDIS_URL=redis://<memorystore-ip>:6379/0
CAIRN_EMBEDDING_PROVIDER=google               # gemini-embedding-001 (Gemini API key, not Vertex AI)
CAIRN_LLM_PROVIDER=google
CAIRN_VISION_PROVIDER=google
CAIRN_GOOGLE_API_KEY=<key>
```

There is no Pub/Sub queue connector yet, so use Redis Streams on Memorystore, or write one (§17).

---

## 4. Metadata database

Stores tenants, hashed API keys, document records, the query log, feedback and evaluation runs. The built-in connector uses SQLAlchemy, so the database is chosen by the URL.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_DATABASE_URL` | `postgresql+psycopg://cairn:cairn@localhost:5432/cairn` | SQLAlchemy URL |
| `CAIRN_DB_POOL_SIZE` | `10` | Connections per process |
| `CAIRN_DB_MAX_OVERFLOW` | `20` | Extra burst connections per process |
| `CAIRN_DB_ECHO` | `false` | Log SQL (debugging only) |

| Database | URL format | Extra | Status |
|---|---|---|---|
| PostgreSQL 13+ (RDS, Aurora, Azure, Cloud SQL, AlloyDB, Neon, Supabase) | `postgresql+psycopg://user:pw@host:5432/db?sslmode=require` | base | tested |
| MySQL 8 / MariaDB | `mysql+pymysql://user:pw@host:3306/db?charset=utf8mb4` | `mysql` | tested |
| SQL Server / Azure SQL | `mssql+pyodbc://user:pw@host:1433/db?driver=ODBC+Driver+18+for+SQL+Server&Encrypt=yes` | `mssql` + ODBC driver | supported, not yet in CI |
| Oracle | `oracle+oracledb://user:pw@host:1521/?service_name=ORCL` | `oracle` | supported, not yet in CI |

**Setup**

1. Create an empty database and a user that owns it, or has `CREATE`, `ALTER`, `SELECT`, `INSERT`, `UPDATE` and `DELETE` on it. For example, on PostgreSQL:
   ```sql
   CREATE USER cairn WITH PASSWORD '<pw>';
   CREATE DATABASE cairn OWNER cairn;
   ```
2. Run `cairn migrate` once per release, as a Kubernetes Job, ECS one-off task or the compose `migrate` service. It is idempotent and records the version in a `schema_version` table.
3. The API and workers also check the schema at startup and create missing tables, so a first start without `migrate` works too. In production, run `migrate` first so upgrades are explicit.

**Notes**

- Size the server's connection limit for `(pool_size + max_overflow) × (API replicas + workers)`. With the defaults that's 30 connections per process; lower the pool settings or put PgBouncer in front when running many replicas.
- Special characters in passwords must be URL-encoded (`@` → `%40`, `/` → `%2F`).
- Back up this database with your normal tooling. It is the system of record for keys, ACLs and document status.

---

## 5. Vector store

Holds each chunk's text, payload, dense vector and lexical index. Every store keeps **one multi-tenant index per embedding model** named `<prefix>_<provider>_<model>_<dim>`, for example `cairn_tei_baai_bge_small_en_v1_5_384`. Tenant and ACL filters are applied **inside** the backend query, so unauthorised text never leaves the store.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_VECTOR_PROVIDER` | `qdrant` | `qdrant`, `pgvector`, `opensearch` |
| `CAIRN_COLLECTION_PREFIX` | `cairn` | Prefix for collection, table or index names, so several deployments can share one cluster |
| `CAIRN_CANDIDATE_K` | `40` | Candidates fetched per leg before fusion and reranking |

| | Qdrant | pgvector | OpenSearch |
|---|---|---|---|
| Dense search | HNSW, cosine | HNSW cosine (up to 2,000 dims; exact scan above) | `knn_vector`, Lucene HNSW, cosine |
| Lexical search | Cairn BM25 sparse vectors with IDF | Postgres full-text (`tsvector`, `ts_rank_cd`) | native BM25 |
| Hybrid fusion | server-side RRF | RRF in Cairn | RRF in Cairn |
| Best when | dedicated vector service, high volume | you already run Postgres and want one less system | you already run OpenSearch/Elasticsearch-style search |

### Qdrant (self-hosted or Qdrant Cloud)

```bash
CAIRN_VECTOR_PROVIDER=qdrant
CAIRN_QDRANT_URL=https://<cluster>.cloud.qdrant.io:6333     # or http://qdrant:6333
CAIRN_QDRANT_API_KEY=<key>
```

- Version 1.11 or later (tenant-keyed payload index, IDF sparse vectors). Cairn creates the collection and payload indexes on first use. `tenant_id` is indexed as Qdrant's tenant key.
- Use HTTPS when an API key is set. Over plain HTTP the client logs an "insecure connection" warning, which is expected on a private network.
- For production, run Qdrant with replication (Qdrant Cloud, or a cluster with `replication_factor ≥ 2`) and snapshots.

### pgvector (PostgreSQL)

```bash
CAIRN_VECTOR_PROVIDER=pgvector
CAIRN_PGVECTOR_URL=postgresql+psycopg://...   # optional; defaults to CAIRN_DATABASE_URL
CAIRN_PGVECTOR_TEXT_CONFIG=simple             # Postgres text-search configuration for the lexical leg
```

- Requires the `vector` extension, version 0.8 or later recommended. Cairn runs `CREATE EXTENSION IF NOT EXISTS vector` when it's missing, which needs a privileged role. On managed services, enable it once as an admin instead:
  - **Azure Database for PostgreSQL:** add `VECTOR` to the `azure.extensions` server parameter, then `CREATE EXTENSION vector;`.
  - **RDS / Aurora, Cloud SQL, AlloyDB:** `CREATE EXTENSION vector;` as the master or `cloudsqlsuperuser` user.
- Cairn creates one table per embedding model with GIN indexes on the ACL, full-text and metadata columns, plus an HNSW index.
- `simple` tokenises any language without stemming. Use `english`, `german` and so on for stemming in a single-language corpus. Changing it requires re-ingesting.
- Pointing `CAIRN_PGVECTOR_URL` at a separate database or server isolates vector load from metadata traffic.

### OpenSearch (self-hosted or Amazon OpenSearch Service)

```bash
CAIRN_VECTOR_PROVIDER=opensearch
CAIRN_OPENSEARCH_URL=https://opensearch:9200
CAIRN_OPENSEARCH_USERNAME=<user>
CAIRN_OPENSEARCH_PASSWORD=<pw>
CAIRN_OPENSEARCH_VERIFY_CERTS=true
CAIRN_OPENSEARCH_SHARDS=1
CAIRN_OPENSEARCH_REPLICAS=1
```

- OpenSearch 2.x with the k-NN plugin, which is included in the standard distribution and the AWS service.
- Authentication is HTTP basic auth. On Amazon OpenSearch Service, enable fine-grained access control with the internal user database. IAM SigV4 request signing is not supported yet.
- Shard and replica counts apply when the index is created. Change them later with the OpenSearch APIs.
- Elasticsearch isn't a supported target: the `knn_vector` mapping is OpenSearch-specific.

### Changing embedding models or vector stores

Indexes are per embedding model, so switching `CAIRN_EMBEDDING_PROVIDER`/`MODEL` creates a new empty index and never mixes vectors. Re-ingest documents afterwards with `POST /v1/documents/{id}/reprocess` or `cairn ingest`. The same applies when moving between vector stores. Originals stay in object storage, so reprocessing does not need the source files.

---

## 6. Object storage

Holds uploaded originals and extracted images under `<prefix><tenant>/<doc>/source.<ext>` and `<prefix><tenant>/<doc>/images/<ref>`. Reprocessing and image citations read from here.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_STORAGE_PROVIDER` | `local` | `s3` (aliases `minio`, `r2`, `gcs`), `azure`, `local` |
| `CAIRN_STORAGE_PREFIX` | empty | Key prefix, so several deployments can share a bucket |

### S3 and S3-compatible stores

```bash
CAIRN_STORAGE_PROVIDER=s3
CAIRN_S3_BUCKET=cairn
CAIRN_S3_REGION=eu-west-1
CAIRN_S3_ENDPOINT_URL=                     # empty for AWS; set for compatible stores
CAIRN_S3_ACCESS_KEY_ID=                    # empty = AWS credential chain (instance role / IRSA)
CAIRN_S3_SECRET_ACCESS_KEY=
CAIRN_S3_CREATE_BUCKET=false               # true = create the bucket if missing (dev)
```

| Store | `CAIRN_S3_ENDPOINT_URL` | `CAIRN_S3_REGION` | Credentials |
|---|---|---|---|
| AWS S3 | unset | bucket region | IAM role or access keys |
| MinIO | `http(s)://minio:9000` | `us-east-1` | MinIO access key and secret |
| Cloudflare R2 | `https://<account-id>.r2.cloudflarestorage.com` | `auto` | R2 API token (S3 keys) |
| Google Cloud Storage | `https://storage.googleapis.com` | `auto` | HMAC keys (Interoperability) |
| Ceph RGW, Wasabi, others | the provider's S3 endpoint | as documented | S3 keys |

With a custom endpoint Cairn uses path-style addressing. Minimum IAM policy on the bucket:

```json
{"Effect": "Allow",
 "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket"],
 "Resource": ["arn:aws:s3:::<bucket>", "arn:aws:s3:::<bucket>/*"]}
```

Add `s3:CreateBucket` only if `CAIRN_S3_CREATE_BUCKET=true`. Enable bucket versioning and server-side encryption (SSE-S3 or SSE-KMS) on the bucket; Cairn needs no changes for either.

### Azure Blob Storage / ADLS Gen2

```bash
CAIRN_STORAGE_PROVIDER=azure
CAIRN_AZURE_STORAGE_CONTAINER=cairn
# either a connection string ...
CAIRN_AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net
# ... or the account URL with managed identity / workload identity (needs `pip install azure-identity`)
CAIRN_AZURE_STORAGE_ACCOUNT_URL=https://<account>.blob.core.windows.net
CAIRN_AZURE_STORAGE_CREATE_CONTAINER=false
```

With managed identity, grant the identity the **Storage Blob Data Contributor** role on the container or account.

### Local or mounted volume

```bash
CAIRN_STORAGE_PROVIDER=local
CAIRN_STORAGE_PATH=/mnt/cairn-files          # default <CAIRN_DATA_DIR>/files
```

Use this for an NFS, EFS, Azure Files or SMB share. The API and **every worker** must mount the same path read-write, because workers read the originals the API stored. A container-local directory only works for a single-container development setup.

---

## 7. Cache

Caches vision-model transcriptions per image and model, so re-processing a document doesn't pay for the same images twice. The TTL is set by `CAIRN_VISION_CACHE_TTL_S` (default 90 days).

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_CACHE_PROVIDER` | `memory` | `redis` (alias `valkey`), `memory` |
| `CAIRN_REDIS_URL` | `redis://localhost:6379/0` | Shared with the Redis queue |
| `CAIRN_CACHE_PREFIX` | `cairn:` | Key prefix, so several deployments can share one Redis |

| Service | URL |
|---|---|
| Redis / Valkey | `redis://[:password@]host:6379/0` |
| TLS (ElastiCache in-transit encryption, Upstash, …) | `rediss://[:password@]host:6379/0` |
| Azure Cache for Redis | `rediss://:<access-key>@<name>.redis.cache.windows.net:6380/0` |
| Redis ACL user | `redis://user:password@host:6379/0` |

`memory` keeps a per-process cache that is lost on restart and not shared between workers. Use it only when vision transcription is off or for development.

---

## 8. Ingestion queue and workers

An upload is stored in object storage, recorded as `pending`, and a job is put on the queue. Workers move it through `processing` to `ready` or `failed`. Brokers deliver at least once and processing is idempotent, so a redelivered job never duplicates content.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_QUEUE_PROVIDER` | `inline` | `redis`, `sqs`, `azure-servicebus`, `inline` |
| `CAIRN_QUEUE_NAME` | `cairn-ingest` | Queue or stream name |
| `CAIRN_QUEUE_MAX_ATTEMPTS` | `3` | Deliveries before a job is dead-lettered and the document marked `failed` |
| `CAIRN_QUEUE_VISIBILITY_TIMEOUT_S` | `900` | A job not acknowledged in this window is redelivered. Set it above your slowest document, since vision transcription of a large PDF can take minutes |
| `CAIRN_WORKER_CONCURRENCY` | `2` | Consumer threads per `cairn worker` process (`--concurrency` overrides) |
| `CAIRN_JOB_STALE_AFTER_S` | `1800` | `cairn requeue` re-queues documents stuck in `processing` longer than this |

### Redis Streams (Redis, Valkey, ElastiCache, Azure Cache, Memorystore)

```bash
CAIRN_QUEUE_PROVIDER=redis
CAIRN_REDIS_URL=redis://valkey:6379/0
```

- Stream `<cache_prefix>queue:<queue_name>` (by default `cairn:queue:cairn-ingest`), consumer group `cairn-workers`, and dead-letter stream `…:dead`. All are created automatically.
- Jobs held by a crashed worker are reclaimed after the visibility timeout.
- Enable persistence (AOF, or an ElastiCache/Azure tier with persistence) so queued jobs survive a Redis restart. The reference compose file runs Valkey with `--appendonly yes`.
- Do not use an eviction policy other than `noeviction` on the instance that holds the queue.

### Amazon SQS (or ElasticMQ / LocalStack)

```bash
CAIRN_QUEUE_PROVIDER=sqs
CAIRN_AWS_REGION=eu-west-1
CAIRN_SQS_QUEUE_URL=https://sqs.<region>.amazonaws.com/<acct>/cairn-ingest
CAIRN_SQS_DEAD_LETTER_QUEUE_URL=https://sqs.<region>.amazonaws.com/<acct>/cairn-ingest-dead
CAIRN_AWS_ENDPOINT_URL=                      # only for emulators, e.g. http://elasticmq:9324
```

- If `CAIRN_SQS_QUEUE_URL` is unset, Cairn looks up or creates the queues `<queue_name>` and `<queue_name>-dead` (needs `sqs:CreateQueue`).
- If you set the queue URL, also set the dead-letter URL. Without one, jobs that exhaust their attempts are dropped (the document is still marked `failed` and can be reprocessed).
- Cairn manages retries and dead-lettering itself. Don't attach an SQS redrive policy with a lower `maxReceiveCount` than `CAIRN_QUEUE_MAX_ATTEMPTS`.
- IAM actions: `sqs:SendMessage`, `sqs:ReceiveMessage`, `sqs:DeleteMessage`, `sqs:ChangeMessageVisibility`, `sqs:GetQueueAttributes`, `sqs:GetQueueUrl`.
- Standard queues are fine. FIFO queues are not supported.

### Azure Service Bus

```bash
CAIRN_QUEUE_PROVIDER=azure-servicebus
CAIRN_AZURE_SERVICEBUS_CONNECTION_STRING=Endpoint=sb://<ns>.servicebus.windows.net/;SharedAccessKeyName=<rule>;SharedAccessKey=<key>
CAIRN_AZURE_SERVICEBUS_QUEUE=cairn-ingest    # defaults to CAIRN_QUEUE_NAME
```

- Create the queue first (portal, Bicep or Terraform). The SAS rule needs **Send** and **Listen**.
- Set the queue's **Max delivery count** above `CAIRN_QUEUE_MAX_ATTEMPTS` (for example 10), so Cairn decides when to dead-letter. Failed jobs go to the queue's built-in dead-letter sub-queue.
- Message locks are renewed automatically for up to `CAIRN_QUEUE_VISIBILITY_TIMEOUT_S`.
- Basic, Standard and Premium tiers all work.

### Inline (development only)

`inline` runs jobs in a thread pool inside the API process. Jobs are lost on restart; interrupted documents are re-queued when the API starts. `cairn worker` refuses to start with this provider.

### Running workers

```bash
cairn worker                    # uses CAIRN_WORKER_CONCURRENCY threads
cairn worker --concurrency 4
cairn requeue                   # re-queue documents stuck in "processing" past CAIRN_JOB_STALE_AFTER_S
cairn requeue --pending         # also re-queue every "pending" document (for example after a queue was purged)
```

Workers stop cleanly on SIGTERM or SIGINT. Scale them on queue depth (KEDA has scalers for Redis Streams, SQS and Service Bus). Workers need the most memory, since parsing large PDFs and rendering figures happens there; start with 1 GB per worker process at concurrency 2.

---

## 9. Embedding models

| Variable | Meaning |
|---|---|
| `CAIRN_EMBEDDING_PROVIDER` | see table (default `tei`) |
| `CAIRN_EMBEDDING_MODEL` | model or deployment name (provider default if unset) |
| `CAIRN_EMBEDDING_BASE_URL` | server URL for `tei` and OpenAI-compatible providers |
| `CAIRN_EMBEDDING_API_KEY` | overrides the provider's standard key |
| `CAIRN_EMBEDDING_DIM` | requested output dimension (OpenAI, Google, Voyage, Cohere, Bedrock Titan) |
| `CAIRN_EMBEDDING_BATCH_SIZE` | texts per request (default 32; automatically capped to the TEI server's limit) |

| Provider | Default model | Required settings |
|---|---|---|
| `tei` (Hugging Face Text Embeddings Inference; also HF Inference Endpoints and SageMaker TEI) | reported by the server | `CAIRN_EMBEDDING_BASE_URL` |
| `openai` | `text-embedding-3-small` | `OPENAI_API_KEY` |
| `openai-compatible` (aliases `vllm`, `infinity`, `litellm`, `lmstudio`) | none | `CAIRN_EMBEDDING_BASE_URL` (ending in `/v1`), `CAIRN_EMBEDDING_MODEL` |
| `azure` | the deployment | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `CAIRN_AZURE_OPENAI_EMBEDDING_DEPLOYMENT` |
| `bedrock` | `amazon.titan-embed-text-v2:0` (Cohere Embed models also work) | AWS credentials, `CAIRN_BEDROCK_REGION` or `CAIRN_AWS_REGION`, `aws` extra |
| `google` | `gemini-embedding-001` | `GOOGLE_API_KEY` |
| `voyage` | `voyage-3.5` | `VOYAGE_API_KEY` |
| `cohere` | `embed-v4.0` | `COHERE_API_KEY` |
| `ollama` | `nomic-embed-text` | `CAIRN_OLLAMA_BASE_URL` |
| `hash` | (none) | none. Deterministic feature hashing, **for tests only** |

Anthropic doesn't offer embeddings; pair `CAIRN_LLM_PROVIDER=anthropic` with `voyage` embeddings.

**Running TEI.** The reference stack runs:

```bash
docker run -p 8080:80 -v tei-cache:/data ghcr.io/huggingface/text-embeddings-inference:cpu-1.8 \
  --model-id BAAI/bge-small-en-v1.5 --max-batch-tokens 8192
```

Use the `:1.8` (CUDA) image tag on GPUs. Good open models: `BAAI/bge-small-en-v1.5` (384 dimensions, fast on CPU), `BAAI/bge-m3` (multilingual), `nomic-ai/nomic-embed-text-v1.5`, `Alibaba-NLP/gte-modernbert-base`. Mount a volume at `/data` so the model is downloaded only once; in air-gapped sites, pre-load that volume.

---

## 10. Rerankers

A reranker rescores the fused candidates with a cross-encoder. On the demo set it raises nDCG@5 from 0.85 (hybrid) to 0.94, at the cost of latency.

| Variable | Meaning |
|---|---|
| `CAIRN_RERANKER_PROVIDER` | see table (default `none`; `tei` in the reference stack) |
| `CAIRN_RERANKER_MODEL`, `CAIRN_RERANKER_BASE_URL`, `CAIRN_RERANKER_API_KEY` | as for embeddings |

| Provider | Default model | Required settings |
|---|---|---|
| `tei` | served model | `CAIRN_RERANKER_BASE_URL` |
| `cohere` | `rerank-v3.5` | `COHERE_API_KEY` |
| `cohere-compatible` (aliases `infinity`, `litellm`, `jina`) | `rerank` | `CAIRN_RERANKER_BASE_URL` (`/rerank` is appended if missing) |
| `voyage` | `rerank-2.5` | `VOYAGE_API_KEY` |
| `llm` | the answer LLM | `CAIRN_LLM_PROVIDER`. Listwise grading; slower and costs tokens |
| `none` | (none) | Clients can still request `"rerank": true`; it is ignored |

TEI with `BAAI/bge-reranker-base` takes about 2–3 s per query for 40 candidates on CPU and needs about 5 GB of RAM. Use a GPU, a smaller model (`cross-encoder/ms-marco-MiniLM-L-6-v2`), a hosted reranker, or lower `CAIRN_CANDIDATE_K` when latency matters. Always start TEI rerankers with `--max-batch-tokens` (the reference stack uses 4096) to bound memory.

---

## 11. Answer-generation LLMs

Used by `/v1/answer` and the MCP `answer_question` tool to write grounded answers with `[n]` citations. With `none`, answers are extractive: the top passages, cited.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_LLM_PROVIDER` | `none` | see table |
| `CAIRN_LLM_MODEL`, `CAIRN_LLM_BASE_URL`, `CAIRN_LLM_API_KEY` | | as for embeddings |
| `CAIRN_LLM_MAX_TOKENS` | `800` | answer length cap |
| `CAIRN_LLM_TEMPERATURE` | provider default | |
| `CAIRN_ANSWER_MIN_SCORE` | unset | abstain when the best (reranked) score is below this |

| Provider | Default model | Required settings |
|---|---|---|
| `openai` | `gpt-4.1-mini` | `OPENAI_API_KEY` (`CAIRN_OPENAI_BASE_URL` for proxies) |
| `openai-compatible` (aliases `vllm`, `tgi`, `litellm`, `lmstudio`) | none | `CAIRN_LLM_BASE_URL` (ending in `/v1`), `CAIRN_LLM_MODEL` |
| `azure` | the deployment | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_KEY`, `CAIRN_AZURE_OPENAI_CHAT_DEPLOYMENT` |
| `bedrock` | `anthropic.claude-3-5-haiku-20241022-v1:0` | AWS credentials and region (Converse API: Claude, Llama, Mistral, Nova and others) |
| `anthropic` | `claude-sonnet-4-5` | `ANTHROPIC_API_KEY` |
| `google` | `gemini-2.5-flash` | `GOOGLE_API_KEY` |
| `ollama` | `llama3.1` | `CAIRN_OLLAMA_BASE_URL` |

**LiteLLM as a gateway.** To reach providers Cairn doesn't support natively, or to add central budgets, fallbacks and logging, run a [LiteLLM proxy](https://docs.litellm.ai/docs/proxy/quick_start) and point the `openai-compatible` LLM, embedding and vision settings, and the `cohere-compatible` reranker, at it.

**Bedrock** needs model access enabled in the Bedrock console for each model and region, and the `bedrock:InvokeModel` IAM permission.

---

## 12. Vision models (image and chart transcription)

When an upload uses `"images": "describe"`, embedded images and vector-drawn PDF charts are sent to a vision model. The text it returns (descriptions, chart data tables, logo brands) is placed in the document before chunking.

| Variable | Default | Meaning |
|---|---|---|
| `CAIRN_VISION_PROVIDER` | `none` | same names as the LLM providers |
| `CAIRN_VISION_MODEL` | provider default | |
| `CAIRN_VISION_BASE_URL` | unset | OpenAI-compatible server (vLLM, LM Studio, LiteLLM, Ollama `/v1`) used with `openai` |
| `CAIRN_VISION_API_KEY` | provider key | |
| `CAIRN_VISION_CONCURRENCY` | `4` | parallel image requests per document |
| `CAIRN_VISION_MAX_TOKENS` | `1500` | |
| `CAIRN_VISION_MIN_IMAGE_PX` / `MAX_IMAGE_PX` | `64` / `1600` | smaller images are skipped as decorative; larger ones are downscaled |

| Provider | Default model |
|---|---|
| `openai` (and aliases `openai-compatible`, `vllm`, `litellm`, `lmstudio` with `CAIRN_VISION_BASE_URL`) | `gpt-4.1-mini` |
| `azure` | `CAIRN_VISION_MODEL`, or the chat deployment |
| `bedrock` | `anthropic.claude-3-5-sonnet-20241022-v2:0` |
| `anthropic` | `claude-sonnet-4-5` |
| `google` | `gemini-2.5-flash` |
| `ollama` | `qwen2.5vl` |

Self-hosted servers behind `CAIRN_VISION_BASE_URL` don't need an API key. Results are cached (§7), and `max_images` per upload caps cost. When no vision provider is configured, the UI disables the "Transcribe with AI" option. If an API upload still asks for `"images": "describe"`, images are kept as attachments and the document gets a warning.

---

## 13. Tenants, keys and first use

1. Set `CAIRN_ADMIN_API_KEY` to a long random value on the API.
2. Create a tenant. The response contains its first admin key:
   ```bash
   curl -X POST https://cairn.example.com/v1/admin/tenants -H "X-Admin-Key: $CAIRN_ADMIN_API_KEY" \
        -H "Content-Type: application/json" -d '{"name": "acme-medical"}'
   ```
   CLI alternative: `cairn tenant-create acme-medical`.
3. With the tenant admin key, create keys for users and integrations, or use `cairn key-create`:
   ```bash
   curl -X POST https://cairn.example.com/v1/api-keys -H "X-API-Key: $TENANT_ADMIN_KEY" \
        -H "Content-Type: application/json" -d '{"user_id": "alice", "groups": ["biomed"], "role": "reader"}'
   ```
   Roles: `admin` (manage keys and settings, sees everything in the tenant), `writer` (upload and manage documents), `reader` (search and answer within ACLs), `service` (integrations that act on behalf of end users through `X-Cairn-User` and `X-Cairn-Groups`).
4. Upload documents in the web UI at `/ui`, through `POST /v1/documents`, or in bulk with `cairn ingest --tenant acme-medical --acl group:biomed ./manuals`.
5. Optionally set tenant-wide processing defaults with `PUT /v1/settings/ingestion`.

Keys are shown once and stored as SHA-256 hashes.

---

## 14. Verifying a deployment

| Check | Expectation |
|---|---|
| `GET /livez` | `200` while the process is up (liveness probe) |
| `GET /readyz` | `200` with `{"status": "ready", "checks": {"metadata": "ok", "vector": "ok", "storage": "ok", "cache": "ok", "queue": "ok"}}`; otherwise `503` with `"status": "unavailable"` and the failing check (readiness probe) |
| `GET /v1/me` with a key | the key's tenant, user, groups and role |
| upload a small file | status goes `pending` → `processing` → `ready` within seconds; if it stays `pending`, no worker is consuming the queue |
| `POST /v1/search` | hits with citations |
| `cairn eval --tenant <t> <dataset.json>` | retrieval metrics for each configuration |

Run the connector conformance suite against your own infrastructure by pointing the test variables at it (see [Development](../README.md#development)), for example `CAIRN_TEST_POSTGRES_URL` and `CAIRN_TEST_QDRANT_URL`.

---

## 15. Sizing and scaling

| Component | Starting point | Scale on |
|---|---|---|
| API | 2 replicas, 0.5 vCPU / 512 MB each | request rate and latency |
| Worker | 1–2 replicas, 1 vCPU / 1 GB each at concurrency 2 | queue depth |
| Metadata DB | 2 vCPU / 4 GB | connections, query log growth |
| Vector store | roughly `chunks × (dim × 4 bytes + 2 KB)` in RAM for HNSW plus payload | corpus size |
| TEI embeddings (bge-small, CPU) | 1 vCPU / 1 GB | ingestion throughput |
| TEI reranker (bge-reranker-base, CPU) | 2 vCPU / 5 GB | query rate; use a GPU above a few queries per second |

A 1,000-page manual produces about 2,000–4,000 chunks at the `standard` chunk preset.

---

## 16. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| API or worker exits at startup with `tei embedding server at … is unreachable` | The embedding server must answer when Cairn starts, because the vector index is sized from its dimension. Start TEI first (compose `depends_on: service_healthy`, or an init container), or let the orchestrator restart Cairn. |
| `/readyz` returns `503` with `"status": "unavailable"` | The `checks` object names the connector that failed and why. Check that service's URL, credentials and network path from the container. |
| `tei provider requires CAIRN_EMBEDDING_BASE_URL to be configured` | The default embedding provider is `tei`. Set the URL, or choose another provider. |
| `in-process embedding models ('fastembed') were removed` | Models run as services now. Use `tei` (see §9). |
| Documents stay `pending` | No worker is consuming the queue, or the API and workers use different queue settings. Check the `cairn worker` logs, then run `cairn requeue --pending`. |
| `cairn worker needs a broker queue` | `CAIRN_QUEUE_PROVIDER=inline`. Configure `redis`, `sqs` or `azure-servicebus`. |
| TEI returns `413 Payload Too Large` | Older Cairn versions sent batches above TEI's `max_client_batch_size`. Current versions read the limit from `/info`; upgrade. |
| The TEI reranker container restarts or is OOM-killed | Cross-encoders on CPU need about 5 GB. Add `--max-batch-tokens 4096`, raise the memory limit, or use a hosted reranker. |
| `permission denied to create extension "vector"` | Enable pgvector once as an admin (§5). |
| `the s3 storage connector needs pip install cairn[aws]` (or the same for Azure) | Install the matching extra, or use the container image. |
| Azure Blob with managed identity fails to import `azure.identity` | `pip install azure-identity` (§1). |
| Service Bus jobs dead-letter after fewer attempts than expected | The queue's Max delivery count is at or below `CAIRN_QUEUE_MAX_ATTEMPTS`. Raise it. |
| Qdrant logs "Api key is used with an insecure connection" | The API key is sent over HTTP. Use HTTPS, or accept it on a private network. |
| Search returns nothing after changing the embedding model | Indexes are per model. Reprocess documents (§5). |

---

## 17. Writing your own connector

Each dependency is an interface with a plugin registry, so a new backend (Milvus, Weaviate, Pub/Sub, Kafka, DynamoDB, an internal model gateway) can live in its own package without changing Cairn.

| Group | Interface | Constructor called as |
|---|---|---|
| `cairn.metadata` | `cairn.connectors.metadata.MetadataStore` | `factory(settings)` |
| `cairn.vector` | `cairn.connectors.vector.VectorStore` | `factory(settings, embedder_name, dim)` |
| `cairn.storage` | `cairn.connectors.storage.ObjectStore` | `factory(settings)` |
| `cairn.cache` | `cairn.connectors.cache.Cache` | `factory(settings)` |
| `cairn.queue` | `cairn.connectors.queue.JobQueue` | `factory(settings)` |
| `cairn.embeddings` | `cairn.providers.embeddings.Embedder` | `factory(settings)` |
| `cairn.llm` | `cairn.providers.llm.LLM` | `factory(settings)` |
| `cairn.reranker` | `cairn.providers.rerank.Reranker` | `factory(settings, llm)` |
| `cairn.vision` | `cairn.providers.vision.VisionModel` | `factory(settings)` |

```toml
# pyproject.toml of your package
[project.entry-points."cairn.vector"]
milvus = "cairn_milvus:MilvusStore"
```

```python
# cairn_milvus/__init__.py
from cairn.connectors.vector import VectorStore, acl_allows, chunk_payload, collection_name, rrf

class MilvusStore(VectorStore):
    provider = "milvus"
    def __init__(self, settings, embedder_name, dim): ...
    # implement upsert, delete_document, delete_chunks_from, set_document_payload,
    # search (tenant + ACL filters must be applied inside the query), get_chunks, get_chunk, ping
```

Install the package next to Cairn and set `CAIRN_VECTOR_PROVIDER=milvus`. Extra settings can be read from the environment in your constructor. Use `tests/test_connectors.py` and `tests/test_backends.py` as the conformance suite: a new backend must pass the same tenant-isolation, ACL, retry and dead-letter tests as the built-in ones.

Requirements for every connector:

- **No local state.** Any replica must be able to serve any request.
- **Tenant and ACL filtering inside the backend query** (vector stores): never filter after retrieval.
- **Idempotent writes.** Jobs are delivered at least once.
- **`ping()`** must exercise the real dependency; `/readyz` relies on it.
