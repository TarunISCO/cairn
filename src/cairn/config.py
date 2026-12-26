from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _env(*names: str) -> AliasChoices:
    return AliasChoices(*names)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAIRN_", env_file=".env", extra="ignore", populate_by_name=True)

    # Local working directory (CLI demo samples / keys, and the `local` storage connector's default root).
    data_dir: Path = Path("./data")

    # ------------------------------------------------------------------ connectors
    # Every external dependency is reached through a connector; nothing stateful runs inside the app.
    # Metadata DB: any SQLAlchemy URL — postgresql+psycopg://, mysql+pymysql://, mssql+pyodbc://, oracle+oracledb://
    metadata_provider: str = "sql"
    database_url: str = "postgresql+psycopg://cairn:cairn@localhost:5432/cairn"
    db_pool_size: int = 10
    db_max_overflow: int = 20
    db_echo: bool = False

    # Vector store: qdrant | pgvector | opensearch
    vector_provider: str = "qdrant"
    collection_prefix: str = "cairn"
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    pgvector_url: str | None = None  # defaults to database_url
    pgvector_text_config: str = "simple"  # Postgres text-search configuration used for the lexical leg
    opensearch_url: str = "http://localhost:9200"
    opensearch_username: str | None = None
    opensearch_password: str | None = None
    opensearch_verify_certs: bool = True
    opensearch_shards: int = 1
    opensearch_replicas: int = 0

    # Object storage for originals and extracted images: local | s3 | azure
    storage_provider: str = "local"
    storage_path: Path | None = None  # local root; defaults to <data_dir>/files (mount a volume / NFS share here)
    storage_prefix: str = ""  # key prefix inside the bucket / container
    s3_bucket: str = "cairn"
    s3_endpoint_url: str | None = None  # MinIO, Cloudflare R2, GCS interop (https://storage.googleapis.com), ...
    s3_region: str | None = None
    s3_access_key_id: str | None = None  # otherwise the standard AWS credential chain is used
    s3_secret_access_key: str | None = None
    s3_create_bucket: bool = False
    azure_storage_connection_string: str | None = None
    azure_storage_account_url: str | None = None  # with DefaultAzureCredential / managed identity
    azure_storage_container: str = "cairn"
    azure_storage_create_container: bool = False

    # Cache (vision transcriptions, rate limiting): memory | redis  (redis also covers Valkey, ElastiCache, Azure Cache)
    cache_provider: str = "memory"
    redis_url: str = "redis://localhost:6379/0"
    cache_prefix: str = "cairn:"
    vision_cache_ttl_s: int = 60 * 60 * 24 * 90

    # Ingestion job queue: inline (in-process, dev only) | redis | sqs | azure-servicebus
    queue_provider: str = "inline"
    queue_name: str = "cairn-ingest"
    queue_max_attempts: int = 3
    queue_visibility_timeout_s: int = 900  # a job not acknowledged within this window is redelivered
    worker_concurrency: int = 2
    job_stale_after_s: int = 1800  # documents stuck in "processing" longer than this are re-queued
    sqs_queue_url: str | None = None
    sqs_dead_letter_queue_url: str | None = None
    azure_servicebus_connection_string: str | None = None
    azure_servicebus_queue: str | None = None  # defaults to queue_name

    # AWS (SQS, Bedrock, S3 when no explicit keys) — the standard credential chain is used when keys are unset
    aws_region: str | None = Field(default=None, validation_alias=_env("CAIRN_AWS_REGION", "AWS_REGION", "AWS_DEFAULT_REGION"))
    aws_endpoint_url: str | None = None  # local emulators (ElasticMQ, LocalStack)
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    bedrock_region: str | None = None

    # Platform operator key for /v1/admin endpoints
    admin_api_key: str | None = None

    # ------------------------------------------------------------------ model connectors
    # Embeddings: tei | openai | openai-compatible (vLLM, LiteLLM, Infinity, LM Studio) | litellm | azure | google |
    #             voyage | cohere | ollama | bedrock | hash (tests only)
    embedding_provider: str = "tei"
    embedding_model: str | None = None
    embedding_base_url: str | None = None  # TEI / OpenAI-compatible server, e.g. http://tei-embed:80
    embedding_api_key: str | None = None
    embedding_dim: int | None = None  # optional output dimension (openai/google/voyage/bedrock support truncation)
    embedding_batch_size: int = 32

    # Answer generation LLM: none | openai | openai-compatible | litellm | azure | anthropic | google | ollama | bedrock
    llm_provider: str = "none"
    llm_model: str | None = None
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_max_tokens: int = 800
    llm_temperature: float | None = None

    # Reranker: none | tei | cohere | cohere-compatible (Infinity, LiteLLM, Jina) | voyage | llm
    reranker_provider: str = "none"
    reranker_model: str | None = None
    reranker_base_url: str | None = None
    reranker_api_key: str | None = None

    # Vision model for image/chart transcription (ingestion option images=describe):
    # none | openai | openai-compatible | litellm | azure | anthropic | google | ollama | bedrock
    vision_provider: str = "none"
    vision_model: str | None = None
    vision_base_url: str | None = None  # override for OpenAI-compatible servers, e.g. http://localhost:8001/v1
    vision_api_key: str | None = None  # override; otherwise the provider's standard key is used
    vision_concurrency: int = 4
    vision_max_tokens: int = 1500
    vision_min_image_px: int = 64  # smaller images are treated as decorative
    vision_max_image_px: int = 1600  # larger images are downscaled before sending

    # Default ingestion options (JSON object, see IngestionOptions); tenants can override, uploads can override both
    ingestion_defaults: dict = Field(default_factory=dict)

    # Chunking / retrieval
    chunk_max_words: int = 220
    chunk_overlap_words: int = 40
    candidate_k: int = 40
    default_top_k: int = 8
    answer_min_score: float | None = None  # abstain if top (rerank) score below this
    max_upload_mb: int = 100

    # Credentials (standard env var names are also accepted)
    openai_api_key: str | None = Field(default=None, validation_alias=_env("CAIRN_OPENAI_API_KEY", "OPENAI_API_KEY"))
    openai_base_url: str = Field(
        default="https://api.openai.com/v1", validation_alias=_env("CAIRN_OPENAI_BASE_URL", "OPENAI_BASE_URL")
    )
    azure_openai_endpoint: str | None = Field(
        default=None, validation_alias=_env("CAIRN_AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_ENDPOINT")
    )
    azure_openai_api_key: str | None = Field(
        default=None, validation_alias=_env("CAIRN_AZURE_OPENAI_API_KEY", "AZURE_OPENAI_API_KEY")
    )
    azure_openai_api_version: str = "2024-10-21"
    azure_openai_embedding_deployment: str | None = None
    azure_openai_chat_deployment: str | None = None
    anthropic_api_key: str | None = Field(
        default=None, validation_alias=_env("CAIRN_ANTHROPIC_API_KEY", "ANTHROPIC_API_KEY")
    )
    google_api_key: str | None = Field(
        default=None, validation_alias=_env("CAIRN_GOOGLE_API_KEY", "GOOGLE_API_KEY", "GEMINI_API_KEY")
    )
    voyage_api_key: str | None = Field(default=None, validation_alias=_env("CAIRN_VOYAGE_API_KEY", "VOYAGE_API_KEY"))
    cohere_api_key: str | None = Field(default=None, validation_alias=_env("CAIRN_COHERE_API_KEY", "COHERE_API_KEY"))
    ollama_base_url: str = Field(
        default="http://localhost:11434", validation_alias=_env("CAIRN_OLLAMA_BASE_URL", "OLLAMA_BASE_URL")
    )
    http_timeout_s: float = 60.0

    @property
    def local_storage_root(self) -> Path:
        return self.storage_path or (self.data_dir / "files")


@lru_cache
def get_settings() -> Settings:
    return Settings()
