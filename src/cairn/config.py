from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def _env(*names: str) -> AliasChoices:
    return AliasChoices(*names)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CAIRN_", env_file=".env", extra="ignore", populate_by_name=True)

    # Storage
    data_dir: Path = Path("./data")
    qdrant_url: str | None = None  # e.g. http://localhost:6333. If unset, an embedded Qdrant is used.
    qdrant_api_key: str | None = None
    qdrant_location: str | None = None  # ":memory:" for tests
    collection_prefix: str = "cairn"

    # Platform operator key for /v1/admin endpoints
    admin_api_key: str | None = None

    # Providers: embeddings
    embedding_provider: str = "fastembed"  # hash|fastembed|sentence-transformers|openai|azure|google|voyage|cohere|ollama
    embedding_model: str | None = None
    embedding_dim: int | None = None  # optional output dimension (openai/google/voyage support truncation)
    embedding_batch_size: int = 64

    # Providers: answer generation LLM
    llm_provider: str = "none"  # none|openai|azure|anthropic|google|ollama
    llm_model: str | None = None
    llm_max_tokens: int = 800
    llm_temperature: float | None = None

    # Providers: reranker
    reranker_provider: str = "none"  # none|fastembed|cohere|voyage|llm
    reranker_model: str | None = None

    # Providers: vision model for image/chart transcription (ingestion option images=describe)
    vision_provider: str = "none"  # none|openai|azure|anthropic|google|ollama  (openai also covers vLLM/LM Studio via base URL)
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
    def files_dir(self) -> Path:
        return self.data_dir / "files"

    @property
    def metadata_db_path(self) -> Path:
        return self.data_dir / "cairn.sqlite3"


@lru_cache
def get_settings() -> Settings:
    return Settings()
