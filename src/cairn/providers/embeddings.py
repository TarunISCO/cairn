from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

from cairn.config import Settings
from cairn.providers.http import ProviderConfigError, post_json, require


class Embedder(ABC):
    provider: str = "base"

    def __init__(self, model: str, batch_size: int = 64):
        self.model = model
        self.batch_size = batch_size
        self._dim: int | None = None

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = len(self.embed_query("dimension probe"))
        return self._dim

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            out.extend(self._embed(texts[i : i + self.batch_size], is_query=False))
        return out

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], is_query=True)[0]

    @abstractmethod
    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]: ...


class HashEmbedder(Embedder):
    """Deterministic, dependency-free feature-hashing embedder (words + char trigrams).
    Intended for tests and offline smoke runs — not for production quality."""

    provider = "hash"

    def __init__(self, model: str = "hash-384", batch_size: int = 256, dim: int = 384):
        super().__init__(model, batch_size)
        self._dim = dim

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self._dim
            words = re.findall(r"[a-z0-9]+", text.lower())
            feats = words + [w[i : i + 3] for w in words for i in range(max(len(w) - 2, 1))]
            for f in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                vec[h % self._dim] += 1.0 if (h >> 63) == 0 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FastEmbedEmbedder(Embedder):
    provider = "fastembed"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, cache_dir: str | None = None):
        super().__init__(model, batch_size)
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise ProviderConfigError("fastembed is not installed: pip install 'cairn-kb[local]'") from exc
        self._model = TextEmbedding(model_name=model, cache_dir=cache_dir)

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        gen = self._model.query_embed(texts) if is_query else self._model.passage_embed(texts, batch_size=self.batch_size)
        return [v.tolist() for v in gen]


class SentenceTransformersEmbedder(Embedder):
    provider = "sentence-transformers"

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 32):
        super().__init__(model, batch_size)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ProviderConfigError("sentence-transformers is not installed: pip install 'cairn-kb[st]'") from exc
        self._model = SentenceTransformer(model)

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        return self._model.encode(texts, normalize_embeddings=True, batch_size=self.batch_size).tolist()


class OpenAIEmbedder(Embedder):
    """OpenAI and any OpenAI-compatible endpoint (vLLM, LM Studio, Together, Mistral, ...) via base_url."""

    provider = "openai"

    def __init__(self, s: Settings, model: str = "text-embedding-3-small"):
        super().__init__(model, s.embedding_batch_size)
        self.s = s
        self.api_key = require(s.openai_api_key, "OPENAI_API_KEY", "openai")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        payload: dict = {"model": self.model, "input": texts}
        if self.s.embedding_dim:
            payload["dimensions"] = self.s.embedding_dim
        data = post_json(
            f"{self.s.openai_base_url.rstrip('/')}/embeddings",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="openai",
        )
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class AzureOpenAIEmbedder(Embedder):
    provider = "azure"

    def __init__(self, s: Settings, model: str | None = None):
        deployment = model or require(s.azure_openai_embedding_deployment, "CAIRN_AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "azure")
        super().__init__(deployment, s.embedding_batch_size)
        self.s = s
        self.endpoint = require(s.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT", "azure").rstrip("/")
        self.api_key = require(s.azure_openai_api_key, "AZURE_OPENAI_API_KEY", "azure")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        payload: dict = {"input": texts}
        if self.s.embedding_dim:
            payload["dimensions"] = self.s.embedding_dim
        data = post_json(
            f"{self.endpoint}/openai/deployments/{self.model}/embeddings",
            payload,
            headers={"api-key": self.api_key},
            params={"api-version": self.s.azure_openai_api_version},
            timeout=self.s.http_timeout_s,
            provider="azure",
        )
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class GoogleEmbedder(Embedder):
    provider = "google"

    def __init__(self, s: Settings, model: str = "gemini-embedding-001"):
        super().__init__(model, min(s.embedding_batch_size, 100))
        self.s = s
        self.api_key = require(s.google_api_key, "GOOGLE_API_KEY", "google")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        task = "RETRIEVAL_QUERY" if is_query else "RETRIEVAL_DOCUMENT"
        reqs = []
        for t in texts:
            r: dict = {"model": f"models/{self.model}", "content": {"parts": [{"text": t}]}, "taskType": task}
            if self.s.embedding_dim:
                r["outputDimensionality"] = self.s.embedding_dim
            reqs.append(r)
        data = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:batchEmbedContents",
            {"requests": reqs},
            headers={"x-goog-api-key": self.api_key},
            timeout=self.s.http_timeout_s,
            provider="google",
        )
        vecs = [e["values"] for e in data["embeddings"]]
        if self.s.embedding_dim:  # truncated Gemini embeddings must be re-normalised
            vecs = [[x / (math.sqrt(sum(y * y for y in v)) or 1.0) for x in v] for v in vecs]
        return vecs


class VoyageEmbedder(Embedder):
    """Voyage AI — the embedding provider recommended by Anthropic (Anthropic has no embeddings API)."""

    provider = "voyage"

    def __init__(self, s: Settings, model: str = "voyage-3.5"):
        super().__init__(model, min(s.embedding_batch_size, 128))
        self.s = s
        self.api_key = require(s.voyage_api_key, "VOYAGE_API_KEY", "voyage")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        payload: dict = {"model": self.model, "input": texts, "input_type": "query" if is_query else "document"}
        if self.s.embedding_dim:
            payload["output_dimension"] = self.s.embedding_dim
        data = post_json(
            "https://api.voyageai.com/v1/embeddings",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="voyage",
        )
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class CohereEmbedder(Embedder):
    provider = "cohere"

    def __init__(self, s: Settings, model: str = "embed-v4.0"):
        super().__init__(model, min(s.embedding_batch_size, 96))
        self.s = s
        self.api_key = require(s.cohere_api_key, "COHERE_API_KEY", "cohere")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        payload: dict = {
            "model": self.model,
            "texts": texts,
            "input_type": "search_query" if is_query else "search_document",
            "embedding_types": ["float"],
        }
        if self.s.embedding_dim:
            payload["output_dimension"] = self.s.embedding_dim
        data = post_json(
            "https://api.cohere.com/v2/embed",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="cohere",
        )
        return data["embeddings"]["float"]


class OllamaEmbedder(Embedder):
    provider = "ollama"

    def __init__(self, s: Settings, model: str = "nomic-embed-text"):
        super().__init__(model, s.embedding_batch_size)
        self.s = s

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        data = post_json(
            f"{self.s.ollama_base_url.rstrip('/')}/api/embed",
            {"model": self.model, "input": texts},
            timeout=self.s.http_timeout_s,
            provider="ollama",
        )
        return data["embeddings"]


def build_embedder(s: Settings) -> Embedder:
    p = s.embedding_provider.lower()
    m = s.embedding_model
    if p == "hash":
        return HashEmbedder(dim=s.embedding_dim or 384)
    if p in ("fastembed", "local"):
        return FastEmbedEmbedder(m or "BAAI/bge-small-en-v1.5", s.embedding_batch_size, str(s.data_dir / "models"))
    if p in ("sentence-transformers", "st"):
        return SentenceTransformersEmbedder(m or "BAAI/bge-small-en-v1.5")
    if p == "openai":
        return OpenAIEmbedder(s, m or "text-embedding-3-small")
    if p in ("azure", "azure-openai"):
        return AzureOpenAIEmbedder(s, m)
    if p in ("google", "gemini"):
        return GoogleEmbedder(s, m or "gemini-embedding-001")
    if p == "voyage":
        return VoyageEmbedder(s, m or "voyage-3.5")
    if p == "cohere":
        return CohereEmbedder(s, m or "embed-v4.0")
    if p == "ollama":
        return OllamaEmbedder(s, m or "nomic-embed-text")
    if p == "anthropic":
        raise ProviderConfigError(
            "Anthropic does not offer an embeddings API. Use CAIRN_EMBEDDING_PROVIDER=voyage (Anthropic's recommended "
            "embedding partner) and CAIRN_LLM_PROVIDER=anthropic for answer generation."
        )
    raise ProviderConfigError(f"Unknown embedding provider '{s.embedding_provider}'")
