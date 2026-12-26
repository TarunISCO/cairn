from __future__ import annotations

import hashlib
import math
import re
from abc import ABC, abstractmethod

import httpx

from cairn.config import Settings
from cairn.connectors.registry import Registry
from cairn.providers.http import ProviderConfigError, ProviderError, post_json, require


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


class OpenAIEmbedder(Embedder):
    """OpenAI and any OpenAI-compatible endpoint (vLLM, LiteLLM, Infinity, LM Studio, Together, Mistral, ...)."""

    provider = "openai"

    def __init__(self, s: Settings, model: str = "text-embedding-3-small", compatible: bool = False):
        super().__init__(model, s.embedding_batch_size)
        self.s = s
        if compatible:
            self.provider = "openai-compatible"
            self.base_url = require(s.embedding_base_url, "CAIRN_EMBEDDING_BASE_URL", "openai-compatible").rstrip("/")
            self.api_key = s.embedding_api_key or ""
        else:
            self.base_url = (s.embedding_base_url or s.openai_base_url).rstrip("/")
            self.api_key = require(s.embedding_api_key or s.openai_api_key, "OPENAI_API_KEY", "openai")

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        payload: dict = {"model": self.model, "input": texts}
        if self.s.embedding_dim:
            payload["dimensions"] = self.s.embedding_dim
        data = post_json(
            f"{self.base_url}/embeddings",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else None,
            timeout=self.s.http_timeout_s,
            provider=self.provider,
        )
        return [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]


class TEIEmbedder(Embedder):
    """Hugging Face Text Embeddings Inference (self-hosted, CPU or GPU; also SageMaker / HF Inference Endpoints)."""

    provider = "tei"

    def __init__(self, s: Settings, model: str | None = None):
        self.s = s
        self.base_url = require(s.embedding_base_url, "CAIRN_EMBEDDING_BASE_URL", "tei").rstrip("/")
        self.headers = {"Authorization": f"Bearer {s.embedding_api_key}"} if s.embedding_api_key else None
        info = self._info(required=model is None)
        # TEI rejects requests larger than its --max-client-batch-size (default 32).
        batch = min(s.embedding_batch_size, int(info.get("max_client_batch_size") or s.embedding_batch_size))
        super().__init__(model or str(info.get("model_id") or "tei"), batch)

    def _info(self, required: bool) -> dict:
        try:
            r = httpx.get(f"{self.base_url}/info", headers=self.headers, timeout=self.s.http_timeout_s)
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as exc:
            if required:
                raise ProviderError(f"tei embedding server at {self.base_url} is unreachable: {exc}") from exc
            return {}

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        data = post_json(
            f"{self.base_url}/embed",
            {"inputs": texts, "normalize": True, "truncate": True},
            headers=self.headers,
            timeout=self.s.http_timeout_s,
            provider="tei",
        )
        return data  # type: ignore[return-value]


class BedrockEmbedder(Embedder):
    """Amazon Bedrock — Titan Text Embeddings v2 and Cohere Embed models."""

    provider = "bedrock"

    def __init__(self, s: Settings, model: str = "amazon.titan-embed-text-v2:0"):
        from cairn.providers.bedrock import bedrock_client

        super().__init__(model, min(s.embedding_batch_size, 96))
        self.s = s
        self.client = bedrock_client(s)

    def _invoke(self, body: dict) -> dict:
        from cairn.providers.bedrock import invoke_json

        return invoke_json(self.client, self.model, body)

    def _embed(self, texts: list[str], is_query: bool) -> list[list[float]]:
        if "cohere" in self.model:
            body: dict = {"texts": texts, "input_type": "search_query" if is_query else "search_document", "embedding_types": ["float"]}
            out = self._invoke(body)["embeddings"]
            return out["float"] if isinstance(out, dict) else out
        vecs = []
        for t in texts:  # Titan embeds one text per call
            body = {"inputText": t, "normalize": True}
            if self.s.embedding_dim:
                body["dimensions"] = self.s.embedding_dim
            vecs.append(self._invoke(body)["embedding"])
        return vecs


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


EMBEDDINGS: Registry[Embedder] = Registry("embeddings")


def _anthropic(s: Settings) -> Embedder:
    raise ProviderConfigError(
        "Anthropic does not offer an embeddings API. Use CAIRN_EMBEDDING_PROVIDER=voyage (Anthropic's recommended "
        "embedding partner) and CAIRN_LLM_PROVIDER=anthropic for answer generation."
    )


def _removed(s: Settings) -> Embedder:
    raise ProviderConfigError(
        f"in-process embedding models ('{s.embedding_provider}') were removed: run the model as a service, e.g. "
        "CAIRN_EMBEDDING_PROVIDER=tei with Hugging Face Text Embeddings Inference (see docker-compose.yml)."
    )


EMBEDDINGS.register("hash")(lambda s: HashEmbedder(dim=s.embedding_dim or 384))
EMBEDDINGS.register("tei", "text-embeddings-inference")(lambda s: TEIEmbedder(s, s.embedding_model))
EMBEDDINGS.register("openai")(lambda s: OpenAIEmbedder(s, s.embedding_model or "text-embedding-3-small"))
EMBEDDINGS.register("openai-compatible", "litellm", "vllm", "infinity", "lmstudio")(
    lambda s: OpenAIEmbedder(s, require(s.embedding_model, "CAIRN_EMBEDDING_MODEL", s.embedding_provider), compatible=True)
)
EMBEDDINGS.register("azure", "azure-openai")(lambda s: AzureOpenAIEmbedder(s, s.embedding_model))
EMBEDDINGS.register("google", "gemini")(lambda s: GoogleEmbedder(s, s.embedding_model or "gemini-embedding-001"))
EMBEDDINGS.register("voyage")(lambda s: VoyageEmbedder(s, s.embedding_model or "voyage-3.5"))
EMBEDDINGS.register("cohere")(lambda s: CohereEmbedder(s, s.embedding_model or "embed-v4.0"))
EMBEDDINGS.register("ollama")(lambda s: OllamaEmbedder(s, s.embedding_model or "nomic-embed-text"))
EMBEDDINGS.register("bedrock", "aws-bedrock")(lambda s: BedrockEmbedder(s, s.embedding_model or "amazon.titan-embed-text-v2:0"))
EMBEDDINGS.register("anthropic")(_anthropic)
EMBEDDINGS.register("fastembed", "local", "sentence-transformers", "st")(_removed)


def build_embedder(s: Settings) -> Embedder:
    return EMBEDDINGS.create(s.embedding_provider, s)
