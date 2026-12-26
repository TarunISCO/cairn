from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod

import httpx

from cairn.config import Settings
from cairn.connectors.registry import Registry
from cairn.providers.http import ProviderConfigError, post_json, require
from cairn.providers.llm import LLM


class Reranker(ABC):
    provider: str = "base"

    def __init__(self, model: str):
        self.model = model

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    @abstractmethod
    def score(self, query: str, documents: list[str]) -> list[float]:
        """Return a relevance score in [0, 1] for each document (same order)."""


class TEIReranker(Reranker):
    """Hugging Face Text Embeddings Inference serving a cross-encoder (e.g. BAAI/bge-reranker-base)."""

    provider = "tei"

    def __init__(self, s: Settings, model: str | None = None):
        super().__init__(model or "tei")
        self.s = s
        self.base_url = require(s.reranker_base_url, "CAIRN_RERANKER_BASE_URL", "tei reranker").rstrip("/")
        self.headers = {"Authorization": f"Bearer {s.reranker_api_key}"} if s.reranker_api_key else None
        self._max_batch: int | None = None

    def _batch_size(self) -> int:
        """TEI rejects requests larger than its --max-client-batch-size (default 32); read it once from /info."""
        if self._max_batch is None:
            try:
                r = httpx.get(f"{self.base_url}/info", headers=self.headers, timeout=self.s.http_timeout_s)
                r.raise_for_status()
                self._max_batch = int(r.json().get("max_client_batch_size") or 32)
            except (httpx.HTTPError, ValueError):
                return 32
        return self._max_batch

    def score(self, query: str, documents: list[str]) -> list[float]:
        scores = [0.0] * len(documents)
        step = self._batch_size()
        for start in range(0, len(documents), step):
            data = post_json(
                f"{self.base_url}/rerank",
                {"query": query, "texts": documents[start : start + step], "truncate": True, "raw_scores": False},
                headers=self.headers,
                timeout=self.s.http_timeout_s,
                provider="tei reranker",
            )
            for r in data:  # type: ignore[union-attr]
                scores[start + r["index"]] = float(r["score"])
        return scores


class CohereReranker(Reranker):
    """Cohere Rerank v2; ``compatible=True`` targets any server exposing the same API (Infinity, LiteLLM, Jina...)."""

    provider = "cohere"

    def __init__(self, s: Settings, model: str = "rerank-v3.5", compatible: bool = False):
        super().__init__(model)
        self.s = s
        if compatible:
            self.provider = "cohere-compatible"
            base = require(s.reranker_base_url, "CAIRN_RERANKER_BASE_URL", "cohere-compatible").rstrip("/")
            self.url = base if base.endswith("/rerank") else f"{base}/rerank"
            self.api_key = s.reranker_api_key or ""
        else:
            self.url = f"{(s.reranker_base_url or 'https://api.cohere.com/v2').rstrip('/')}/rerank"
            self.api_key = require(s.reranker_api_key or s.cohere_api_key, "COHERE_API_KEY", "cohere")

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        data = post_json(
            self.url,
            {"model": self.model, "query": query, "documents": documents, "top_n": len(documents)},
            headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else None,
            timeout=self.s.http_timeout_s,
            provider=self.provider,
        )
        scores = [0.0] * len(documents)
        for r in data["results"]:
            scores[r["index"]] = float(r["relevance_score"])
        return scores


class VoyageReranker(Reranker):
    provider = "voyage"

    def __init__(self, s: Settings, model: str = "rerank-2.5"):
        super().__init__(model)
        self.s = s
        self.api_key = require(s.voyage_api_key, "VOYAGE_API_KEY", "voyage")

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        data = post_json(
            "https://api.voyageai.com/v1/rerank",
            {"model": self.model, "query": query, "documents": documents},
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="voyage",
        )
        scores = [0.0] * len(documents)
        for r in data["data"]:
            scores[r["index"]] = float(r["relevance_score"])
        return scores


class LLMReranker(Reranker):
    """Listwise relevance grading with any configured LLM (OpenAI, Azure, Anthropic, Google, Ollama)."""

    provider = "llm"
    _SYSTEM = (
        "You grade search results for relevance to a query. Respond ONLY with a JSON object mapping each passage "
        'number to a score from 0 (irrelevant) to 10 (directly answers the query), e.g. {"1": 7, "2": 0}.'
    )

    def __init__(self, llm: LLM, max_chars: int = 1200):
        super().__init__(llm.name)
        self.llm = llm
        self.max_chars = max_chars

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        passages = "\n\n".join(f"[{i + 1}] {d[: self.max_chars]}" for i, d in enumerate(documents))
        raw = self.llm.complete(self._SYSTEM, f"Query: {query}\n\nPassages:\n{passages}", max_tokens=400)
        match = re.search(r"\{.*\}", raw, re.S)
        try:
            parsed = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            parsed = {}
        return [min(max(float(parsed.get(str(i + 1), 0)), 0.0), 10.0) / 10.0 for i in range(len(documents))]


RERANKERS: Registry[Reranker] = Registry("reranker")


def _removed(s: Settings, llm: LLM | None) -> Reranker:
    raise ProviderConfigError(
        f"in-process rerankers ('{s.reranker_provider}') were removed: run a cross-encoder as a service, e.g. "
        "CAIRN_RERANKER_PROVIDER=tei with Text Embeddings Inference serving BAAI/bge-reranker-base."
    )


def _llm(s: Settings, llm: LLM | None) -> Reranker:
    if llm is None:
        raise ProviderConfigError("reranker 'llm' requires CAIRN_LLM_PROVIDER to be configured")
    return LLMReranker(llm)


RERANKERS.register("tei", "text-embeddings-inference")(lambda s, llm: TEIReranker(s, s.reranker_model))
RERANKERS.register("cohere")(lambda s, llm: CohereReranker(s, s.reranker_model or "rerank-v3.5"))
RERANKERS.register("cohere-compatible", "infinity", "litellm", "jina")(
    lambda s, llm: CohereReranker(s, s.reranker_model or "rerank", compatible=True)
)
RERANKERS.register("voyage")(lambda s, llm: VoyageReranker(s, s.reranker_model or "rerank-2.5"))
RERANKERS.register("llm")(_llm)
RERANKERS.register("fastembed", "local", "cross-encoder")(_removed)


def build_reranker(s: Settings, llm: LLM | None) -> Reranker | None:
    if (s.reranker_provider or "none").lower() in ("none", ""):
        return None
    return RERANKERS.create(s.reranker_provider, s, llm)
