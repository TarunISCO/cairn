from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod

from cairn.config import Settings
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


class FastEmbedReranker(Reranker):
    provider = "fastembed"

    def __init__(self, model: str = "Xenova/ms-marco-MiniLM-L-6-v2", cache_dir: str | None = None):
        super().__init__(model)
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise ProviderConfigError("fastembed is not installed: pip install 'cairn-kb[local]'") from exc
        self._model = TextCrossEncoder(model_name=model, cache_dir=cache_dir)

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        return [1 / (1 + math.exp(-float(x))) for x in self._model.rerank(query, documents)]


class CohereReranker(Reranker):
    provider = "cohere"

    def __init__(self, s: Settings, model: str = "rerank-v3.5"):
        super().__init__(model)
        self.s = s
        self.api_key = require(s.cohere_api_key, "COHERE_API_KEY", "cohere")

    def score(self, query: str, documents: list[str]) -> list[float]:
        if not documents:
            return []
        data = post_json(
            "https://api.cohere.com/v2/rerank",
            {"model": self.model, "query": query, "documents": documents, "top_n": len(documents)},
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="cohere",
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


def build_reranker(s: Settings, llm: LLM | None) -> Reranker | None:
    p = s.reranker_provider.lower()
    m = s.reranker_model
    if p in ("none", ""):
        return None
    if p in ("fastembed", "local", "cross-encoder"):
        return FastEmbedReranker(m or "Xenova/ms-marco-MiniLM-L-6-v2", str(s.data_dir / "models"))
    if p == "cohere":
        return CohereReranker(s, m or "rerank-v3.5")
    if p == "voyage":
        return VoyageReranker(s, m or "rerank-2.5")
    if p == "llm":
        if llm is None:
            raise ProviderConfigError("reranker 'llm' requires CAIRN_LLM_PROVIDER to be configured")
        return LLMReranker(llm)
    raise ProviderConfigError(f"Unknown reranker provider '{s.reranker_provider}'")
