from __future__ import annotations

from abc import ABC, abstractmethod

from cairn.config import Settings
from cairn.providers.http import ProviderConfigError, post_json, require


class LLM(ABC):
    provider: str = "base"

    def __init__(self, s: Settings, model: str):
        self.s = s
        self.model = model

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str: ...


class OpenAILLM(LLM):
    """OpenAI Chat Completions; works with any OpenAI-compatible server via CAIRN_OPENAI_BASE_URL."""

    provider = "openai"

    def __init__(self, s: Settings, model: str = "gpt-4.1-mini"):
        super().__init__(s, model)
        self.api_key = require(s.openai_api_key, "OPENAI_API_KEY", "openai")

    def _payload(self, system: str, user: str, max_tokens: int | None) -> dict:
        payload: dict = {
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": max_tokens or self.s.llm_max_tokens,
        }
        if self.s.llm_temperature is not None:
            payload["temperature"] = self.s.llm_temperature
        return payload

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        payload = self._payload(system, user, max_tokens) | {"model": self.model}
        data = post_json(
            f"{self.s.openai_base_url.rstrip('/')}/chat/completions",
            payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.s.http_timeout_s,
            provider="openai",
        )
        return data["choices"][0]["message"].get("content") or ""


class AzureOpenAILLM(OpenAILLM):
    provider = "azure"

    def __init__(self, s: Settings, model: str | None = None):
        LLM.__init__(self, s, model or require(s.azure_openai_chat_deployment, "CAIRN_AZURE_OPENAI_CHAT_DEPLOYMENT", "azure"))
        self.endpoint = require(s.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT", "azure").rstrip("/")
        self.api_key = require(s.azure_openai_api_key, "AZURE_OPENAI_API_KEY", "azure")

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        data = post_json(
            f"{self.endpoint}/openai/deployments/{self.model}/chat/completions",
            self._payload(system, user, max_tokens),
            headers={"api-key": self.api_key},
            params={"api-version": self.s.azure_openai_api_version},
            timeout=self.s.http_timeout_s,
            provider="azure",
        )
        return data["choices"][0]["message"].get("content") or ""


class AnthropicLLM(LLM):
    provider = "anthropic"

    def __init__(self, s: Settings, model: str = "claude-sonnet-4-5"):
        super().__init__(s, model)
        self.api_key = require(s.anthropic_api_key, "ANTHROPIC_API_KEY", "anthropic")

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        payload: dict = {
            "model": self.model,
            "max_tokens": max_tokens or self.s.llm_max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": user}],
        }
        if self.s.llm_temperature is not None:
            payload["temperature"] = self.s.llm_temperature
        data = post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            timeout=self.s.http_timeout_s,
            provider="anthropic",
        )
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class GoogleLLM(LLM):
    provider = "google"

    def __init__(self, s: Settings, model: str = "gemini-2.5-flash"):
        super().__init__(s, model)
        self.api_key = require(s.google_api_key, "GOOGLE_API_KEY", "google")

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        gen: dict = {"maxOutputTokens": max_tokens or self.s.llm_max_tokens}
        if self.s.llm_temperature is not None:
            gen["temperature"] = self.s.llm_temperature
        data = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": gen,
            },
            headers={"x-goog-api-key": self.api_key},
            timeout=self.s.http_timeout_s,
            provider="google",
        )
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        return "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []))


class OllamaLLM(LLM):
    provider = "ollama"

    def __init__(self, s: Settings, model: str = "llama3.1"):
        super().__init__(s, model)

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        options: dict = {"num_predict": max_tokens or self.s.llm_max_tokens}
        if self.s.llm_temperature is not None:
            options["temperature"] = self.s.llm_temperature
        data = post_json(
            f"{self.s.ollama_base_url.rstrip('/')}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "options": options,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=max(self.s.http_timeout_s, 180),
            provider="ollama",
        )
        return data.get("message", {}).get("content", "")


def build_llm(s: Settings) -> LLM | None:
    p = s.llm_provider.lower()
    m = s.llm_model
    if p in ("none", ""):
        return None
    if p == "openai":
        return OpenAILLM(s, m or "gpt-4.1-mini")
    if p in ("azure", "azure-openai"):
        return AzureOpenAILLM(s, m)
    if p in ("anthropic", "claude"):
        return AnthropicLLM(s, m or "claude-sonnet-4-5")
    if p in ("google", "gemini"):
        return GoogleLLM(s, m or "gemini-2.5-flash")
    if p == "ollama":
        return OllamaLLM(s, m or "llama3.1")
    raise ProviderConfigError(f"Unknown LLM provider '{s.llm_provider}'")
