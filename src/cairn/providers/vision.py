"""Vision-language models used to transcribe images, charts and diagrams into searchable text."""

from __future__ import annotations

import base64
from abc import ABC, abstractmethod

from cairn.config import Settings
from cairn.connectors.registry import Registry
from cairn.providers.http import post_json, require


class VisionModel(ABC):
    provider: str = "base"

    def __init__(self, s: Settings, model: str):
        self.s = s
        self.model = model

    @property
    def name(self) -> str:
        return f"{self.provider}:{self.model}"

    @abstractmethod
    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        """Return the model's raw text answer for one PNG image."""

    @staticmethod
    def _b64(image_png: bytes) -> str:
        return base64.b64encode(image_png).decode()


class OpenAIVision(VisionModel):
    """OpenAI Chat Completions with image input. Also works with OpenAI-compatible servers
    (vLLM, LM Studio, Ollama's /v1) serving open models such as Qwen2.5-VL via CAIRN_VISION_BASE_URL."""

    provider = "openai"

    def __init__(self, s: Settings, model: str = "gpt-4.1-mini"):
        super().__init__(s, model)
        self.base_url = (s.vision_base_url or s.openai_base_url).rstrip("/")
        key = s.vision_api_key or s.openai_api_key
        # Self-hosted OpenAI-compatible servers often need no key.
        self.api_key = key if s.vision_base_url else require(key, "OPENAI_API_KEY or CAIRN_VISION_API_KEY", "openai vision")

    def _payload(self, image_png: bytes, system: str, prompt: str) -> dict:
        return {
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{self._b64(image_png)}"}},
                    ],
                },
            ],
            "max_tokens": self.s.vision_max_tokens,
            "temperature": 0,
        }

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        data = post_json(
            f"{self.base_url}/chat/completions",
            self._payload(image_png, system, prompt) | {"model": self.model},
            headers=headers,
            timeout=max(self.s.http_timeout_s, 120),
            provider="vision",
        )
        return data["choices"][0]["message"].get("content") or ""


class AzureVision(OpenAIVision):
    provider = "azure"

    def __init__(self, s: Settings, model: str | None = None):
        VisionModel.__init__(self, s, model or require(s.azure_openai_chat_deployment, "CAIRN_VISION_MODEL", "azure vision"))
        self.endpoint = require(s.azure_openai_endpoint, "AZURE_OPENAI_ENDPOINT", "azure").rstrip("/")
        self.api_key = require(s.vision_api_key or s.azure_openai_api_key, "AZURE_OPENAI_API_KEY", "azure")

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        data = post_json(
            f"{self.endpoint}/openai/deployments/{self.model}/chat/completions",
            self._payload(image_png, system, prompt),
            headers={"api-key": self.api_key},
            params={"api-version": self.s.azure_openai_api_version},
            timeout=max(self.s.http_timeout_s, 120),
            provider="azure vision",
        )
        return data["choices"][0]["message"].get("content") or ""


class AnthropicVision(VisionModel):
    provider = "anthropic"

    def __init__(self, s: Settings, model: str = "claude-sonnet-4-5"):
        super().__init__(s, model)
        self.api_key = require(s.vision_api_key or s.anthropic_api_key, "ANTHROPIC_API_KEY", "anthropic vision")

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        data = post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "model": self.model,
                "max_tokens": self.s.vision_max_tokens,
                "temperature": 0,
                "system": system,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": self._b64(image_png)}},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ],
            },
            headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01"},
            timeout=max(self.s.http_timeout_s, 120),
            provider="anthropic vision",
        )
        return "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")


class GoogleVision(VisionModel):
    provider = "google"

    def __init__(self, s: Settings, model: str = "gemini-2.5-flash"):
        super().__init__(s, model)
        self.api_key = require(s.vision_api_key or s.google_api_key, "GOOGLE_API_KEY", "google vision")

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        data = post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {
                "systemInstruction": {"parts": [{"text": system}]},
                "contents": [
                    {"role": "user", "parts": [{"inline_data": {"mime_type": "image/png", "data": self._b64(image_png)}}, {"text": prompt}]}
                ],
                "generationConfig": {"maxOutputTokens": self.s.vision_max_tokens, "temperature": 0},
            },
            headers={"x-goog-api-key": self.api_key},
            timeout=max(self.s.http_timeout_s, 120),
            provider="google vision",
        )
        candidates = data.get("candidates") or []
        if not candidates:
            return ""
        return "".join(p.get("text", "") for p in candidates[0].get("content", {}).get("parts", []))


class OllamaVision(VisionModel):
    provider = "ollama"

    def __init__(self, s: Settings, model: str = "qwen2.5vl"):
        super().__init__(s, model)

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        data = post_json(
            f"{(self.s.vision_base_url or self.s.ollama_base_url).rstrip('/')}/api/chat",
            {
                "model": self.model,
                "stream": False,
                "format": "json",
                "options": {"num_predict": self.s.vision_max_tokens, "temperature": 0},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt, "images": [self._b64(image_png)]},
                ],
            },
            timeout=max(self.s.http_timeout_s, 300),
            provider="ollama vision",
        )
        return data.get("message", {}).get("content", "")


class BedrockVision(VisionModel):
    provider = "bedrock"

    def __init__(self, s: Settings, model: str = "anthropic.claude-3-5-sonnet-20241022-v2:0"):
        from cairn.providers.bedrock import bedrock_client

        super().__init__(s, model)
        self.client = bedrock_client(s)

    def describe(self, image_png: bytes, system: str, prompt: str) -> str:
        from cairn.providers.bedrock import converse

        content = [{"image": {"format": "png", "source": {"bytes": image_png}}}, {"text": prompt}]
        return converse(self.client, self.model, system, content, self.s.vision_max_tokens, 0)


VISION: Registry[VisionModel] = Registry("vision")
VISION.register("openai", "openai-compatible", "vllm", "litellm", "lmstudio")(lambda s: OpenAIVision(s, s.vision_model or "gpt-4.1-mini"))
VISION.register("azure", "azure-openai")(lambda s: AzureVision(s, s.vision_model))
VISION.register("anthropic", "claude")(lambda s: AnthropicVision(s, s.vision_model or "claude-sonnet-4-5"))
VISION.register("google", "gemini")(lambda s: GoogleVision(s, s.vision_model or "gemini-2.5-flash"))
VISION.register("ollama")(lambda s: OllamaVision(s, s.vision_model or "qwen2.5vl"))
VISION.register("bedrock", "aws-bedrock")(lambda s: BedrockVision(s, s.vision_model or "anthropic.claude-3-5-sonnet-20241022-v2:0"))


def build_vision(s: Settings) -> VisionModel | None:
    if (s.vision_provider or "none").lower() in ("none", ""):
        return None
    return VISION.create(s.vision_provider, s)
