"""Amazon Bedrock helpers (boto3 ``bedrock-runtime``). Credentials come from the standard AWS chain unless set explicitly."""

from __future__ import annotations

import json
from typing import Any

from cairn.config import Settings
from cairn.providers.http import ProviderConfigError, ProviderError


def bedrock_client(s: Settings) -> Any:
    try:
        import boto3
        from botocore.config import Config
    except ImportError as exc:  # pragma: no cover
        raise ProviderConfigError("the bedrock connector needs `pip install cairn-kb[aws]`") from exc
    return boto3.client(
        "bedrock-runtime",
        region_name=s.bedrock_region or s.aws_region or "us-east-1",
        aws_access_key_id=s.aws_access_key_id,
        aws_secret_access_key=s.aws_secret_access_key,
        config=Config(retries={"max_attempts": 6, "mode": "adaptive"}, read_timeout=max(int(s.http_timeout_s), 120)),
    )


def _wrap(exc: Exception) -> ProviderError:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code", "")
    if code in ("AccessDeniedException", "ValidationException", "ResourceNotFoundException", "UnrecognizedClientException"):
        return ProviderConfigError(f"bedrock: {code}: {exc}")
    return ProviderError(f"bedrock request failed: {exc}")


def invoke_json(client: Any, model_id: str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        res = client.invoke_model(modelId=model_id, body=json.dumps(body), contentType="application/json", accept="application/json")
        return json.loads(res["body"].read())
    except Exception as exc:
        raise _wrap(exc) from exc


def converse(client: Any, model_id: str, system: str, content: list[dict[str, Any]], max_tokens: int, temperature: float | None) -> str:
    cfg: dict[str, Any] = {"maxTokens": max_tokens}
    if temperature is not None:
        cfg["temperature"] = temperature
    try:
        res = client.converse(
            modelId=model_id, system=[{"text": system}], messages=[{"role": "user", "content": content}], inferenceConfig=cfg
        )
    except Exception as exc:
        raise _wrap(exc) from exc
    return "".join(b.get("text", "") for b in res.get("output", {}).get("message", {}).get("content", []))
