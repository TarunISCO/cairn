from __future__ import annotations

import time
from typing import Any

import httpx

from cairn.errors import ProviderConfigError, ProviderError

__all__ = ["ProviderConfigError", "ProviderError", "post_json", "require"]


_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


def post_json(
    url: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    timeout: float = 60.0,
    retries: int = 3,
    provider: str = "provider",
) -> dict[str, Any]:
    """POST JSON with exponential backoff on transient failures. Never includes credentials in errors."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            resp = httpx.post(url, json=payload, headers=headers, params=params, timeout=timeout)
            if resp.status_code in _RETRY_STATUS and attempt < retries:
                retry_after = resp.headers.get("retry-after")
                delay = float(retry_after) if retry_after and retry_after.replace(".", "", 1).isdigit() else 2**attempt
                time.sleep(min(delay, 30))
                continue
            if resp.status_code >= 400:
                raise ProviderError(f"{provider} request failed: HTTP {resp.status_code}: {resp.text[:500]}")
            return resp.json()
        except (httpx.TransportError, httpx.TimeoutException) as exc:
            last = exc
            if attempt < retries:
                time.sleep(2**attempt)
                continue
    raise ProviderError(f"{provider} request failed after {retries + 1} attempts: {last}")


def require(value: str | None, name: str, provider: str) -> str:
    if not value:
        raise ProviderConfigError(f"{provider} provider requires {name} to be configured")
    return value
