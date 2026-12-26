class ProviderError(RuntimeError):
    """A connector / model provider call failed (possibly transient)."""


class ProviderConfigError(ProviderError):
    """A connector / provider is misconfigured; retrying will not help."""
