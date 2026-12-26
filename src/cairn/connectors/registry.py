"""Plugin registry shared by every connector category.

Built-in connectors register with ``@REGISTRY.register("name", ...)``. Third-party packages add
connectors without touching Cairn by declaring an entry point in the matching group, e.g.::

    [project.entry-points."cairn.vector"]
    milvus = "cairn_milvus:MilvusStore"

The entry-point target is a factory ``(settings, **kwargs) -> connector`` (a class works).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import Any, Generic, TypeVar

from cairn.errors import ProviderConfigError

log = logging.getLogger("cairn.connectors")
T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self, kind: str):
        self.kind = kind
        self.group = f"cairn.{kind}"
        self._factories: dict[str, Callable[..., T]] = {}
        self._loaded_entry_points = False

    def register(self, *names: str) -> Callable[[Callable[..., T]], Callable[..., T]]:
        def deco(factory: Callable[..., T]) -> Callable[..., T]:
            for n in names:
                self._factories[n.lower()] = factory
            return factory

        return deco

    def _load_entry_points(self) -> None:
        if self._loaded_entry_points:
            return
        self._loaded_entry_points = True
        for ep in entry_points(group=self.group):
            if ep.name.lower() in self._factories:
                continue
            try:
                self._factories[ep.name.lower()] = ep.load()
            except Exception:  # a broken plugin must not take the platform down
                log.exception("failed to load %s connector plugin '%s'", self.kind, ep.name)

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._factories)

    def create(self, name: str, *args: Any, **kwargs: Any) -> T:
        key = (name or "").lower()
        if key not in self._factories:
            self._load_entry_points()
        if key not in self._factories:
            raise ProviderConfigError(
                f"unknown {self.kind} connector '{name}'. Available: {', '.join(self.names()) or 'none'}"
            )
        return self._factories[key](*args, **kwargs)
