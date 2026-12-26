"""Cache connectors: ``memory`` (per-process) and ``redis`` (Redis, Valkey, ElastiCache, Azure Cache, Memorystore)."""

from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict

from cairn.config import Settings
from cairn.connectors.registry import Registry


class Cache(ABC):
    provider: str = "base"

    @abstractmethod
    def get(self, key: str) -> bytes | None: ...

    @abstractmethod
    def set(self, key: str, value: bytes, ttl_s: int | None = None) -> None: ...

    @abstractmethod
    def delete(self, key: str) -> None: ...

    @abstractmethod
    def incr(self, key: str, ttl_s: int | None = None) -> int:
        """Atomically increment a counter (the TTL is set when the key is created)."""

    @abstractmethod
    def ping(self) -> None: ...

    def close(self) -> None:
        return None


CACHE: Registry[Cache] = Registry("cache")


@CACHE.register("memory", "local")
class MemoryCache(Cache):
    provider = "memory"

    def __init__(self, s: Settings | None = None, max_items: int = 10_000):
        self._d: OrderedDict[str, tuple[bytes | int, float | None]] = OrderedDict()
        self._lock = threading.Lock()
        self.max_items = max_items

    def _live(self, key: str):
        item = self._d.get(key)
        if item is None:
            return None
        if item[1] is not None and item[1] < time.monotonic():
            del self._d[key]
            return None
        self._d.move_to_end(key)
        return item

    def _put(self, key: str, value: bytes | int, ttl_s: int | None) -> None:
        self._d[key] = (value, time.monotonic() + ttl_s if ttl_s else None)
        self._d.move_to_end(key)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    def get(self, key: str) -> bytes | None:
        with self._lock:
            item = self._live(key)
            return None if item is None or not isinstance(item[0], bytes) else item[0]

    def set(self, key: str, value: bytes, ttl_s: int | None = None) -> None:
        with self._lock:
            self._put(key, value, ttl_s)

    def delete(self, key: str) -> None:
        with self._lock:
            self._d.pop(key, None)

    def incr(self, key: str, ttl_s: int | None = None) -> int:
        with self._lock:
            item = self._live(key)
            if item is None:
                self._put(key, 1, ttl_s)
                return 1
            n = int(item[0]) + 1  # type: ignore[arg-type]
            self._d[key] = (n, item[1])
            return n

    def ping(self) -> None:
        return None


@CACHE.register("redis", "valkey")
class RedisCache(Cache):
    provider = "redis"

    def __init__(self, s: Settings):
        import redis

        self.r = redis.Redis.from_url(s.redis_url, socket_timeout=10, socket_connect_timeout=5, health_check_interval=30)
        self.prefix = s.cache_prefix

    def get(self, key: str) -> bytes | None:
        return self.r.get(self.prefix + key)  # type: ignore[return-value]

    def set(self, key: str, value: bytes, ttl_s: int | None = None) -> None:
        self.r.set(self.prefix + key, value, ex=ttl_s or None)

    def delete(self, key: str) -> None:
        self.r.delete(self.prefix + key)

    def incr(self, key: str, ttl_s: int | None = None) -> int:
        k = self.prefix + key
        pipe = self.r.pipeline()
        pipe.incr(k)
        if ttl_s:
            pipe.expire(k, ttl_s, nx=True)
        return int(pipe.execute()[0])

    def ping(self) -> None:
        self.r.ping()

    def close(self) -> None:
        self.r.close()


def build_cache(s: Settings) -> Cache:
    return CACHE.create(s.cache_provider, s)
