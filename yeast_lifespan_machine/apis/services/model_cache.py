"""TTL-bounded cache for fitted survival models.

Stores fitted ``CoxPHModel`` / ``YlmCoxPHModel`` instances keyed by an
opaque token returned to the client. Entries expire after one hour, and
the cache evicts the oldest entries once it reaches its capacity.
"""

import logging
import threading
import uuid
from typing import Any

from cachetools import TTLCache

logger = logging.getLogger(__name__)

DEFAULT_TTL_SECONDS = 3600
DEFAULT_MAX_MODELS = 32


class ModelCache:
    """Thread-safe TTL cache that hands out opaque tokens for stored models."""

    def __init__(
        self,
        maxsize: int = DEFAULT_MAX_MODELS,
        ttl: int = DEFAULT_TTL_SECONDS,
    ) -> None:
        self._cache: TTLCache = TTLCache(maxsize=maxsize, ttl=ttl)
        self._lock = threading.Lock()
        self._maxsize = maxsize
        self._ttl = ttl

    def put(self, model: Any) -> str:
        token = uuid.uuid4().hex
        with self._lock:
            self._cache[token] = model
        logger.debug("Model cache PUT: %s", token[:8])
        return token

    def get(self, token: str) -> Any:
        with self._lock:
            model = self._cache.get(token)
        if model is None:
            raise KeyError(token)
        return model

    def delete(self, token: str) -> bool:
        with self._lock:
            return self._cache.pop(token, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._cache)

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def ttl(self) -> int:
        return self._ttl


model_cache = ModelCache()
