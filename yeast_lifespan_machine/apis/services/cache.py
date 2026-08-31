"""
Two-layer caching for lifespan data and fitted survival curves.

Layer 1 — Observation cache:
    Caches per-channel lifespan prediction DataFrames keyed by
    (experiment, channel, processor_version, cv_version).
    This avoids repeated DB queries for the same data.

Layer 2 — Curve cache:
    Caches fitted KM/NA curve output keyed by a hash of the full
    request (selected channels + all plot settings). Makes repeated
    or shared-link loads instant.
"""

import hashlib
import json
import logging
from typing import Any

from cachetools import TTLCache

logger = logging.getLogger(__name__)

# Default TTL: 1 hour
DEFAULT_TTL = 3600

# Max entries per cache
OBSERVATION_CACHE_MAX = 4096
CURVE_CACHE_MAX = 512


class ObservationCache:
    """Layer 1: caches raw lifespan DataFrames per channel/version."""

    def __init__(
        self, maxsize: int = OBSERVATION_CACHE_MAX, ttl: int = DEFAULT_TTL
    ):
        self._cache: TTLCache = TTLCache(maxsize=maxsize, ttl=ttl)

    def key(
        self,
        experiment: str,
        channel: int,
        processor_version: int,
        cv_version: float,
    ) -> tuple:
        return (experiment, int(channel), int(processor_version), float(cv_version))

    def get(
        self,
        experiment: str,
        channel: int,
        processor_version: int,
        cv_version: float,
    ) -> Any | None:
        k = self.key(experiment, channel, processor_version, cv_version)
        result = self._cache.get(k)
        if result is not None:
            logger.debug("Observation cache HIT: %s", k)
        return result

    def put(
        self,
        experiment: str,
        channel: int,
        processor_version: int,
        cv_version: float,
        df: Any,
    ) -> None:
        k = self.key(experiment, channel, processor_version, cv_version)
        self._cache[k] = df
        logger.debug("Observation cache PUT: %s", k)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("Observation cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


class CurveCache:
    """Layer 2: caches fitted survival curve data keyed by request hash."""

    def __init__(self, maxsize: int = CURVE_CACHE_MAX, ttl: int = DEFAULT_TTL):
        self._cache: TTLCache = TTLCache(maxsize=maxsize, ttl=ttl)

    @staticmethod
    def _make_key(
        channel_keys: list[tuple],
        metric: str,
        split_by: list[str],
        plot_type: str,
        event_type: str,
        nonevent_handling: str,
        score_threshold: float,
    ) -> str:
        """Build a deterministic hash from all parameters that affect the curve."""
        payload = json.dumps(
            {
                "channels": sorted(
                    [list(k) for k in channel_keys],
                    key=lambda x: (str(x[0]), x[1]),
                ),
                "metric": metric,
                "split_by": sorted(split_by),
                "plot_type": plot_type,
                "event_type": event_type,
                "nonevent_handling": nonevent_handling,
                "score_threshold": score_threshold,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()

    def get(
        self,
        channel_keys: list[tuple],
        metric: str,
        split_by: list[str],
        plot_type: str,
        event_type: str,
        nonevent_handling: str,
        score_threshold: float,
    ) -> Any | None:
        k = self._make_key(
            channel_keys, metric, split_by, plot_type,
            event_type, nonevent_handling, score_threshold,
        )
        result = self._cache.get(k)
        if result is not None:
            logger.debug("Curve cache HIT: %s", k[:12])
        return result

    def put(
        self,
        channel_keys: list[tuple],
        metric: str,
        split_by: list[str],
        plot_type: str,
        event_type: str,
        nonevent_handling: str,
        score_threshold: float,
        curves: Any,
    ) -> None:
        k = self._make_key(
            channel_keys, metric, split_by, plot_type,
            event_type, nonevent_handling, score_threshold,
        )
        self._cache[k] = curves
        logger.debug("Curve cache PUT: %s", k[:12])

    def clear(self) -> None:
        self._cache.clear()
        logger.info("Curve cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


# Module-level singletons
observation_cache = ObservationCache()
curve_cache = CurveCache()
