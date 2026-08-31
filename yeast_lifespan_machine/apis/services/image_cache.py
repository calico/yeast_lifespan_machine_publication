"""
Image caching and JPEG encoding for the viewer API.

Catcher images (TCZYX ndarrays) are cached in an LRU cache to avoid
repeated cloud/disk loads. Experiment ImageLoader instances are cached
separately since they lazy-load per-frame and are lightweight.
"""

import io
import logging
from typing import Any

import cv2
import numpy as np
from cachetools import LRUCache

logger = logging.getLogger(__name__)

# Max cached catcher images (~50-500 MB each)
CATCHER_CACHE_MAX = 12

# Max cached experiment ImageLoader instances
EXPERIMENT_LOADER_CACHE_MAX = 4

# Max cached ImageStore instances (keyed by (experiment_name, level))
IMAGE_STORE_CACHE_MAX = 4


class CatcherImageCache:
    """LRU cache for catcher TCZYX image arrays."""

    def __init__(self, maxsize: int = CATCHER_CACHE_MAX):
        self._cache: LRUCache = LRUCache(maxsize=maxsize)

    def get(self, catcher_id: int) -> Any | None:
        result = self._cache.get(catcher_id)
        if result is not None:
            logger.debug("Catcher image cache HIT: %d", catcher_id)
        return result

    def put(self, catcher_id: int, image: Any) -> None:
        self._cache[catcher_id] = image
        logger.debug("Catcher image cache PUT: %d", catcher_id)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("Catcher image cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


class ExperimentLoaderCache:
    """LRU cache for experiment ImageLoader instances."""

    def __init__(self, maxsize: int = EXPERIMENT_LOADER_CACHE_MAX):
        self._cache: LRUCache = LRUCache(maxsize=maxsize)

    def get(self, experiment_name: str) -> Any | None:
        result = self._cache.get(experiment_name)
        if result is not None:
            logger.debug("Experiment loader cache HIT: %s", experiment_name)
        return result

    def put(self, experiment_name: str, loader: Any) -> None:
        self._cache[experiment_name] = loader
        logger.debug("Experiment loader cache PUT: %s", experiment_name)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("Experiment loader cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


def encode_frame_as_jpeg(
    image_2d: np.ndarray,
    brightness_max: int | None = None,
    quality: int = 90,
) -> io.BytesIO:
    """Encode a 2D image array as JPEG bytes.

    Args:
        image_2d: 2D numpy array (any dtype).
        brightness_max: Clip pixel values to this maximum before scaling
            to uint8. If None, uses the dtype max (255 for uint8, 65535
            for uint16).
        quality: JPEG quality (0-100).

    Returns:
        BytesIO containing the JPEG data.
    """
    img = image_2d.astype(np.float32)

    if brightness_max is not None and brightness_max == 0:
        # Auto-contrast: scale to frame's actual max value
        brightness_max = max(1, int(img.max()))
    elif brightness_max is None:
        if image_2d.dtype == np.uint8:
            brightness_max = 255
        else:
            brightness_max = 65535
    else:
        brightness_max = max(1, int(brightness_max))
    img = np.clip(img, 0, brightness_max)
    img = (img / brightness_max * 255).astype(np.uint8)

    _, encoded = cv2.imencode(
        ".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


class ImageStoreCache:
    """LRU cache for ImageStore instances, keyed by (experiment_name, level)."""

    def __init__(self, maxsize: int = IMAGE_STORE_CACHE_MAX):
        self._cache: LRUCache = LRUCache(maxsize=maxsize)

    def get(self, experiment_name: str, level: int = 0) -> Any | None:
        key = (experiment_name, level)
        result = self._cache.get(key)
        if result is not None:
            logger.debug("ImageStore cache HIT: %s level=%d", experiment_name, level)
        return result

    def put(self, experiment_name: str, level: int, store: Any) -> None:
        self._cache[(experiment_name, level)] = store
        logger.debug("ImageStore cache PUT: %s level=%d", experiment_name, level)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("ImageStore cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


class ImgToBoolCache:
    """LRU cache for experiment img_to_bool arrays (small, shape: Pos,Z,C,T)."""

    def __init__(self, maxsize: int = 32):
        self._cache: LRUCache = LRUCache(maxsize=maxsize)

    def get(self, experiment_name: str) -> Any | None:
        result = self._cache.get(experiment_name)
        if result is not None:
            logger.debug("img_to_bool cache HIT: %s", experiment_name)
        return result

    def put(self, experiment_name: str, arr: Any) -> None:
        self._cache[experiment_name] = arr
        logger.debug("img_to_bool cache PUT: %s", experiment_name)

    def clear(self) -> None:
        self._cache.clear()
        logger.info("img_to_bool cache cleared")

    @property
    def size(self) -> int:
        return len(self._cache)


def encode_grid_as_png(
    grid_2d: np.ndarray,
    colormap: list[tuple[int, int, int]] | None = None,
) -> io.BytesIO:
    """Encode a 2D integer grid as a color PNG image.

    Args:
        grid_2d: 2D array of integer values (e.g. 0, 1, 2).
        colormap: List of (R, G, B) tuples indexed by grid value.
            Defaults to grey/green/dark-green for acquisition status.

    Returns:
        BytesIO containing PNG data.
    """
    if colormap is None:
        colormap = [
            (210, 217, 212),  # 0 — not scheduled
            (93, 179, 119),   # 1 — scheduled, not yet acquired
            (41, 138, 65),    # 2 — acquired
        ]

    rgb = np.zeros((*grid_2d.shape, 3), dtype=np.uint8)
    for val, color in enumerate(colormap):
        mask = grid_2d == val
        rgb[mask] = color

    # PNG for lossless pixel-perfect grid (no JPEG artifacts)
    _, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


# Module-level singletons
catcher_image_cache = CatcherImageCache()
experiment_loader_cache = ExperimentLoaderCache()
image_store_cache = ImageStoreCache()
img_to_bool_cache = ImgToBoolCache()
