"""Live-view frame plumbing: a web display + latest-frame slot + MJPEG encoder.

Every acquired frame in the scope passes through ``scope.display.show_image()``
(``lifespan_machine_scope.snap3`` line ~192) — live mode, record mode, z-stacks,
and the experiment run all funnel through it.

For this API there is no napari window (the browser is the display), so instead of
the base scope's ``ObjectInSubprocess`` display we give the scope a dedicated
in-process ``WebStreamingDisplay`` (see ``session._build``). It copies each frame
into a ``FrameSink`` (a single-slot latest frame); the ``/live.mjpeg`` endpoint
reads the sink and streams JPEGs. Running in-process means no cross-process frame
shipping and no unused display subprocess is spawned. At ``show_image`` time the
``SharedNDArray`` buffer has already been filled by the camera, so the copy is
valid.
"""

from __future__ import annotations

import threading
from typing import Optional

import cv2
import numpy as np


class FrameSink:
    """Holds the most recent frame as JPEG bytes, with a version counter.

    Thread-safe: ``publish`` is called from the scope's task thread; ``snapshot``
    is read from the server's request threads.
    """

    def __init__(self, max_width: int = 1024, jpeg_quality: int = 80) -> None:
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        self._jpeg: Optional[bytes] = None
        self._version = 0
        # Contrast: auto = per-frame min/max stretch (default); manual = fixed
        # vmin/vmax in raw camera units (uint16). last_min/last_max report the
        # most recent frame's actual range so the UI can suggest limits.
        self._auto = True
        self._vmin = 0.0
        self._vmax = 65535.0
        self._last_min = 0
        self._last_max = 0

    def set_contrast(self, auto: bool, vmin=None, vmax=None) -> None:
        with self._lock:
            self._auto = bool(auto)
            if vmin is not None:
                self._vmin = float(vmin)
            if vmax is not None:
                self._vmax = float(vmax)

    def get_contrast(self) -> dict:
        with self._lock:
            return {
                "auto": self._auto,
                "min": self._vmin,
                "max": self._vmax,
                "last_min": self._last_min,
                "last_max": self._last_max,
            }

    def publish(self, arr: np.ndarray) -> None:
        """Encode ``arr`` (raw camera frame) to JPEG and store it."""
        try:
            jpeg = self._encode(arr)
        except Exception:
            # Never let a bad frame kill the acquisition task thread.
            return
        with self._lock:
            self._jpeg = jpeg
            self._version += 1

    def snapshot(self) -> tuple[int, Optional[bytes]]:
        with self._lock:
            return self._version, self._jpeg

    # ── encoding ────────────────────────────────────────────────────
    def _encode(self, arr: np.ndarray) -> bytes:
        img = np.asarray(arr)
        # Camera frames are (1, H, W) uint16; squeeze to a single 2D plane.
        img = np.squeeze(img)
        if img.ndim == 3:
            img = img[img.shape[0] // 2]  # middle slice of a stack
        img = np.ascontiguousarray(img)

        # Normalize to 8-bit for display: auto per-frame stretch, or fixed limits.
        img = self._to_uint8(img)

        # Downsample wide frames to keep the stream light.
        h, w = img.shape[:2]
        if w > self.max_width:
            scale = self.max_width / float(w)
            img = cv2.resize(
                img, (self.max_width, int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )

        ok, buf = cv2.imencode(
            ".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        )
        if not ok:
            raise ValueError("cv2.imencode failed")
        return buf.tobytes()

    def _to_uint8(self, img: np.ndarray) -> np.ndarray:
        # Record the true frame range so the UI can suggest manual limits.
        raw_lo, raw_hi = float(img.min()), float(img.max())
        with self._lock:
            self._last_min, self._last_max = int(raw_lo), int(raw_hi)
            auto, vmin, vmax = self._auto, self._vmin, self._vmax

        if img.dtype == np.uint8 and auto:
            return img

        lo, hi = (raw_lo, raw_hi) if auto else (vmin, vmax)
        if hi <= lo:
            return np.zeros(img.shape, dtype=np.uint8)
        scaled = (img.astype(np.float32) - lo) * (255.0 / (hi - lo))
        return scaled.clip(0, 255).astype(np.uint8)


class WebStreamingDisplay:
    """In-process display for the acquisition API scope.

    Implements the small display interface the scope calls
    (``show_image``/``update_image_slice``/``set_displayed_index``/
    ``reset_contrast``/``close``) by publishing frames to a ``FrameSink``. There is
    no napari and no subprocess — the browser's MJPEG stream is the display.
    Installed via ``_init_display`` on the API's scope subclass in
    ``session._build``.
    """

    def __init__(self, sink: FrameSink) -> None:
        self._sink = sink

    def show_image(self, im):
        self._sink.publish(im)

    def update_image_slice(self, im, slicer=None):
        self._sink.publish(im)

    def set_displayed_index(self, axis, idx):
        pass

    def reset_contrast(self, slicer=None):
        pass

    def close(self):
        pass
