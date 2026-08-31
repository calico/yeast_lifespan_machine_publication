"""Utilities for opening zarr stores locally, over SSH, or from GCS.

When the requested path starts with ``gs://`` it is opened via Google Cloud
Storage using ``gcsfs``.  When it exists on the local filesystem it is opened
directly.  Otherwise, the path is accessed via SSH (SFTP) using ``sshfs`` +
zarr v3's ``FsspecStore``.

Requirements
------------
    zarr >= 3
    fsspec
    sshfs  (pip install sshfs)       # for SSH access
    gcsfs  (pip install gcsfs)       # for GCS access

Example
-------
    >>> from yeast_lifespan_machine.utils.zarr.access import open_zarr_group
    >>> group = open_zarr_group("/path/to/experiment.ome.zarr")
    >>> group = open_zarr_group("gs://bucket/experiment.ome.zarr")
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path

# zarr v3 and sshfs each create their own background event loops.
# asyncssh futures are bound to the loop they were created on, so we must
# force both libraries to share the same loop *before* any SSH connection
# is established.
import zarr.core.sync as _zsync
import fsspec.asyn as _fasync

_fasync.loop[0] = _zsync._get_loop()
_fasync.iothread[0] = _zsync.iothread[0]

warnings.filterwarnings("ignore", message=".*asynchronous.*")

import zarr
from zarr.storage import FsspecStore
from sshfs import SSHFileSystem

logger = logging.getLogger(__name__)

# Default host for SSH-based remote access; replace with your own host.
DEFAULT_SSH_HOST = "example-ssh-host"


def _wrap_with_cache(
    store: FsspecStore, max_size: int | None = None,
) -> zarr.storage.Store:
    """Wrap a remote zarr store with an in-memory ``CacheStore``."""
    from zarr.experimental.cache_store import CacheStore
    from zarr.storage import MemoryStore

    return CacheStore(store=store, cache_store=MemoryStore(), max_size=max_size)


def open_zarr_group(
    path: str | Path,
    ssh_host: str = DEFAULT_SSH_HOST,
    mode: str = "r",
    max_cache_bytes: int = 0,
) -> zarr.Group:
    """Open a zarr group from a local path, GCS URI, or via SSH fallback.

    Parameters
    ----------
    path : str or Path
        Path to a ``.zarr`` directory.  Can be:
        - A ``gs://bucket/...`` URI (opened via GCS / ``gcsfs``)
        - An absolute local path (used directly if it exists)
        - An absolute path that doesn't exist locally (tried over SSH)
    ssh_host : str
        SSH host to try if *path* is not found on the local filesystem.
        Defaults to ``"example-ssh-host"``.
    mode : str
        Zarr open mode (default ``"r"``).
    max_cache_bytes : int
        Maximum size in bytes for an in-memory ``CacheStore`` wrapping
        remote stores.  Chunks larger than this value are not cached.
        Defaults to ``0`` (no caching).

    Returns
    -------
    zarr.Group
    """
    path_str = str(path)
    read_only = mode == "r"

    # ---- GCS backend -----------------------------------------------------
    if path_str.startswith("gs://"):
        logger.info("Opening zarr from GCS: %s", path_str)
        # Use FsspecStore.from_url so the ``gs://`` scheme is split off and
        # ``store.path`` is scheme-less.  Passing a scheme-qualified path to
        # ``FsspecStore(fs=..., path="gs://...")`` breaks ``list_dir`` /
        # ``keys()`` (its prefix-stripping assumes the scheme-less form gcsfs
        # returns), silently dropping group members — which breaks HCS well
        # enumeration.  ``use_listings_cache=False`` keeps listings consistent.
        store = FsspecStore.from_url(
            path_str,
            storage_options={"asynchronous": True, "use_listings_cache": False},
            read_only=read_only,
        )
        if max_cache_bytes > 0:
            store = _wrap_with_cache(store, max_size=max_cache_bytes)
        return zarr.open_group(store, mode=mode)

    # ---- Local backend ---------------------------------------------------
    path = Path(path_str)
    if path.exists():
        logger.info("Opening zarr locally: %s", path)
        return zarr.open_group(path, mode=mode)

    # ---- SSH fallback ----------------------------------------------------
    logger.info(
        "'%s' not found locally — trying ssh://%s%s", path, ssh_host, path
    )
    fs = SSHFileSystem(ssh_host)
    store = FsspecStore(fs=fs, path=str(path), read_only=read_only)
    if max_cache_bytes is not None:
        store = _wrap_with_cache(store, max_size=max_cache_bytes)
    return zarr.open_group(store, mode=mode)


# ---------------------------------------------------------------------------
# Backward-compatible 7-D image reader (old single-array ↔ new OME-HCS plate)
# ---------------------------------------------------------------------------
#
# Two on-disk layouts exist:
#   * legacy   — a single multiscale array at ``root[str(level)]`` with shape
#                ``(M, P_per_M, T, Z, C, Y, X)``.
#   * HCS      — an OME-Zarr plate: ``<row>/<col>/<field>/<level>`` groups whose
#                arrays are 5-D ``(T, C, Z, Y, X)``; the full frame is field
#                ``"0"``, row = µfluidic channel (M), column = position (P_per_M).
#
# ``open_image_reader`` returns an object presenting the SAME numpy-style
# ``[m, p, t, z, c, y, x]`` interface (plus ``.shape`` / ``.dtype``) for both, so
# callers (ImageStore.ZarrImageStore, the dashboard) need not know the format.

import numpy as _np

_HCS_FULL_FRAME_FIELD = "0"


def _plate_metadata(root: "zarr.Group") -> dict | None:
    """Return the OME ``plate`` metadata dict if *root* is an HCS plate."""
    attrs = dict(root.attrs)
    ome = attrs.get("ome")
    if isinstance(ome, dict) and isinstance(ome.get("plate"), dict):
        return ome["plate"]
    if isinstance(attrs.get("plate"), dict):
        return attrs["plate"]
    return None


def _normalise_axis_index(idx, dim_size: int) -> tuple["_np.ndarray", bool]:
    """Turn one axis index into ``(concrete_indices, was_scalar)``."""
    if isinstance(idx, (int, _np.integer)):
        i = int(idx)
        if i < 0:
            i += dim_size
        return _np.array([i]), True
    if isinstance(idx, slice):
        return _np.arange(*idx.indices(dim_size)), False
    return _np.asarray(idx, dtype=int), False


def _split_7d_key(key, shape: tuple) -> tuple[list, list, object, object]:
    """Parse a (≤7)-element key into 5 leading index-lists + (y, x) sub-indices.

    Ellipsis and short keys are padded with full slices, matching numpy.
    """
    if not isinstance(key, tuple):
        key = (key,)
    if any(k is Ellipsis for k in key):
        i = next(j for j, k in enumerate(key) if k is Ellipsis)
        key = key[:i] + (slice(None),) * (7 - (len(key) - 1)) + key[i + 1:]
    if len(key) < 7:
        key = key + (slice(None),) * (7 - len(key))
    if len(key) > 7:
        raise IndexError(f"too many indices ({len(key)}) for 7-D image store")
    file_idx, scalar_flags = [], []
    for i in range(5):
        arr, was_scalar = _normalise_axis_index(key[i], shape[i])
        file_idx.append(arr)
        scalar_flags.append(was_scalar)
    return file_idx, scalar_flags, key[5], key[6]


class _LegacyImageReader:
    """Old layout: a single 7-D array at ``root[str(level)]``."""

    def __init__(self, root: "zarr.Group", level: int):
        self.level = level
        self._array = root[str(level)]
        self.shape = tuple(self._array.shape)  # (M, P_per_M, T, Z, C, Y, X)
        self.dtype = self._array.dtype
        self.format = "legacy"

    def __getitem__(self, key):
        return _np.asarray(self._array[key])


class _HcsImageReader:
    """New layout: OME-HCS plate, presented with the 7-D interface."""

    def __init__(self, root: "zarr.Group", level: int, plate: dict):
        self._root = root
        self.level = level
        self.format = "hcs"
        self._rows = [r["name"] for r in plate.get("rows", [])]
        self._cols = [c["name"] for c in plate.get("columns", [])]
        # Memoise opened field arrays: `root[path]` traverses nested groups and
        # fetches array metadata over the network, so repeated `_field(m, p)`
        # calls (e.g. the dashboard's reverse timepoint scan) would otherwise
        # re-open the same arrays on every access.
        self._field_cache: dict[tuple[int, int], object] = {}

        # Sample the first populated full-frame field for T/C/Z/Y/X + dtype.
        sample = None
        for well in plate.get("wells", []):
            wpath = well.get("path")
            if not wpath:
                continue
            try:
                sample = root[f"{wpath}/{_HCS_FULL_FRAME_FIELD}/{level}"]
                break
            except (KeyError, FileNotFoundError):
                continue
        if sample is None:
            raise FileNotFoundError(
                "No populated full-frame field found in HCS plate "
                f"(level {level})"
            )
        T, C, Z, Y, X = sample.shape  # canonical OME order (t, c, z, y, x)
        self._yx = (int(Y), int(X))
        self.dtype = sample.dtype
        self.shape = (
            len(self._rows), len(self._cols), int(T), int(Z), int(C), int(Y), int(X),
        )

    def _field(self, m: int, p: int):
        """Return the ``(T, C, Z, Y, X)`` array for well (m, p), or None."""
        if not (0 <= m < len(self._rows) and 0 <= p < len(self._cols)):
            return None
        cached = self._field_cache.get((m, p))
        if cached is not None:
            return cached
        path = f"{self._rows[m]}/{self._cols[p]}/{_HCS_FULL_FRAME_FIELD}/{self.level}"
        try:
            field = self._root[path]
        except (KeyError, FileNotFoundError):
            return None
        self._field_cache[(m, p)] = field
        return field

    def __getitem__(self, key):
        file_idx, scalar_flags, y_idx, x_idx = _split_7d_key(key, self.shape)
        m_idx, p_idx, t_idx, z_idx, c_idx = file_idx

        yx_shape = _np.empty(self._yx, dtype=bool)[y_idx, x_idx].shape
        out = _np.zeros(
            (len(m_idx), len(p_idx), len(t_idx), len(z_idx), len(c_idx)) + yx_shape,
            dtype=self.dtype,
        )
        # 7-D output axis order is (M, P, T, Z, C, Y, X); the field array is
        # (T, C, Z, Y, X) — note the Z/C swap when indexing it.
        for a, m in enumerate(m_idx):
            for b, p in enumerate(p_idx):
                field = self._field(int(m), int(p))
                if field is None:
                    continue
                for d, t in enumerate(t_idx):
                    for e, z in enumerate(z_idx):
                        for f, c in enumerate(c_idx):
                            frame = _np.asarray(field[int(t), int(c), int(z)])
                            out[a, b, d, e, f] = frame[y_idx, x_idx]

        squeezed = tuple(
            s for s, scalar in zip(out.shape[:5], scalar_flags) if not scalar
        ) + yx_shape
        return out.reshape(squeezed)


def open_image_reader(
    path: str | Path,
    level: int = 0,
    ssh_host: str = DEFAULT_SSH_HOST,
    max_cache_bytes: int = 0,
):
    """Open an OME-Zarr store as a 7-D ``[m, p, t, z, c, y, x]`` image reader.

    Transparently handles both the legacy single-array layout and the new
    OME-HCS plate layout, exposing a uniform ``.shape`` / ``.dtype`` and numpy
    indexing.  ``level`` selects the pyramid level (0 = full resolution).
    """
    root = open_zarr_group(
        path, ssh_host=ssh_host, mode="r", max_cache_bytes=max_cache_bytes,
    )
    plate = _plate_metadata(root)
    if plate is not None:
        return _HcsImageReader(root, level, plate)
    return _LegacyImageReader(root, level)
