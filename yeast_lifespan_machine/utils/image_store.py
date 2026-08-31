"""Unified 7-D image access for yeast lifespan machine experiments.

Provides a numpy-style ``[m, p, t, z, c, y, x]`` interface that
transparently loads images from local TIFFs, cloud-stored TIFFs (via
*gcsfs*), or OME-Zarr arrays.

Example
-------
>>> from yeast_lifespan_machine.utils.image_store import ImageStore
>>> store = ImageStore.from_experiment("20240814_ScTrajectoriesSingleAddbacks")
>>> img = store[0, 4, 10, 0, 0, :, :]        # single 2D plane
>>> stack = store[0, 4, 10, :, 0, :, :]       # z-stack
>>> timelapse = store[0, 4, :10, 0, 0, :, :]  # first 10 timepoints
"""

from __future__ import annotations

import logging
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

# Synchronise zarr / fsspec event loops before any gcsfs usage.
# zarr_access applies this fix at import time; importing it here
# ensures the loops are aligned before _find_zarr creates a GCSFileSystem.
import yeast_lifespan_machine.utils.zarr.access  # noqa: F401

from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.utils import tifffile

logger = logging.getLogger(__name__)

POSITIONS_PER_CHANNEL = 9
IMAGE_SHAPE = (2048, 2048)
DTYPE = np.uint16

_defaults = config.CONFIG

# ── bucket lists ──────────────────────────────────────────────────────────
# Generic placeholder buckets. Replace with your own GCS buckets, or override
# them via config.json (RAW_IMAGES_BUCKET / ZARR_BUCKETS / GCS_BACKUP_BUCKETS).

RAW_IMAGES_BUCKET = "example-raw-images-bucket"
ZARR_BUCKETS = _defaults.get("ZARR_BUCKETS") or ["example-ylm-zarr-bucket"]


def _default_raw_buckets() -> list[str]:
    """Ordered bucket list: the primary raw-images bucket first, then any
    archived/backup buckets from config."""
    primary = _defaults.get("RAW_IMAGES_BUCKET") or RAW_IMAGES_BUCKET
    archived = _defaults.get("GCS_BACKUP_BUCKETS", [])
    return [primary] + [b for b in archived if b != primary]


# Default host for SSH-based remote data access. Override via the SSH_HOST config
# key; the placeholder below is not a real host.
DEFAULT_SSH_HOST = _defaults.get("SSH_HOST") or "example-ssh-host"


class _SSHState:
    """Cached SSH reachability so we don't repeatedly fail."""

    def __init__(self, host: str, raw_dir: str):
        self.host = host
        self.raw_dir = raw_dir
        self._reachable: bool | None = None  # None = untested
        self._sshfs = None

    @property
    def reachable(self) -> bool:
        if self._reachable is None:
            self._reachable = self._check_reachable()
        return self._reachable

    def _check_reachable(self) -> bool:
        """Ping then SSH to verify host is available."""
        # Quick ping check (1 packet, 2s timeout)
        try:
            subprocess.run(
                ["ping", "-c", "1", "-W", "2", self.host],
                capture_output=True,
                timeout=3,
            )
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.info("SSH host %s not pingable", self.host)
            return False

        # Verify SSH connectivity
        try:
            result = subprocess.run(
                ["ssh", "-o", "ConnectTimeout=3", "-o", "BatchMode=yes",
                 self.host, "echo ok"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode != 0:
                logger.info("SSH to %s failed: %s", self.host, result.stderr.strip())
                return False
        except (subprocess.TimeoutExpired, FileNotFoundError):
            logger.info("SSH to %s timed out", self.host)
            return False

        logger.info("SSH host %s is reachable", self.host)
        return True

    def get_sshfs(self):
        if self._sshfs is None:
            from sshfs import SSHFileSystem
            self._sshfs = SSHFileSystem(self.host)
        return self._sshfs

    def file_exists(self, remote_path: str) -> bool:
        try:
            return self.get_sshfs().exists(remote_path)
        except Exception:
            self._reachable = False
            return False

    def read_file(self, remote_path: str) -> bytes:
        with self.get_sshfs().open(remote_path, "rb") as f:
            return f.read()


def _find_zarr(experiment_name: str) -> str | None:
    """Check the known zarr buckets for ``{experiment_name}.ome.zarr``."""
    import gcsfs

    fs = gcsfs.GCSFileSystem()
    for bucket in ZARR_BUCKETS:
        path = f"{bucket}/{experiment_name}.ome.zarr"
        if fs.exists(path):
            logger.info("Found zarr store at gs://%s", path)
            return f"gs://{path}"
    return None


# ── file-naming template (matches the old ImagePaths convention) ──────────

_IMG_TEMPLATE = (
    "Pos{position:02d}_Channel-{channel:02d}"
    "_Position-{channel_position:d}_c{channel_name}"
    "_t{t:03d}_z{z:d}.tif"
)


def _img_filename(pos_idx: int, t_idx: int, z_idx: int, channel_name: str) -> str:
    """Build the TIFF filename for a single raw image."""
    return _IMG_TEMPLATE.format(
        position=pos_idx,
        channel=1 + pos_idx // POSITIONS_PER_CHANNEL,
        channel_position=pos_idx % POSITIONS_PER_CHANNEL,
        channel_name=channel_name,
        t=t_idx,
        z=z_idx,
    )


def _img_relative_path(
    experiment_name: str,
    pos_idx: int,
    t_idx: int,
    z_idx: int,
    channel_name: str,
) -> str:
    """Return the path relative to the raw-images root."""
    fname = _img_filename(pos_idx, t_idx, z_idx, channel_name)
    return os.path.join(experiment_name, "data", f"Pos{pos_idx:02d}", fname)


# ── index helpers ─────────────────────────────────────────────────────────

def _normalise_index(idx: Any, dim_size: int) -> tuple[np.ndarray, bool]:
    """Convert an index element to an array of concrete integer positions.

    Returns ``(indices_array, was_scalar)`` so the caller can decide
    whether to squeeze that dimension out of the result.
    """
    if isinstance(idx, (int, np.integer)):
        if idx < 0:
            idx += dim_size
        return np.array([int(idx)]), True
    if isinstance(idx, slice):
        return np.arange(*idx.indices(dim_size)), False
    if isinstance(idx, (list, np.ndarray)):
        return np.asarray(idx, dtype=int), False
    raise TypeError(f"Unsupported index type: {type(idx)}")


def _parse_index(
    key: tuple,
    shape: tuple[int, ...],
) -> tuple[list[np.ndarray], list[bool], tuple | None]:
    """Parse a 5-7 element index tuple against a 7-D shape.

    Returns
    -------
    file_indices : list[np.ndarray]
        Concrete indices for M, P, T, Z, C (length 5).
    scalar_flags : list[bool]
        Whether each of the 5 file dimensions was given as a scalar.
    yx_index : tuple | None
        Remaining (y, x) index elements, or *None* if not supplied.
    """
    if not isinstance(key, tuple):
        key = (key,)

    n = len(key)
    if n < 5:
        # Pad with full-slice for any unspecified trailing dims
        key = key + (slice(None),) * (7 - n)
        n = 7
    if n > 7:
        raise IndexError(f"Too many indices ({n}) for 7-D array")

    file_indices: list[np.ndarray] = []
    scalar_flags: list[bool] = []
    for i in range(5):
        arr, was_scalar = _normalise_index(key[i], shape[i])
        file_indices.append(arr)
        scalar_flags.append(was_scalar)

    yx_index = key[5:] if n > 5 else None
    return file_indices, scalar_flags, yx_index


def _output_shape(
    file_indices: list[np.ndarray],
    scalar_flags: list[bool],
    single_image_shape: tuple[int, int],
    yx_index: tuple | None,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Compute the full and squeezed output shapes.

    Returns ``(full_shape, squeezed_shape)`` where *full_shape* always
    has 7 elements and *squeezed_shape* has scalar dimensions removed.
    """
    # Determine the y/x portion of the shape
    if yx_index is not None:
        probe = np.empty(single_image_shape, dtype=bool)
        yx_shape = probe[yx_index].shape
    else:
        yx_shape = single_image_shape

    full = tuple(len(fi) for fi in file_indices) + yx_shape
    squeezed = tuple(
        s for s, scalar in zip(full[:5], scalar_flags) if not scalar
    ) + yx_shape
    return full, squeezed


# ── ImageStore base ───────────────────────────────────────────────────────

class ImageStore:
    """Unified 7-D image store (abstract base).

    Subclasses must implement ``_load_image`` and set ``shape``.
    """

    shape: tuple[int, int, int, int, int, int, int]  # M, P, T, Z, C, Y, X
    dtype: np.dtype = DTYPE

    @classmethod
    def from_experiment(
        cls,
        experiment_name: str,
        source: str = "auto",
        zarr_path: str | None = None,
        zarr_level: int = 0,
        raw_dir: str | None = None,
        gcs_buckets: list[str] | None = None,
        ssh_host: str | None = DEFAULT_SSH_HOST,
        num_threads: int = 4,
        experiment_config: Any | None = None,
    ) -> ImageStore:
        """Create an ImageStore, auto-detecting the best backend.

        Parameters
        ----------
        experiment_name
            Name of the experiment (e.g. ``"20240814_ScTrajectories..."``).
        source
            ``"auto"`` tries zarr first then tiff.
            ``"zarr"`` or ``"tiff"`` forces a specific backend.
        zarr_path
            Explicit zarr store path (local or ``gs://``).
        zarr_level
            Pyramid level for zarr (0 = full res, 1 = 8× downsampled).
        raw_dir
            Override the default local raw-images directory.
        gcs_buckets
            Override the default list of GCS backup buckets to search.
        ssh_host
            SSH host to try for LAN access (set to ``None`` to disable).
        num_threads
            Max concurrent image loads for the tiff backend.
        experiment_config
            Optional pre-fetched ``ExperimentConfig`` instance.
        """
        if zarr_path is None and source in ("zarr", "auto"):
            zarr_path = _find_zarr(experiment_name)

        if zarr_path is not None and source in ("zarr", "auto"):
            return ZarrImageStore(zarr_path, level=zarr_level)

        if source == "zarr":
            raise ValueError(
                f"source='zarr' but no zarr store found for {experiment_name}"
            )

        return TiffImageStore(
            experiment_name,
            raw_dir=raw_dir,
            gcs_buckets=gcs_buckets,
            ssh_host=ssh_host,
            num_threads=num_threads,
            experiment_config=experiment_config,
        )

    def __getitem__(self, key):
        raise NotImplementedError


# ── TiffImageStore ────────────────────────────────────────────────────────

class TiffImageStore(ImageStore):
    """Load individual TIFF files with local-first, GCS-fallback access.

    Dimensions: ``(M, P_per_M, T, Z, C, Y, X)`` where
    ``M`` = microfluidics channels, ``P_per_M`` = positions per channel
    (typically 9).
    """

    def __init__(
        self,
        experiment_name: str,
        raw_dir: str | None = None,
        gcs_buckets: list[str] | None = None,
        ssh_host: str | None = DEFAULT_SSH_HOST,
        ssh_raw_dir: str | None = None,
        num_threads: int = 4,
        experiment_config: Any | None = None,
    ):
        self.experiment_name = experiment_name
        self.raw_dir = raw_dir or _defaults.get("RAW_IMAGES_DIR")
        self.gcs_buckets = gcs_buckets or _default_raw_buckets()
        self.num_threads = num_threads
        self._experiment_config = experiment_config
        self._gcsfs = None
        self._cached_bucket: str | None = None

        # SSH state (set ssh_host=None to disable)
        ssh_raw = ssh_raw_dir or _defaults.get("RAW_IMAGES_DIR")
        self._ssh: _SSHState | None = (
            _SSHState(ssh_host, ssh_raw) if ssh_host else None
        )

        # Resolve shape from experiment config
        ec = self._get_experiment_config()
        num_p, num_z, num_c, num_t = (
            ec.num_positions,
            ec.num_z_planes,
            ec.num_channels,
            ec.num_timepoints,
        )
        if not all((num_p, num_z, num_c, num_t)):
            s = ec.get_img_to_bool().shape  # (P, Z, C, T)
            num_p, num_z, num_c, num_t = s

        num_m = math.ceil(num_p / POSITIONS_PER_CHANNEL)
        self.shape = (num_m, POSITIONS_PER_CHANNEL, num_t, num_z, num_c, *IMAGE_SHAPE)
        self._channel_names: list[tuple[int, str]] | None = None
        self._img_to_bool: np.ndarray | None = None

    def _get_experiment_config(self):
        if self._experiment_config is None:
            import yeast_lifespan_machine as ylm

            self._experiment_config = ylm.db.models.ExperimentConfig.objects.get(
                name=self.experiment_name,
            )
        return self._experiment_config

    @property
    def channel_names(self) -> list[tuple[int, str]]:
        if self._channel_names is None:
            self._channel_names = self._get_experiment_config().get_img_names()
        return self._channel_names

    @property
    def img_to_bool(self) -> np.ndarray:
        if self._img_to_bool is None:
            self._img_to_bool = self._get_experiment_config().get_img_to_bool()
        return self._img_to_bool

    @property
    def metadata(self) -> dict:
        ec = self._get_experiment_config()
        return {
            "camera_rotation": ec.scope.camera_rotation,
            "pixel_size": ec.scope.pixel_size,
            "acquired_on": ec.scope.name,
        }

    # ── GCS helpers ───────────────────────────────────────────────────────

    def _get_gcsfs(self):
        if self._gcsfs is None:
            import gcsfs

            self._gcsfs = gcsfs.GCSFileSystem()
        return self._gcsfs

    def _find_bucket(self, rel_path: str) -> str | None:
        """Find which GCS bucket contains *rel_path*, with caching."""
        if self._cached_bucket is not None:
            gcs_path = f"{self._cached_bucket}/{rel_path}"
            if self._get_gcsfs().exists(gcs_path):
                return self._cached_bucket
        for bucket in self.gcs_buckets:
            if bucket == self._cached_bucket:
                continue
            gcs_path = f"{bucket}/{rel_path}"
            if self._get_gcsfs().exists(gcs_path):
                self._cached_bucket = bucket
                logger.info("Found experiment in bucket: %s", bucket)
                return bucket
        return None

    # ── single image load ─────────────────────────────────────────────────

    def _read_tiff(self, file_or_bytes) -> np.ndarray:
        """Read a TIFF from a path, file object, or raw bytes."""
        return tifffile.imread(file_or_bytes).squeeze()[
            :IMAGE_SHAPE[0], :IMAGE_SHAPE[1]
        ]

    def _load_single(self, m: int, p: int, t: int, z: int, c: int) -> np.ndarray:
        """Load one 2-D TIFF image, trying local → SSH → GCS."""
        pos_idx = m * POSITIONS_PER_CHANNEL + p
        c_name = self.channel_names[c][1]
        rel_path = _img_relative_path(self.experiment_name, pos_idx, t, z, c_name)

        # 1. Try local filesystem
        local_path = os.path.join(self.raw_dir, rel_path)
        if os.path.exists(local_path):
            return self._read_tiff(local_path)

        # 2. Try SSH (fast LAN transfer, skipped if host unreachable)
        if self._ssh is not None and self._ssh.reachable:
            remote_path = os.path.join(self._ssh.raw_dir, rel_path)
            if self._ssh.file_exists(remote_path):
                import io
                data = self._ssh.read_file(remote_path)
                return self._read_tiff(io.BytesIO(data))

        # 3. Try GCS buckets
        if self.gcs_buckets:
            bucket = self._find_bucket(rel_path)
            if bucket is not None:
                gcs_path = f"{bucket}/{rel_path}"
                with self._get_gcsfs().open(gcs_path, "rb") as f:
                    return self._read_tiff(f)

        logger.warning("Image not found: %s", rel_path)
        return np.zeros(IMAGE_SHAPE, dtype=DTYPE)

    # ── __getitem__ ───────────────────────────────────────────────────────

    def __getitem__(self, key):
        file_indices, scalar_flags, yx_index = _parse_index(key, self.shape)
        full_shape, squeezed_shape = _output_shape(
            file_indices, scalar_flags, IMAGE_SHAPE, yx_index,
        )

        m_idxs, p_idxs, t_idxs, z_idxs, c_idxs = file_indices

        # Build list of (flat_output_index, m, p, t, z, c) jobs
        jobs: list[tuple[int, int, int, int, int, int]] = []
        i = 0
        for m in m_idxs:
            for p in p_idxs:
                for t in t_idxs:
                    for z in z_idxs:
                        for c in c_idxs:
                            jobs.append((i, int(m), int(p), int(t), int(z), int(c)))
                            i += 1

        # Allocate output
        n_images = len(jobs)
        if yx_index is not None:
            probe = np.empty(IMAGE_SHAPE, dtype=bool)
            yx_shape = probe[yx_index].shape
        else:
            yx_shape = IMAGE_SHAPE

        result = np.empty((n_images,) + yx_shape, dtype=DTYPE)

        def _load_job(job):
            idx, m, p, t, z, c = job
            img = self._load_single(m, p, t, z, c)
            if yx_index is not None:
                img = img[yx_index]
            result[idx] = img

        if n_images == 0:
            raise IndexError(
                f"Index {key!r} selects zero images from a store of shape "
                f"{self.shape}; check that the requested indexes are in range."
            )
        if n_images == 1:
            _load_job(jobs[0])
        else:
            with ThreadPoolExecutor(max_workers=min(self.num_threads, n_images)) as pool:
                list(pool.map(_load_job, jobs))

        return result.reshape(squeezed_shape)


# ── ZarrImageStore ────────────────────────────────────────────────────────

class ZarrImageStore(ImageStore):
    """Wrap an OME-Zarr array with the 7-D ``[m, p, t, z, c, y, x]`` interface.

    Parameters
    ----------
    zarr_path
        Path to the ``.ome.zarr`` store (local, ``gs://``, or SSH path).
    level
        Pyramid level to read (0 = full resolution, 1 = 8× downsampled, …).
    max_cache_bytes
        Passed to ``open_zarr_group`` for optional in-memory caching.
    """

    def __init__(
        self,
        zarr_path: str | Path,
        level: int = 0,
        max_cache_bytes: int = 0,
    ):
        from yeast_lifespan_machine.utils.zarr.access import open_image_reader

        self.zarr_path = str(zarr_path)
        self.level = level
        # open_image_reader presents the 7-D (M, P_per_M, T, Z, C, Y, X)
        # interface for BOTH the legacy single-array layout and the new
        # OME-HCS plate layout, so this store works with either on disk.
        self._reader = open_image_reader(
            self.zarr_path, level=level, max_cache_bytes=max_cache_bytes,
        )
        self.shape = self._reader.shape  # (M, P_per_M, T, Z, C, Y, X)
        self.dtype = self._reader.dtype

    def __getitem__(self, key):
        return np.asarray(self._reader[key])
