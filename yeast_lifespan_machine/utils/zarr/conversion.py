"""
Convert a directory of TIFF images into an OME-Zarr (NGFF) High Content
Screening (HCS) plate.

The on-disk layout follows OME-Zarr spec **0.5** (Zarr v3) with the HCS
extension::

    <experiment>.ome.zarr/
      zarr.json                # plate metadata (root group)
      A/                       # row = µFluidic channel
        1/                     # column = position within channel
          zarr.json            # well metadata
          0/                   # field (single field per well today)
            zarr.json          # multiscales + omero metadata
            0/                 # full-resolution array (T, C, Z, Y, X)
            1/                 # 8× downsample (T, C, Z, Y/8, X/8)
        2/0/{0,1}
        ...
      B/1/0/{0,1}
      ...

Mapping
~~~~~~~
=========  ==============================  ============
HCS level  Source                          Count
=========  ==============================  ============
Plate      Chip / experiment               1
Row        µFluidic channel                up to 24 (A–X)
Column     Position within channel         9 ("1"–"9")
Field      (kept free for YX patches)      1 today ("0")
T/C/Z/Y/X  Time / channel / Z / Y / X      per-experiment
=========  ==============================  ============

The field dimension is intentionally left at one full-frame image per well
for now; additional fields (e.g. Y/X-cropped patches) can be added later
under ``<row>/<col>/1``, ``<row>/<col>/2`` ... and appended to the well's
``images`` list without restructuring.

Entry points
------------

``create_hcs_plate``
    Create the plate group, all well groups, and empty per-field arrays —
    no image data is written.  Unwritten chunks read back as zeros.

``write_chunk_from_tiffs``
    Read TIFFs for one (well, level, T-chunk) and write them directly into
    an existing per-field array.  Building block for incremental /
    watcher-driven writes.

``convert_tiffs_to_zarr``
    Batch-convert a complete experiment.

Default per-level chunks
~~~~~~~~~~~~~~~~~~~~~~~~
=====  ======  ====================================  ==============================
Level  Factor  Chunk shape (T, C, Z, Y, X)           Optimised for
=====  ======  ====================================  ==============================
0      1×      (16, C, Z, 2048, 2048)                time-series of single fields
1      8×      (1,  C, Z, 256,  256)                 macro view across timepoints
=====  ======  ====================================  ==============================

Padding
~~~~~~~
T is padded per-field to a multiple of the level-0 T chunk size so every
chunk along T is full-sized.  No padding is applied to the M/P dimensions
(those are now the directory hierarchy) or to Y/X.

Usage
-----

**Two-level pyramid** (default chunks)::

    python -m yeast_lifespan_machine.utils.zarr.conversion \\
        --experiment 20260130_ATP \\
        --output /path/to/20260130_ATP.ome.zarr

**Custom chunks**::

    python -m yeast_lifespan_machine.utils.zarr.conversion \\
        --experiment 20260130_ATP \\
        --output /path/to/20260130_ATP.ome.zarr \\
        --level-chunks 1:16,None,None,2048,2048 \\
        --level-chunks 8:1,None,None,256,256

**Quick smoke test** (1 well, 1 T-chunk)::

    python -m yeast_lifespan_machine.utils.zarr.conversion \\
        --experiment 20260130_ATP \\
        --output /tmp/test.ome.zarr \\
        --test --overwrite

**SLURM cluster**::

    python -m yeast_lifespan_machine.utils.zarr.conversion \\
        --experiment 20260130_ATP \\
        --output /path/to/20260130_ATP.ome.zarr \\
        --scheduler slurm --num-workers 40 \\
        --slurm-memory 8G --slurm-cores 1

Requirements (not currently in requirements.txt)::

    pip install "zarr>=3" "ome-zarr>=0.16" dask[array] dask[distributed] tifffile

    # For SLURM cluster support:
    pip install dask-jobqueue
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import time
from typing import Dict, Sequence, Tuple

import dask
import dask.array as da
from dask.base import tokenize
from dask.highlevelgraph import HighLevelGraph
import fsspec
import numpy as np

import zarr
from ome_zarr.writer import (
    write_plate_metadata,
    write_well_metadata,
    write_multiscales_metadata,
)

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import tifffile
from yeast_lifespan_machine.analysis.processor_pipeline.data_access import ImagePaths

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Layout constants
# ---------------------------------------------------------------------------

POSITIONS_PER_MICROFLUIDICS_CHANNEL = 9  # = HCS columns per row
MAX_MICROFLUIDICS_CHANNELS = 24          # = HCS rows; "A".."X"
DEFAULT_FIELD = "0"                      # single field per well today

# 5D chunk specs: (T, C, Z, Y, X) per pyramid level.  Keys are spatial
# downsample factors (1 = full resolution).  ``None`` is resolved to the
# corresponding dimension's full extent at runtime.
DEFAULT_LEVEL_CHUNKS: Dict[int, Tuple[int | None, ...]] = {
    1: (16, None, None, 2048, 2048),  # time-series chunks
    8: (1,  None, None, 256,  256),   # macro view
}


# ---------------------------------------------------------------------------
# Naming helpers
# ---------------------------------------------------------------------------

def _row_name(m_idx: int) -> str:
    """Return HCS row name for µFluidic-channel index ``m_idx`` ("A"-"X")."""
    if m_idx >= MAX_MICROFLUIDICS_CHANNELS:
        raise ValueError(
            f"m_idx={m_idx} exceeds MAX_MICROFLUIDICS_CHANNELS="
            f"{MAX_MICROFLUIDICS_CHANNELS}; HCS row naming only goes to "
            f"'{chr(ord('A') + MAX_MICROFLUIDICS_CHANNELS - 1)}'."
        )
    return chr(ord("A") + m_idx)


def _col_name(p_idx: int) -> str:
    """Return HCS column name for trap-position index ``p_idx`` ("1"-"9")."""
    return str(p_idx + 1)


# ---------------------------------------------------------------------------
# Chunk-shape helpers (5D: T, C, Z, Y, X)
# ---------------------------------------------------------------------------

def resolve_chunks(
    chunks: Tuple[int | None, ...],
    shape: Tuple[int, ...],
) -> Tuple[int, ...]:
    """Replace ``None`` chunk values with the matching dimension size."""
    return tuple(s if c is None else c for c, s in zip(chunks, shape))


def resolve_level_chunks(
    level_chunks: Dict[int, Tuple[int | None, ...]],
    field_shape: Tuple[int, int, int, int, int],
) -> Dict[int, Tuple[int, ...]]:
    """Resolve ``None`` chunk values for every pyramid level.

    Each level's spatial dimensions (Y, X) are scaled by its downsample
    factor before resolution.

    Parameters
    ----------
    field_shape : (T, C, Z, Y, X)
        Full-resolution per-field shape.
    """
    T, C, Z, Y, X = field_shape
    resolved = {}
    for factor, chunks in level_chunks.items():
        level_shape = (T, C, Z, Y // factor, X // factor)
        resolved[factor] = resolve_chunks(chunks, level_shape)
    return resolved


def clamp_chunks(
    chunks: Tuple[int, ...],
    shape: Tuple[int, ...],
) -> Tuple[int, ...]:
    """Clamp each chunk dimension so it does not exceed the array extent."""
    return tuple(min(c, s) for c, s in zip(chunks, shape))


def compute_num_chunks(
    shape: Tuple[int, ...],
    chunks: Tuple[int, ...],
) -> int:
    """Return the total number of chunks for *shape* given *chunks*."""
    return math.prod(math.ceil(s / c) for s, c in zip(shape, chunks))


def _pad_t(extent_t: int, chunk_t: int) -> int:
    """Round T extent up to the nearest multiple of the T chunk size."""
    remainder = extent_t % chunk_t
    return extent_t if remainder == 0 else extent_t + (chunk_t - remainder)


# ---------------------------------------------------------------------------
# Lazy TIFF reader for dask (per-well)
# ---------------------------------------------------------------------------

def _read_chunk(
    paths_3d: np.ndarray,
    t_range: Tuple[int, int],
    z_range: Tuple[int, int],
    c_range: Tuple[int, int],
    img_shape: Tuple[int, int],
    dtype: str,
) -> np.ndarray:
    """Read all TIFFs for one chunk of one field and return a (T,C,Z,Y,X) array.

    Parameters
    ----------
    paths_3d : np.ndarray
        ``(T, Z, C)`` object array of absolute paths (or ``None``) for one well.
    t_range, z_range, c_range : (int, int)
        Half-open ``(start, stop)`` ranges that define this chunk along each
        axis.  Indices are into ``paths_3d``.
    img_shape : (int, int)
        ``(Y, X)`` pixel dimensions.
    dtype : str
        Numpy dtype string.

    Returns
    -------
    np.ndarray
        Array of shape ``(t1-t0, c1-c0, z1-z0, Y, X)``.  Note the C/Z swap
        relative to ``paths_3d``: the OME-Zarr canonical axis order is
        ``(t, c, z, y, x)``.
    """
    t0, t1 = t_range
    z0, z1 = z_range
    c0, c1 = c_range
    Y, X = img_shape
    out = np.zeros((t1 - t0, c1 - c0, z1 - z0, Y, X), dtype=dtype)
    for lt, t in enumerate(range(t0, t1)):
        for lz, z in enumerate(range(z0, z1)):
            for lc, c in enumerate(range(c0, c1)):
                path = paths_3d[t, z, c]
                if path is None:
                    continue
                try:
                    with fsspec.open(path, "rb") as f:
                        img = tifffile.imread(f).squeeze()
                    out[lt, lc, lz] = img[:Y, :X].astype(dtype)
                except FileNotFoundError:
                    pass  # leave as zeros
                except Exception:
                    logger.warning(
                        "Failed to read %s – filling with zeros", path
                    )
    return out


def _resolve_well_paths(
    image_paths: ImagePaths,
    p_abs: int,
    T: int,
    Z: int,
    C: int,
) -> np.ndarray:
    """Build a ``(T, Z, C)`` object array of TIFF paths for one well."""
    paths = np.empty((T, Z, C), dtype=object)
    for t in range(T):
        for z in range(Z):
            for c in range(C):
                paths[t, z, c] = image_paths.get_img_absolute_path(p_abs, t, z, c)
    return paths


def _build_well_dask_array(
    image_paths: ImagePaths,
    p_abs: int,
    field_shape: Tuple[int, int, int, int, int],
    chunks_5d: Tuple[int, ...],
    client=None,
) -> da.Array:
    """Build a 5D ``(T, C, Z, Y, X)`` lazy dask array for one well.

    Parameters
    ----------
    image_paths : ImagePaths
        Path resolver for the experiment.
    p_abs : int
        Absolute position index (``m_idx * P_per_M + p_idx``).
    field_shape : (T, C, Z, Y, X)
        Logical field shape (pre-T-padding).
    chunks_5d : (cT, cC, cZ, cY, cX)
        Level-0 chunk shape used to build the dask graph.
    client : dask.distributed.Client, optional
        If provided, the path array is scattered to all workers once.
    """
    T, C, Z, Y, X = field_shape
    dtype = image_paths.DTYPE

    paths = _resolve_well_paths(image_paths, p_abs, T, Z, C)

    if client is not None:
        [paths_ref] = client.scatter([paths], broadcast=True)
    else:
        paths_ref = paths

    cT, cC, cZ, cY, cX = clamp_chunks(chunks_5d, (T, C, Z, Y, X))
    nct = math.ceil(T / cT)
    ncc = math.ceil(C / cC)
    ncz = math.ceil(Z / cZ)

    token = tokenize(image_paths, p_abs, chunks_5d, id(paths_ref))
    name = f"read-tiff-well-{p_abs}-{token}"

    dsk = {}
    for it in range(nct):
        t0 = it * cT
        t1 = min(t0 + cT, T)
        for ic in range(ncc):
            c0 = ic * cC
            c1 = min(c0 + cC, C)
            for iz in range(ncz):
                z0 = iz * cZ
                z1 = min(z0 + cZ, Z)
                dsk[(name, it, ic, iz, 0, 0)] = (
                    _read_chunk,
                    paths_ref,
                    (t0, t1), (z0, z1), (c0, c1),
                    (Y, X), dtype,
                )

    chunks_along = (
        tuple(min(cT, T - it * cT) for it in range(nct)),
        tuple(min(cC, C - ic * cC) for ic in range(ncc)),
        tuple(min(cZ, Z - iz * cZ) for iz in range(ncz)),
        (Y,),
        (X,),
    )
    graph = HighLevelGraph.from_collections(name, dsk)
    return da.Array(
        graph, name, chunks=chunks_along, dtype=dtype,
        meta=np.empty((0,) * 5, dtype=dtype),
    )


# ---------------------------------------------------------------------------
# Downsampling
# ---------------------------------------------------------------------------

def _downsample(arr: da.Array, factor: int) -> da.Array:
    """Downsample a dask array by *factor* along the last two (Y, X) axes."""
    axes = {arr.ndim - 2: factor, arr.ndim - 1: factor}
    Y, X = arr.shape[-2], arr.shape[-1]
    trim_y = Y % factor
    trim_x = X % factor
    if trim_y or trim_x:
        slices = tuple(slice(None) for _ in range(arr.ndim - 2)) + (
            slice(None, Y - trim_y if trim_y else None),
            slice(None, X - trim_x if trim_x else None),
        )
        arr = arr[slices]
    return da.coarsen(np.mean, arr, axes, trim_excess=True).astype(arr.dtype)


# ---------------------------------------------------------------------------
# OME-Zarr metadata helpers (HCS)
# ---------------------------------------------------------------------------

def _make_axes(time_unit: str = "second") -> list[dict]:
    """OME-Zarr axes for a per-field 5D image (canonical t,c,z,y,x order)."""
    return [
        {"name": "t", "type": "time", "unit": time_unit},
        {"name": "c", "type": "channel"},
        {"name": "z", "type": "space", "unit": "micrometer"},
        {"name": "y", "type": "space", "unit": "micrometer"},
        {"name": "x", "type": "space", "unit": "micrometer"},
    ]


def _make_datasets(
    factors: Sequence[int],
    pixel_size: float,
    z_spacing: float,
    time_step: float,
) -> list[dict]:
    """Build the ``datasets`` list for ``write_multiscales_metadata``.

    Per-level ``coordinateTransformations`` carry a single ``scale`` for
    ``(t, c, z, y, x)``.  Channel scale is always 1 (categorical axis).
    """
    datasets = []
    for level_idx, factor in enumerate(factors):
        datasets.append({
            "path": str(level_idx),
            "coordinateTransformations": [{
                "type": "scale",
                "scale": [
                    time_step,           # t (seconds)
                    1.0,                 # c
                    z_spacing,           # z (µm)
                    pixel_size * factor, # y (µm)
                    pixel_size * factor, # x (µm)
                ],
            }],
        })
    return datasets


def _make_omero(channel_names: list | None, C: int) -> dict | None:
    """Return an OMERO rendering metadata block, or ``None`` if no names."""
    if not channel_names:
        return None
    channels = []
    for entry in channel_names:
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            _, label = entry
        else:
            label = str(entry)
        channels.append({"label": label, "active": True})
    if len(channels) < C:
        # Pad missing channel labels so the omero block matches array shape.
        for i in range(len(channels), C):
            channels.append({"label": f"ch{i}", "active": True})
    return {"channels": channels[:C]}


# ---------------------------------------------------------------------------
# Store helpers
# ---------------------------------------------------------------------------

# fsspec options for gcsfs.  ``use_listings_cache=False`` forces every
# directory listing to hit GCS: the default per-instance ``dircache`` can go
# stale, so objects written earlier in a run (or by a prior run) go missing
# from ``ls``/``keys()`` even though a direct GET finds them.
_GCS_STORAGE_OPTIONS = {"asynchronous": True, "use_listings_cache": False}


def _make_gcs_store(path: str):
    """Build an ``FsspecStore`` for a ``gs://`` URL.

    Must go through ``FsspecStore.from_url`` (not ``FsspecStore(fs=..., path=gs://...)``):
    ``from_url`` splits the scheme off so ``store.path`` is the *scheme-less*
    remainder (``bucket/key/...``).  ``FsspecStore.list_dir`` strips
    ``store.path`` from the paths ``gcsfs._ls`` returns (which are themselves
    scheme-less); if ``store.path`` still carries the ``gs://`` scheme the strip
    silently fails, ``list_dir`` yields full paths, and every group member is
    dropped from ``keys()`` — which corrupts next-field-index computation on
    re-runs.
    """
    return zarr.storage.FsspecStore.from_url(
        path, storage_options=dict(_GCS_STORAGE_OPTIONS),
    )


def _make_store(path: str):
    """Return ``(zarr.Store, resolved_path)`` for *path*.

    Local paths get a ``LocalStore``; ``gs://`` URIs get an
    ``FsspecStore`` backed by ``gcsfs``.
    """
    if path.startswith("gs://"):
        return _make_gcs_store(path), path
    resolved = os.path.abspath(path)
    return zarr.storage.LocalStore(resolved), resolved


def store_exists(path: str) -> bool:
    """Check if a Zarr store exists at the given path (local or GCS)."""
    if path.startswith("gs://"):
        try:
            store = _make_gcs_store(path)
            try:
                zarr.open_group(store, mode="r")
                return True
            except (FileNotFoundError, zarr.errors.GroupNotFoundError):
                return False
        except Exception:
            return False
    return os.path.exists(path)


def _make_compressor(name: str | None, level: int):
    """Instantiate a native zarr v3 compressor codec by name."""
    if name is None or name.lower() == "none":
        return None
    import zarr.codecs

    name_lower = name.lower()
    if name_lower == "zstd":
        return zarr.codecs.ZstdCodec(level=level)
    if name_lower in ("blosc", "blosc-lz4"):
        return zarr.codecs.BloscCodec(cname="lz4", clevel=level)
    if name_lower == "blosc-zstd":
        return zarr.codecs.BloscCodec(cname="zstd", clevel=level)
    if name_lower == "gzip":
        return zarr.codecs.GzipCodec(level=level)
    raise ValueError(
        f"Unknown compressor '{name}'. Try: zstd, blosc, blosc-zstd, gzip"
    )


# ---------------------------------------------------------------------------
# Plate / well / field iteration
# ---------------------------------------------------------------------------

def _iter_wells(M: int, P_per_M: int, P_full: int):
    """Yield ``(m_idx, p_idx, p_abs, row, col)`` for every populated well."""
    for m_idx in range(M):
        row = _row_name(m_idx)
        for p_idx in range(P_per_M):
            p_abs = m_idx * P_per_M + p_idx
            if p_abs >= P_full:
                continue
            yield m_idx, p_idx, p_abs, row, _col_name(p_idx)


def _well_count(M: int, P_per_M: int, P_full: int) -> int:
    return sum(
        1 for m in range(M) for p in range(P_per_M)
        if m * P_per_M + p < P_full
    )


# ---------------------------------------------------------------------------
# Plate creation
# ---------------------------------------------------------------------------

def create_hcs_plate(
    output_path: str,
    experiment_name: str,
    field_shape: Tuple[int, int, int, int, int],
    P_full: int,
    M: int,
    P_per_M: int,
    dtype: str,
    level_chunks: Dict[int, Tuple[int, ...]] | None = None,
    compressor: str = "zstd",
    compressor_level: int = 3,
    overwrite: bool = False,
    channel_names: list | None = None,
    pixel_size: float = 1.0,
    z_spacing: float = 1.0,
    time_step: float = 1.0,
) -> str:
    """Create an empty HCS plate with one field per well and pre-allocated arrays.

    Parameters
    ----------
    output_path : str
        Destination path (local or ``gs://``).
    experiment_name : str
        Name used in the OME plate metadata.
    field_shape : (T, C, Z, Y, X)
        Per-field full-resolution shape (T is pre-padding).
    P_full : int
        Total number of real (acquired) positions across the experiment.
        Wells beyond ``P_full`` are not created.
    M : int
        Number of µFluidic channels (HCS rows).
    P_per_M : int
        Number of positions per channel (HCS columns).
    dtype : str
        Numpy dtype string for arrays.
    level_chunks : dict of {factor: (cT, cC, cZ, cY, cX)}, optional
        Per-level chunk shapes.  Defaults to ``DEFAULT_LEVEL_CHUNKS``.
    compressor, compressor_level : compression configuration.
    overwrite : bool
        Overwrite an existing store at *output_path*.
    channel_names : list, optional
        Channel labels for OME ``omero`` metadata.  May be a list of strings
        or of ``(idx, name)`` tuples.
    pixel_size : float
        Physical pixel size in µm (Y/X).
    z_spacing : float
        Physical Z step in µm.
    time_step : float
        Time between timepoints in seconds.

    Returns
    -------
    str
        Resolved output path.
    """
    if level_chunks is None:
        level_chunks = dict(DEFAULT_LEVEL_CHUNKS)
    level_chunks = resolve_level_chunks(level_chunks, field_shape)

    if M > MAX_MICROFLUIDICS_CHANNELS:
        raise ValueError(
            f"M={M} exceeds MAX_MICROFLUIDICS_CHANNELS={MAX_MICROFLUIDICS_CHANNELS}; "
            "HCS row naming would overflow 'A'-'X'."
        )

    factors = sorted(level_chunks)
    T_full, C, Z, Y, X = field_shape
    cT_lvl0 = level_chunks[factors[0]][0]
    T_padded = _pad_t(T_full, cT_lvl0)

    comp = _make_compressor(compressor, compressor_level)
    store, store_path = _make_store(output_path)
    root = zarr.open_group(store, mode="w" if overwrite else "w-")

    rows = [_row_name(m) for m in range(M)]
    columns = [_col_name(p) for p in range(P_per_M)]
    wells = [
        {"path": f"{row}/{col}", "rowIndex": m_idx, "columnIndex": p_idx}
        for m_idx, p_idx, _, row, col in _iter_wells(M, P_per_M, P_full)
    ]
    acquisitions = [{
        "id": 0,
        "name": experiment_name,
        "maximumfieldcount": 1,
    }]

    write_plate_metadata(
        root,
        rows=rows,
        columns=columns,
        wells=wells,
        name=experiment_name,
        acquisitions=acquisitions,
        field_count=1,
    )

    axes = _make_axes()
    datasets = _make_datasets(factors, pixel_size, z_spacing, time_step)
    omero = _make_omero(channel_names, C)

    n_wells = len(wells)
    logger.info(
        "Creating HCS plate '%s' with %d well(s), %d level(s), "
        "field_shape=(T=%d→%d, C=%d, Z=%d, Y=%d, X=%d)",
        experiment_name, n_wells, len(factors),
        T_full, T_padded, C, Z, Y, X,
    )

    for m_idx, p_idx, _, row, col in _iter_wells(M, P_per_M, P_full):
        well_group = root.require_group(f"{row}/{col}")
        write_well_metadata(
            well_group,
            images=[{"path": DEFAULT_FIELD, "acquisition": 0}],
        )
        field_group = well_group.create_group(DEFAULT_FIELD)

        for level_idx, factor in enumerate(factors):
            lY, lX = Y // factor, X // factor
            level_shape = (T_padded, C, Z, lY, lX)
            chunks = clamp_chunks(level_chunks[factor], level_shape)
            field_group.create_array(
                name=str(level_idx),
                shape=level_shape,
                chunks=chunks,
                dtype=dtype,
                fill_value=0,
                compressors=comp,
                overwrite=overwrite,
            )

        write_multiscales_metadata(
            field_group,
            datasets=datasets,
            axes=axes,
            name=f"{row}/{col}",
        )
        if omero is not None:
            field_group.attrs["omero"] = omero

    logger.info("Empty HCS plate created at %s", store_path)
    return store_path


def append_levels_to_plate(
    output_path: str,
    field_shape: Tuple[int, int, int, int, int],
    P_full: int,
    M: int,
    P_per_M: int,
    dtype: str,
    level_chunks: Dict[int, Tuple[int, ...]],
    compressor: str = "zstd",
    compressor_level: int = 3,
    pixel_size: float = 1.0,
    z_spacing: float = 1.0,
    time_step: float = 1.0,
) -> str:
    """Add new pyramid levels to every field of an existing HCS plate.

    Levels already present in a field are skipped.  Multiscales metadata is
    rebuilt per field to include all levels.
    """
    level_chunks = resolve_level_chunks(level_chunks, field_shape)
    factors = sorted(level_chunks)
    T_full, C, Z, Y, X = field_shape
    cT_lvl0 = level_chunks[factors[0]][0]
    T_padded = _pad_t(T_full, cT_lvl0)

    comp = _make_compressor(compressor, compressor_level)
    store, store_path = _make_store(output_path)
    root = zarr.open_group(store, mode="r+")

    axes = _make_axes()
    datasets = _make_datasets(factors, pixel_size, z_spacing, time_step)

    new_arrays = 0
    for m_idx, p_idx, _, row, col in _iter_wells(M, P_per_M, P_full):
        field_group = root[f"{row}/{col}/{DEFAULT_FIELD}"]
        existing = set(field_group.keys())
        for level_idx, factor in enumerate(factors):
            arr_name = str(level_idx)
            if arr_name in existing:
                continue
            lY, lX = Y // factor, X // factor
            level_shape = (T_padded, C, Z, lY, lX)
            chunks = clamp_chunks(level_chunks[factor], level_shape)
            field_group.create_array(
                name=arr_name,
                shape=level_shape,
                chunks=chunks,
                dtype=dtype,
                fill_value=0,
                compressors=comp,
            )
            new_arrays += 1
        write_multiscales_metadata(
            field_group,
            datasets=datasets,
            axes=axes,
            name=f"{row}/{col}",
        )

    logger.info(
        "Appended %d new array(s) across plate at %s (total levels: %d)",
        new_arrays, store_path, len(factors),
    )
    return store_path


# ---------------------------------------------------------------------------
# Single-chunk writer (incremental)
# ---------------------------------------------------------------------------

def write_chunk_from_tiffs(
    store_path: str,
    row: str,
    col: str,
    level_idx: int,
    region_5d: Tuple[slice, slice, slice, slice, slice],
    tiff_paths_3d: np.ndarray,
    img_shape: Tuple[int, int],
    dtype: str = "uint16",
    field: str = DEFAULT_FIELD,
) -> None:
    """Read TIFFs and write one chunk into one field's array.

    Parameters
    ----------
    store_path : str
        Path to the OME-Zarr plate root (local or ``gs://``).
    row, col : str
        HCS row/column identifiers (e.g. ``"A"``, ``"1"``).
    level_idx : int
        Pyramid level index (``0`` for full resolution).
    region_5d : tuple of 5 slices
        ``(t, c, z, y, x)`` slice into the per-field array.
    tiff_paths_3d : np.ndarray
        ``(T_chunk, Z, C)`` object array of absolute TIFF paths or ``None``.
    img_shape : (Y, X)
        Pixel dimensions of each TIFF.
    dtype : str
        Numpy dtype.
    field : str
        Field name within the well (default ``"0"``).
    """
    store, _ = _make_store(store_path)
    root = zarr.open_group(store, mode="r+")
    arr = root[f"{row}/{col}/{field}/{level_idx}"]

    data = _read_chunk(
        tiff_paths_3d,
        t_range=(0, tiff_paths_3d.shape[0]),
        z_range=(0, tiff_paths_3d.shape[1]),
        c_range=(0, tiff_paths_3d.shape[2]),
        img_shape=img_shape,
        dtype=dtype,
    )
    arr[region_5d] = data
    logger.info(
        "Wrote chunk %s/%s/%s/%d  region=%s  shape=%s",
        row, col, field, level_idx, region_5d, data.shape,
    )


# ---------------------------------------------------------------------------
# Dask cluster helpers
# ---------------------------------------------------------------------------

def _get_dask_client(
    scheduler: str,
    num_workers: int,
    slurm_memory: str = "8G",
    slurm_cores: int = 1,
    slurm_walltime: str = "12:00:00",
    slurm_extra: list[str] | None = None,
):
    """Return a ``(Client, cluster | None)`` pair for the chosen scheduler."""
    if scheduler == "synchronous":
        dask.config.set(scheduler="synchronous")
        return None, None

    from dask.distributed import Client, LocalCluster

    if scheduler == "local":
        cluster = LocalCluster(n_workers=num_workers)
        client = Client(cluster)
        logger.info("Local cluster dashboard: %s", client.dashboard_link)
        return client, cluster

    if scheduler == "slurm":
        from dask_jobqueue import SLURMCluster

        prologue = [
            f"export PYTHONPATH={os.path.dirname(ylm.__path__[0])}:$PYTHONPATH",
        ]
        if slurm_extra:
            prologue.extend(slurm_extra)

        cluster = SLURMCluster(
            memory=slurm_memory,
            cores=slurm_cores,
            walltime=slurm_walltime,
            job_script_prologue=prologue,
        )
        cluster.scale(num_workers)
        client = Client(cluster)
        logger.info("SLURM cluster dashboard: %s", client.dashboard_link)
        return client, cluster

    raise ValueError(
        f"Unknown scheduler '{scheduler}'. Choose: synchronous, local, slurm"
    )


# ---------------------------------------------------------------------------
# Batch conversion
# ---------------------------------------------------------------------------

def convert_tiffs_to_zarr(
    experiment_name: str,
    output_path: str,
    raw_dir: str | None = None,
    level_chunks: Dict[int, Tuple[int | None, ...]] | None = None,
    limit_t: int | None = None,
    compressor: str = "zstd",
    compressor_level: int = 3,
    num_workers: int | None = None,
    overwrite: bool = False,
    append: bool = False,
    experiment_shape: Tuple[int, int, int, int] | None = None,
    channel_names: list | None = None,
    img_to_bool: np.ndarray | None = None,
    pixel_size: float = 1.0,
    z_spacing: float = 1.0,
    time_step: float = 1.0,
    scheduler: str = "synchronous",
    slurm_memory: str = "8G",
    slurm_cores: int = 1,
    slurm_walltime: str = "12:00:00",
    slurm_extra: list[str] | None = None,
    test: bool = False,
) -> str:
    """Convert an experiment's raw TIFFs into an HCS OME-Zarr plate.

    Each well/field is built as an independent dask array and written via
    ``da.to_zarr(component=f"{row}/{col}/0/{level_idx}")``.  Per-well graphs
    stay small (~16 chunks at level 0), failures are easy to retry per
    field, and dask parallelises naturally across wells.

    Parameters
    ----------
    experiment_name, output_path, raw_dir : data location.
    level_chunks : dict
        Per-level 5D chunk shapes ``(T, C, Z, Y, X)``.  Use ``None`` for any
        dimension to mean its full extent.  If factor 1 is omitted it is
        added with default chunks but **not written** (saves storage).
    limit_t : int, optional
        Only convert the first ``limit_t`` timepoints.
    compressor, compressor_level, num_workers, overwrite, append : standard knobs.
    experiment_shape, channel_names, img_to_bool : avoid DB lookups.
    pixel_size, z_spacing, time_step : physical scales for OME metadata.
    scheduler : ``"synchronous"`` | ``"local"`` | ``"slurm"``.
    slurm_* : SLURM cluster parameters.
    test : if True, restrict to the first well and first T-chunk for a
        quick smoke test.
    """
    if num_workers is None:
        num_workers = os.cpu_count() or 4
    if level_chunks is None:
        level_chunks = dict(DEFAULT_LEVEL_CHUNKS)

    auto_added_level_1 = False
    if 1 not in level_chunks:
        level_chunks[1] = DEFAULT_LEVEL_CHUNKS[1]
        auto_added_level_1 = True
        logger.info(
            "Full-resolution level (1×) not specified.  Adding with default "
            "chunks but will leave blank (no data written, saves storage)."
        )

    image_paths = ImagePaths(
        experiment_name,
        root_dir=raw_dir,
        experiment_shape=experiment_shape,
        channel_names=channel_names,
        img_to_bool=img_to_bool,
    )

    P, Z, C, T = image_paths.exp_shape
    if limit_t is not None:
        T = min(T, limit_t)
    Y, X = image_paths.IMAGE_SHAPE

    P_per_M = POSITIONS_PER_MICROFLUIDICS_CHANNEL
    M = math.ceil(P / P_per_M)
    P_full = P  # number of real positions

    field_shape = (T, C, Z, Y, X)
    level_chunks = resolve_level_chunks(level_chunks, field_shape)

    factors = sorted(level_chunks)
    cT_lvl0 = level_chunks[factors[0]][0]
    T_padded = _pad_t(T, cT_lvl0)

    if test:
        # Restrict to the first well only; T already trimmed via limit_t.
        T = min(T, cT_lvl0)
        T_padded = _pad_t(T, cT_lvl0)
        field_shape = (T, C, Z, Y, X)
        level_chunks = resolve_level_chunks(level_chunks, field_shape)
        P_full = min(P_full, 1)
        M = 1
        logger.info(
            "TEST MODE: restricting to 1 well, T=%d (1 chunk)", T,
        )

    logger.info(
        "Experiment '%s': P=%d, M=%d, P_per_M=%d, T=%d (padded %d), Z=%d, C=%d",
        experiment_name, P_full, M, P_per_M, T, T_padded, Z, C,
    )
    for f in factors:
        clamped = clamp_chunks(level_chunks[f], (T_padded, C, Z, Y // f, X // f))
        n_per_field = compute_num_chunks((T_padded, C, Z, Y // f, X // f), clamped)
        logger.info(
            "  Level %2d×: chunks=%s, %d chunk(s) per field × %d wells = %s",
            f, clamped, n_per_field, _well_count(M, P_per_M, P_full),
            f"{n_per_field * _well_count(M, P_per_M, P_full):,}",
        )

    if channel_names is None:
        try:
            channel_names = image_paths.channel_names
        except Exception:
            channel_names = None

    comp = _make_compressor(compressor, compressor_level)

    # ---- Create or extend the plate -------------------------------------
    if append:
        if not store_exists(output_path):
            raise FileNotFoundError(
                f"Cannot append: no existing store at {output_path}"
            )
        store_path = append_levels_to_plate(
            output_path=output_path,
            field_shape=(T_padded, C, Z, Y, X),
            P_full=P_full,
            M=M,
            P_per_M=P_per_M,
            dtype=ImagePaths.DTYPE,
            level_chunks=level_chunks,
            compressor=compressor,
            compressor_level=compressor_level,
            pixel_size=pixel_size,
            z_spacing=z_spacing,
            time_step=time_step,
        )
    else:
        store_path = create_hcs_plate(
            output_path=output_path,
            experiment_name=experiment_name,
            field_shape=field_shape,
            P_full=P_full,
            M=M,
            P_per_M=P_per_M,
            dtype=ImagePaths.DTYPE,
            level_chunks=level_chunks,
            compressor=compressor,
            compressor_level=compressor_level,
            overwrite=overwrite,
            channel_names=channel_names,
            pixel_size=pixel_size,
            z_spacing=z_spacing,
            time_step=time_step,
        )

    store, _ = _make_store(output_path)

    # In append mode, find arrays that already have data so we skip them.
    existing_with_data: set[str] = set()
    if append:
        root = zarr.open_group(store, mode="r")
        for m_idx, p_idx, _, row, col in _iter_wells(M, P_per_M, P_full):
            field_group = root[f"{row}/{col}/{DEFAULT_FIELD}"]
            for arr_name in field_group.keys():
                try:
                    arr = field_group[arr_name]
                    if arr.nchunks_initialized > 0:
                        existing_with_data.add(f"{row}/{col}/{DEFAULT_FIELD}/{arr_name}")
                except Exception:
                    pass

    # ---- Dask cluster ----------------------------------------------------
    client, cluster = _get_dask_client(
        scheduler=scheduler,
        num_workers=num_workers,
        slurm_memory=slurm_memory,
        slurm_cores=slurm_cores,
        slurm_walltime=slurm_walltime,
        slurm_extra=slurm_extra,
    )

    # ---- Per-well writes -------------------------------------------------
    base_chunks_5d = level_chunks[1] if 1 in level_chunks else level_chunks[factors[0]]
    if 1 not in level_chunks:
        # When level 1 is missing entirely (rare), derive a full-res chunk
        # spec from the smallest factor's spatial chunks scaled up.
        smallest = factors[0]
        sc = level_chunks[smallest]
        base_chunks_5d = (sc[0], sc[1], sc[2], sc[3] * smallest, sc[4] * smallest)

    n_wells = _well_count(M, P_per_M, P_full)
    well_idx = 0
    t_graph0 = time.monotonic()

    for m_idx, p_idx, p_abs, row, col in _iter_wells(M, P_per_M, P_full):
        well_idx += 1
        well_arr = _build_well_dask_array(
            image_paths,
            p_abs=p_abs,
            field_shape=field_shape,
            chunks_5d=clamp_chunks(base_chunks_5d, field_shape),
            client=client,
        )

        # Pad along T to the level-0 T chunk size
        if T_padded > T:
            pad_widths = [(0, T_padded - T), (0, 0), (0, 0), (0, 0), (0, 0)]
            well_arr = da.pad(well_arr, pad_widths, mode="constant", constant_values=0)

        for level_idx, factor in enumerate(factors):
            arr_component = f"{row}/{col}/{DEFAULT_FIELD}/{level_idx}"
            if auto_added_level_1 and factor == 1:
                continue  # leave blank
            if append and arr_component in existing_with_data:
                logger.info("  skip (already populated): %s", arr_component)
                continue

            level_arr = well_arr if factor == 1 else _downsample(well_arr, factor)
            chunks = clamp_chunks(level_chunks[factor], level_arr.shape)
            level_arr = level_arr.rechunk(chunks)

            logger.info(
                "[%d/%d] writing %s  shape=%s  chunks=%s",
                well_idx, n_wells, arr_component,
                tuple(level_arr.shape), chunks,
            )
            da.to_zarr(
                level_arr,
                store,
                component=arr_component,
                compressors=comp,
                overwrite=True,
            )

    logger.info(
        "All wells written in %.1f s.  Plate at %s",
        time.monotonic() - t_graph0, store_path,
    )

    if client is not None:
        client.close()
    if cluster is not None:
        cluster.close()

    return store_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_level_chunks(specs: list[str], parser: argparse.ArgumentParser) -> Dict[int, Tuple]:
    """Parse one or more ``FACTOR:T,C,Z,Y,X`` chunk specs from CLI."""
    out: Dict[int, Tuple] = {}
    for spec in specs:
        factor_str, chunk_str = spec.split(":")
        factor = int(factor_str)
        chunks = tuple(
            None if x.strip().lower() == "none" else int(x)
            for x in chunk_str.split(",")
        )
        if len(chunks) != 5:
            parser.error(
                f"Chunk spec for factor {factor} must have 5 values "
                f"(T,C,Z,Y,X), got {len(chunks)}: {chunks}"
            )
        out[factor] = chunks
    return out


def main(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Convert an experiment's raw TIFFs to an HCS OME-Zarr plate.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Default per-level chunks (factor → T,C,Z,Y,X):\n"
            + "\n".join(
                f"  {k:>2}× → {v}" for k, v in sorted(DEFAULT_LEVEL_CHUNKS.items())
            )
        ),
    )
    parser.add_argument("--experiment", "-e", required=True,
                        help="Experiment name (as known by ImagePaths).")
    parser.add_argument("--output", "-o", required=True,
                        help="Output path for the .ome.zarr plate.")
    parser.add_argument("--raw-dir", default=None,
                        help="Root directory of raw images (default: from config).")
    parser.add_argument(
        "--level-chunks", action="append", metavar="FACTOR:T,C,Z,Y,X",
        default=None,
        help=(
            "Per-level chunk shape (5D: T, C, Z, Y, X).  Repeatable.  Use "
            "'None' for full extent of a dim.  E.g.: "
            "--level-chunks 1:16,None,None,2048,2048 "
            "--level-chunks 8:1,None,None,256,256.  "
            "If factor 1 is omitted it is auto-added but left blank."
        ),
    )
    parser.add_argument("--limit-t", type=int, default=None,
                        help="Only convert the first N timepoints.")
    parser.add_argument("--compressor", default="zstd",
                        help="Compressor: zstd, blosc, blosc-zstd, gzip, none.")
    parser.add_argument("--compressor-level", type=int, default=3,
                        help="Compression level (default: 3).")
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Number of dask workers (default: cpu count).")
    parser.add_argument("--scheduler", default="synchronous",
                        choices=["synchronous", "local", "slurm"],
                        help="Dask scheduler.")
    parser.add_argument("--slurm-memory", default="8G")
    parser.add_argument("--slurm-cores", type=int, default=1)
    parser.add_argument("--slurm-walltime", default="12:00:00")
    parser.add_argument("--pixel-size", type=float, default=1.0,
                        help="Physical pixel size in µm (default: 1.0).")
    parser.add_argument("--z-spacing-um", type=float, default=1.0,
                        help="Physical Z step in µm (default: 1.0).")
    parser.add_argument("--time-step-seconds", type=float, default=1.0,
                        help="Time between timepoints in seconds (default: 1.0).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--append", action="store_true",
                        help="Add new pyramid levels to an existing plate.")
    parser.add_argument("--test", action="store_true",
                        help="Test mode: 1 well, 1 T-chunk.")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s %(message)s",
    )

    lc = _parse_level_chunks(args.level_chunks, parser) if args.level_chunks else None

    if args.append and args.overwrite:
        parser.error("--append and --overwrite are mutually exclusive.")

    ylm.db.connect()

    convert_tiffs_to_zarr(
        experiment_name=args.experiment,
        output_path=args.output,
        raw_dir=args.raw_dir,
        level_chunks=lc,
        limit_t=args.limit_t,
        compressor=args.compressor,
        compressor_level=args.compressor_level,
        num_workers=args.num_workers,
        overwrite=args.overwrite,
        append=args.append,
        pixel_size=args.pixel_size,
        z_spacing=args.z_spacing_um,
        time_step=args.time_step_seconds,
        scheduler=args.scheduler,
        slurm_memory=args.slurm_memory,
        slurm_cores=args.slurm_cores,
        slurm_walltime=args.slurm_walltime,
        test=args.test,
    )


if __name__ == "__main__":
    main()
