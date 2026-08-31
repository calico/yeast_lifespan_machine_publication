"""
Write ROI patches as the fields of an ROI-only OME-Zarr HCS plate.

After acquisition, the processor pipeline
(:mod:`yeast_lifespan_machine.analysis.processor_pipeline.processor`)
detects 1-~100 catchers (yeast traps) per well, registers per-frame drift,
crops a 256×256 patch around each catcher, and saves each ROI both as a
TZCYX TIFF hyperstack (registered as :class:`ProcessedCatcher`) and as
processing metadata in :class:`CatcherProcessingData`.

This module builds an HCS plate whose wells contain **only** ROIs: each ROI
is a field at ``<row>/<col>/<field_idx>`` (indexed ``0, 1, 2, …``) with the
canonical 5D ``(t, c, z, y, x)`` axes, spatial dims 256×256, and an 8×
32×32 downsample level.  There is no full-frame field; well/plate shape and
metadata are derived from the experiment configuration rather than from a
field 0.

Two data paths
~~~~~~~~~~~~~~
**Fast path** — when ``ProcessedCatcher.processed_tif`` exists on disk:
    Load the TIFF (it's already drift-corrected, cropped, and rotated by
    the processor), transpose ``TZCYX → TCZYX``, and write to the field.

**Slow path** — when the TIFF is missing or stale:
    Re-derive the patch from raw TIFFs.  Per-well, load each ``(t,z,c)``
    raw frame **once**, apply drift via
    :func:`stack_registration.apply_registration_shifts`, then crop /
    rotate per-ROI.  Matches the geometry contract in
    :mod:`processor` (lines 619-621) — coords are un-rotated absolute
    pixels, rotation is applied to the cropped patch.

Idempotency
~~~~~~~~~~~
Each ROI field's ``attrs["ylm_roi"]["processed_catcher_id"]`` records the
DB row it came from.  On re-run, ROIs whose id is already present in the
well are skipped; new ROIs are appended at the next free field index.

Usage
-----
::

    python -m yeast_lifespan_machine.utils.zarr.rois \\
        --experiment 20260501_Glu_Cat1 \\
        --zarr-path /scratch6/.../20260501_Glu_Cat1.ome.zarr

CLI flags:
    --no-slow-path     Skip ROIs that lack a processed_tif
    --force-slow       Always use the slow path even if processed_tif exists
                       (useful for verification — output should match fast)
    --dry-run          Print plan but write nothing
    --num-workers N    Parallelism for fast path (default: cpu count)
    --patch-size N     Override the assumed patch size (default: 256)
"""

from __future__ import annotations

import argparse
import datetime
import io
import json
import logging
import math
import os
import re
import sys
from typing import Dict, Iterable, List, Set, Tuple

import dask.array as da
import fsspec
import numpy as np
import zarr
from ome_zarr.writer import (
    write_multiscales_metadata,
    write_plate_metadata,
    write_well_metadata,
)

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import tifffile
from yeast_lifespan_machine.utils import stack_registration
from yeast_lifespan_machine.analysis.processor_pipeline.data_access import ImagePaths
from yeast_lifespan_machine.utils.zarr.conversion import (
    MAX_MICROFLUIDICS_CHANNELS,
    POSITIONS_PER_MICROFLUIDICS_CHANNEL,
    _col_name,
    _downsample,
    _get_dask_client,
    _iter_wells,
    _make_axes,
    _make_compressor,
    _make_datasets,
    _make_omero,
    _make_store,
    _pad_t,
    _row_name,
    clamp_chunks,
    resolve_level_chunks,
    store_exists,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_PATCH_SIZE = 256
DEFAULT_DOWNSAMPLE_FACTOR = 8

# 5D chunk specs: (T, C, Z, Y, X) per pyramid level for ROI fields.
# Y/X are full extent (256 then 32 after 8× downsample).
# Level-1 bundles 64 T into one chunk so the per-chunk size (~74 KB at C=3,
# Z=3) stays large enough to amortize per-chunk metadata overhead in object
# stores; total chunk count for a 400-T ROI is ~7 instead of 400.
DEFAULT_ROI_LEVEL_CHUNKS: Dict[int, Tuple[int | None, ...]] = {
    1: (16, None, None, 256, 256),
    8: (64, None, None,  32,  32),
}

ROI_ATTRS_KEY = "ylm_roi"

# Tolerates both the separator-less form ``Pos30x1846y1798`` and the
# underscore form ``Pos030_x1846_y1798`` seen in the DB.
_NAME_RE = re.compile(r"Pos(\d+)_?x(\d+)_?y(\d+)\s*$")


# ---------------------------------------------------------------------------
# Parsers / DB helpers
# ---------------------------------------------------------------------------

def _parse_catcher_name(name: str) -> Tuple[int, int, int]:
    """Parse a ``ProcessedCatcher.name`` into ``(pos_idx, x_abs, y_abs)``.

    Handles both observed forms of the ``...Pos<pos><sep>x<xxxx><sep>y<yyyy>``
    suffix, where ``<sep>`` is ``_`` or empty, e.g.::

        20260521_Aft1_Crz1_BY_DHY_v1276_Pos030_x1846_y1798
        20260501_Glu_Cat1-v42Pos30x1846y1798
    """
    m = _NAME_RE.search(name)
    if not m:
        raise ValueError(f"Could not parse catcher name: {name!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3))


def _iter_processed_catchers(
    experiment_name: str,
    processor_version_id: int | None = None,
) -> List[dict]:
    """Return all ProcessedCatcher rows for the experiment, ordered by id.

    If ``processor_version_id`` is given, only catchers whose
    ``processor_version`` FK matches that ``CatcherProcessingVersion.id``
    (the ``v<N>`` shown in catcher names / processed_tif filenames) are
    returned.  Rows with a null ``processor_version`` are excluded when a
    filter is supplied.
    """
    from django import db as django_db
    django_db.close_old_connections()
    qs = ylm.db.models.ProcessedCatcher.objects.filter(
        experiment__name=experiment_name,
    )
    if processor_version_id is not None:
        qs = qs.filter(processor_version_id=processor_version_id)
    rows = list(
        qs
        .select_related("channel", "processor_data")
        .order_by("id")
        .values(
            "id", "name", "processed_tif", "failed",
            "channel__channel_number",
            "position_number",
            "processor_data__data",
            "processor_version_id",
            "processor_data__version_id",
        )
    )
    return rows


def _existing_roi_ids(well_group: zarr.Group) -> Dict[int, str]:
    """Scan all fields under one well; return ``{processed_catcher_id: field_idx}``.

    Every field is an ROI (indexed ``0..n-1``); fields are identified by the
    presence of the ``ylm_roi`` attr, so any non-ROI group is skipped.
    """
    found: Dict[int, str] = {}
    for field_name in well_group.keys():
        try:
            field_group = well_group[field_name]
            roi_attrs = field_group.attrs.get(ROI_ATTRS_KEY, {})
            cid = roi_attrs.get("processed_catcher_id")
            if cid is not None:
                found[int(cid)] = field_name
        except Exception:
            continue
    return found


def _next_field_idx(existing_field_names: Iterable[str]) -> int:
    """Return one past the highest numeric field index seen (skipping non-int names).

    An empty well returns ``0`` (ROI fields are indexed ``0..n-1``).
    """
    max_idx = -1
    for n in existing_field_names:
        try:
            i = int(n)
            if i > max_idx:
                max_idx = i
        except ValueError:
            continue
    return max_idx + 1


# ---------------------------------------------------------------------------
# Field creation + write helpers
# ---------------------------------------------------------------------------

def _resolve_roi_chunks(
    field_shape: Tuple[int, int, int, int, int],
    level_chunks: Dict[int, Tuple[int | None, ...]] | None = None,
) -> Dict[int, Tuple[int, ...]]:
    if level_chunks is None:
        level_chunks = dict(DEFAULT_ROI_LEVEL_CHUNKS)
    return resolve_level_chunks(dict(level_chunks), field_shape)


def _create_roi_field(
    well_group: zarr.Group,
    field_idx: int,
    field_shape: Tuple[int, int, int, int, int],
    dtype: str,
    comp,
    datasets: list[dict],
    axes: list[dict],
    omero: dict | None,
    roi_attrs: dict,
    factors: list[int],
    level_chunks: Dict[int, Tuple[int, ...]] | None = None,
) -> zarr.Group:
    """Create one ROI field group with all pyramid arrays + metadata."""
    field_group = well_group.create_group(str(field_idx))
    resolved = _resolve_roi_chunks(field_shape, level_chunks)
    T_padded, C, Z, Y, X = field_shape
    for level_idx, factor in enumerate(factors):
        lY, lX = Y // factor, X // factor
        level_shape = (T_padded, C, Z, lY, lX)
        chunks = clamp_chunks(resolved[factor], level_shape)
        field_group.create_array(
            name=str(level_idx),
            shape=level_shape,
            chunks=chunks,
            dtype=dtype,
            fill_value=0,
            compressors=comp,
        )
    write_multiscales_metadata(
        field_group,
        datasets=datasets,
        axes=axes,
        name=field_group.path,
    )
    if omero is not None:
        field_group.attrs["omero"] = omero
    field_group.attrs[ROI_ATTRS_KEY] = roi_attrs
    return field_group


def _write_roi_data(
    field_group: zarr.Group,
    data_tczyx: np.ndarray,
    factors: list[int],
) -> None:
    """Write the level-0 array and compute/write each downsample level."""
    field_group["0"][:, :, :, :, :] = data_tczyx
    for level_idx, factor in enumerate(factors):
        if level_idx == 0:
            continue
        # Compute downsample via dask coarsen on (Y, X)
        as_dask = da.from_array(data_tczyx, chunks=data_tczyx.shape)
        ds = _downsample(as_dask, factor).compute()
        field_group[str(level_idx)][:, :, :, :, :] = ds


# ---------------------------------------------------------------------------
# Fast path: load processed_tif
# ---------------------------------------------------------------------------

def _imread_fsspec(path: str) -> np.ndarray:
    """Read a TIFF from a local path OR a remote URI (``gs://``, ``s3://``, …).

    Works for any protocol fsspec understands (``gs://`` needs ``gcsfs``
    installed + credentials).  The whole object is fetched in a single
    request and wrapped in ``BytesIO`` so tifffile's many small seeks hit
    memory rather than issuing one range request per seek against the
    object store.  ``FileNotFoundError`` propagates (callers rely on it).
    """
    with fsspec.open(path, "rb") as f:
        data = f.read()
    return tifffile.imread(io.BytesIO(data))


def _load_processed_tif_as_tczyx(path: str) -> np.ndarray:
    """Load a processed_tif (TZCYX on disk) and transpose to TCZYX."""
    arr = _imread_fsspec(path)
    if arr.ndim != 5:
        raise ValueError(
            f"Expected 5D processed_tif (T,Z,C,Y,X), got shape {arr.shape} from {path}"
        )
    # Disk order: (T, Z, C, Y, X) → canonical OME: (T, C, Z, Y, X)
    return arr.transpose(0, 2, 1, 3, 4)


def _pad_t_array(arr_5d: np.ndarray, T_padded: int) -> np.ndarray:
    """Zero-pad along axis 0 (T) to ``T_padded``."""
    T_real = arr_5d.shape[0]
    if T_real >= T_padded:
        return arr_5d[:T_padded]
    pad_widths = [(0, T_padded - T_real)] + [(0, 0)] * (arr_5d.ndim - 1)
    return np.pad(arr_5d, pad_widths, mode="constant", constant_values=0)


# ---------------------------------------------------------------------------
# Slow path: re-derive patch from raw TIFFs
# ---------------------------------------------------------------------------

def _build_well_roi_stacks_slow(
    image_paths: ImagePaths,
    p_abs: int,
    drifts_yx: np.ndarray,
    rois: List[dict],
    rotation_deg: int,
    patch_size: int,
    T_real: int,
    Z: int,
    C: int,
    Y: int,
    X: int,
) -> Dict[int, np.ndarray]:
    """Re-derive every ROI's TCZYX stack from the raw frames.

    Geometry per :mod:`processor`:
      1. Load raw 2D frame (un-rotated)
      2. Apply per-T drift via apply_registration_shifts (in-place)
      3. Crop centered at (x_abs, y_abs)
      4. Rotate the cropped patch by +rotation_deg//90

    Returns ``{processed_catcher_id: ndarray(T_real, C, Z, patch, patch)}``.
    """
    half = patch_size // 2
    rotation_k = rotation_deg // 90
    out: Dict[int, np.ndarray] = {
        roi["id"]: np.zeros((T_real, C, Z, patch_size, patch_size), dtype=np.uint16)
        for roi in rois
    }

    n_drifts = drifts_yx.shape[0]
    for t in range(T_real):
        drift = drifts_yx[t] if t < n_drifts else drifts_yx[-1]
        if np.any(np.isnan(drift)):
            drift = None
        for z in range(Z):
            for c in range(C):
                path = image_paths.get_img_absolute_path(p_abs, t, z, c)
                if path is None:
                    continue
                try:
                    img = _imread_fsspec(path).astype(np.float32)
                except FileNotFoundError:
                    continue
                except Exception:
                    logger.warning("Failed to read %s — leaving zeros", path)
                    continue
                img = img.squeeze()
                if img.ndim != 2:
                    logger.warning(
                        "Unexpected raw shape %s at %s; skipping", img.shape, path,
                    )
                    continue
                # apply_registration_shifts requires (N, Y, X)
                img_3d = img[np.newaxis, :, :]
                if drift is not None:
                    stack_registration.apply_registration_shifts(
                        img_3d, registration_shifts=[drift],
                    )
                frame = img_3d[0]
                # Crop + rotate per ROI
                for roi in rois:
                    x_abs, y_abs = roi["x_abs"], roi["y_abs"]
                    y0, y1 = y_abs - half, y_abs + half
                    x0, x1 = x_abs - half, x_abs + half
                    if y0 < 0 or x0 < 0 or y1 > frame.shape[0] or x1 > frame.shape[1]:
                        # ROI off-edge — leave zeros for this slice
                        continue
                    patch = frame[y0:y1, x0:x1]
                    if rotation_k % 4 != 0:
                        patch = np.rot90(patch, k=rotation_k, axes=(-2, -1))
                    np.clip(patch, 0, 2 ** 16 - 1, out=patch)
                    out[roi["id"]][t, c, z] = patch.astype(np.uint16)
    return out


# ---------------------------------------------------------------------------
# Auto-bootstrap helper (ROI-only plate)
# ---------------------------------------------------------------------------

def _ensure_roi_plate_exists(
    zarr_path: str,
    experiment_name: str,
    raw_dir: str | None,
    pixel_size: float,
    z_spacing: float,
    time_step: float,
) -> ImagePaths | None:
    """If the HCS plate doesn't exist, create an empty ROI-only one.

    The plate holds only plate-level metadata plus one empty group per
    acquired well — no fields.  Each well's ROI fields (indexed ``0..n-1``)
    are created later by :func:`_process_one_well`, and the per-well
    ``images`` list / plate ``field_count`` are populated by
    :func:`_refresh_well_images` / :func:`_refresh_plate_field_count` once
    ROIs land.

    Returns the ``ImagePaths`` instance used to bootstrap (the caller may
    reuse it), or ``None`` when the plate already exists.
    """
    if store_exists(zarr_path):
        return None
    logger.info(
        "Plate not found at %s — auto-creating empty ROI-only plate", zarr_path,
    )
    image_paths = ImagePaths(experiment_name, root_dir=raw_dir)
    P = image_paths.exp_shape[0]
    P_per_M = POSITIONS_PER_MICROFLUIDICS_CHANNEL
    M = math.ceil(P / P_per_M)
    if M > MAX_MICROFLUIDICS_CHANNELS:
        raise ValueError(
            f"M={M} exceeds MAX_MICROFLUIDICS_CHANNELS={MAX_MICROFLUIDICS_CHANNELS}; "
            "HCS row naming would overflow 'A'-'X'."
        )

    store, _ = _make_store(zarr_path)
    root = zarr.open_group(store, mode="w-")

    rows = [_row_name(m) for m in range(M)]
    columns = [_col_name(p) for p in range(P_per_M)]
    wells = [
        {"path": f"{row}/{col}", "rowIndex": m_idx, "columnIndex": p_idx}
        for m_idx, p_idx, _, row, col in _iter_wells(M, P_per_M, P)
    ]
    acquisitions = [{"id": 0, "name": experiment_name, "maximumfieldcount": 1}]
    write_plate_metadata(
        root,
        rows=rows,
        columns=columns,
        wells=wells,
        name=experiment_name,
        acquisitions=acquisitions,
        field_count=1,  # placeholder; corrected by _refresh_plate_field_count
    )

    # Empty well groups only — no fields until ROIs are written.
    for _, _, _, row, col in _iter_wells(M, P_per_M, P):
        root.require_group(f"{row}/{col}")

    logger.info("Empty ROI-only plate created at %s (%d wells)", zarr_path, len(wells))
    return image_paths


# ---------------------------------------------------------------------------
# Plate metadata refresh
# ---------------------------------------------------------------------------

def _refresh_plate_field_count(zarr_path: str) -> int:
    """Walk all wells, set the plate's ``field_count`` to the max field count.

    Re-emits the plate metadata via ``write_plate_metadata`` so the change
    survives any future readers that look at the canonical attrs.
    Returns the new ``field_count``.
    """
    store, _ = _make_store(zarr_path)
    root = zarr.open_group(store, mode="r+")
    plate_attrs = root.attrs["ome"]["plate"]
    rows = [r["name"] for r in plate_attrs["rows"]]
    columns = [c["name"] for c in plate_attrs["columns"]]
    wells = plate_attrs["wells"]
    acquisitions = plate_attrs.get("acquisitions")
    name = plate_attrs.get("name")

    max_fc = 1
    for w in wells:
        try:
            well_group = root[w["path"]]
            n_fields = sum(1 for k in well_group.keys() if k.isdigit())
            if n_fields > max_fc:
                max_fc = n_fields
        except KeyError:
            continue

    write_plate_metadata(
        root,
        rows=rows,
        columns=columns,
        wells=wells,
        name=name,
        acquisitions=acquisitions,
        field_count=max_fc,
    )
    return max_fc


def _refresh_well_images(well_group: zarr.Group) -> None:
    """Rewrite the well's ``images`` list to include every numeric field."""
    field_names = sorted(
        (k for k in well_group.keys() if k.isdigit()), key=int,
    )
    images = [{"path": f, "acquisition": 0} for f in field_names]
    write_well_metadata(well_group, images=images)


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------

def _group_rois_by_well(
    rows: List[dict], skip_failed: bool = True,
    max_per_well: int | None = None,
) -> Dict[Tuple[int, int], List[dict]]:
    """Bucket DB rows into ``{(m_idx, p_idx): [roi_dict, ...]}``.

    ``rows`` are ordered by DB id, so each well's list preserves that order.
    When ``max_per_well`` is set, each well's list is truncated to that many
    ROIs (keeping the lowest-id ones) — e.g. ``max_per_well=1`` keeps only
    the first ROI per well for quick test runs.
    """
    by_well: Dict[Tuple[int, int], List[dict]] = {}
    skipped_failed = 0
    skipped_unparseable = 0
    P_per_M = POSITIONS_PER_MICROFLUIDICS_CHANNEL
    for r in rows:
        if skip_failed and r.get("failed"):
            skipped_failed += 1
            continue
        try:
            pos_idx, x_abs, y_abs = _parse_catcher_name(r["name"])
        except ValueError as exc:
            logger.warning("%s", exc)
            skipped_unparseable += 1
            continue
        # Prefer the parsed pos from the name; fall back to position_number.
        position_number = r.get("position_number") if r.get("position_number") is not None else pos_idx
        m_idx = position_number // P_per_M
        p_idx = position_number % P_per_M
        if m_idx >= MAX_MICROFLUIDICS_CHANNELS:
            logger.warning(
                "Skipping ROI id=%s: m_idx=%d exceeds limit %d",
                r["id"], m_idx, MAX_MICROFLUIDICS_CHANNELS,
            )
            continue
        roi = {
            "id": r["id"],
            "name": r["name"],
            "processed_tif": r.get("processed_tif") or "",
            "x_abs": x_abs,
            "y_abs": y_abs,
            "pos_idx": pos_idx,
            "position_number": position_number,
            "channel_number": r.get("channel__channel_number"),
            "processor_version_id": (
                r.get("processor_version_id")
                or r.get("processor_data__version_id")
            ),
            "drifts_yx_json": r.get("processor_data__data") or "",
        }
        by_well.setdefault((m_idx, p_idx), []).append(roi)
    if skipped_failed:
        logger.info("Skipped %d failed catchers", skipped_failed)
    if skipped_unparseable:
        logger.warning("Skipped %d catchers with unparseable names", skipped_unparseable)
    if max_per_well is not None:
        n_before = sum(len(rs) for rs in by_well.values())
        by_well = {mp: rs[:max_per_well] for mp, rs in by_well.items()}
        n_after = sum(len(rs) for rs in by_well.values())
        logger.info(
            "Limiting to <=%d ROI(s) per well: %d -> %d ROIs across %d wells",
            max_per_well, n_before, n_after, len(by_well),
        )
    return by_well


def _load_drifts(json_str: str, T_real: int) -> np.ndarray | None:
    """Parse the ``CatcherProcessingData.data`` JSON and return drifts_yx."""
    if not json_str:
        return None
    try:
        data = json.loads(json_str)
    except Exception:
        return None
    drifts = data.get("drifts_yx")
    if not drifts:
        return None
    arr = np.asarray(drifts, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


def _resolve_physical_scales(
    experiment_config,
    pixel_size: float | None,
    z_spacing: float | None,
    time_step: float | None,
) -> Tuple[float, float, float]:
    """Fill in any unset (``None``) physical scales from the experiment config.

    - ``pixel_size`` (µm/px): ``scope.pixel_size``.
    - ``z_spacing`` (µm): first Z step of ``get_img_to_z_offset()``.
    - ``time_step`` (s): first time step of ``get_img_to_time_offset()``
      (stored in minutes → ×60).

    Magnitudes are used (``abs``) so a decreasing offset series still yields a
    positive OME scale.  Any value that can't be derived falls back to ``1.0``.
    Values passed in explicitly (not ``None``) are left untouched.
    """
    if pixel_size is None:
        try:
            pixel_size = float(experiment_config.scope.pixel_size)
        except Exception:
            logger.warning("Could not read pixel_size from scope; using 1.0")
            pixel_size = 1.0
    if z_spacing is None:
        try:
            z_off = experiment_config.get_img_to_z_offset()
            z_spacing = abs(float(np.diff(z_off[0, :, 0, 0])[0]))
        except Exception:
            logger.warning("Could not derive z_spacing from config; using 1.0")
            z_spacing = 1.0
    if time_step is None:
        try:
            t_off = experiment_config.get_img_to_time_offset()
            time_step = abs(float(int(np.diff(t_off[0, 0, 0, :])[0]) * 60))
        except Exception:
            logger.warning("Could not derive time_step from config; using 1.0")
            time_step = 1.0
    return pixel_size, z_spacing, time_step


def add_rois_to_plate(
    experiment_name: str,
    zarr_path: str,
    *,
    raw_dir: str | None = None,
    allow_fast_path: bool = True,
    allow_slow_path: bool = True,
    force_slow: bool = False,
    patch_size: int = DEFAULT_PATCH_SIZE,
    level_chunks: Dict[int, Tuple[int | None, ...]] | None = None,
    num_workers: int | None = None,
    pixel_size: float | None = None,
    z_spacing: float | None = None,
    time_step: float | None = None,
    skip_failed: bool = True,
    processor_version_id: int | None = None,
    max_rois_per_well: int | None = None,
    dry_run: bool = False,
    scheduler: str = "synchronous",
    slurm_memory: str = "8G",
    slurm_cores: int = 1,
    slurm_walltime: str = "12:00:00",
    slurm_extra: list[str] | None = None,
) -> dict:
    """Add ROI patches as new fields under each well of an HCS plate.

    Returns a summary dict:
        {"new_fields": int, "fast_path": int, "slow_path": int,
         "skipped_existing": int, "skipped_no_data": int}
    """
    if num_workers is None:
        num_workers = os.cpu_count() or 4

    if level_chunks is None:
        level_chunks = dict(DEFAULT_ROI_LEVEL_CHUNKS)

    # Load DB rows
    rows = _iter_processed_catchers(
        experiment_name, processor_version_id=processor_version_id,
    )
    logger.info(
        "Found %d ProcessedCatcher rows for experiment '%s'%s",
        len(rows), experiment_name,
        "" if processor_version_id is None
        else f" (processor_version_id={processor_version_id})",
    )
    by_well = _group_rois_by_well(
        rows, skip_failed=skip_failed, max_per_well=max_rois_per_well,
    )
    logger.info("Distinct wells with ROIs: %d", len(by_well))

    # Auto-create plate if missing.  We discard the ImagePaths returned by
    # the helper because each worker (re)constructs its own from the
    # pre-warmed metadata below — Django objects don't pickle cleanly.
    plate_exists = store_exists(zarr_path)
    if not plate_exists and not dry_run:
        _ensure_roi_plate_exists(
            zarr_path=zarr_path,
            experiment_name=experiment_name,
            raw_dir=raw_dir,
            pixel_size=pixel_size,
            z_spacing=z_spacing,
            time_step=time_step,
        )
        plate_exists = True

    # Dry-run with no plate: report counts based on DB only and exit early.
    if dry_run and not plate_exists:
        logger.warning(
            "Plate %s does not exist (dry-run; would auto-create)", zarr_path,
        )
        n_total = sum(len(rs) for rs in by_well.values())
        n_fast = 0
        n_slow = 0
        # We deliberately do NOT stat each processed_tif here: with tens of
        # thousands of catchers whose paths may be remote (gs://), one network
        # round-trip per file makes the plan step appear to hang.  A non-empty
        # path is counted as a fast candidate; missing files surface at load
        # time in the real run (and fall back to the slow path if enabled).
        for rs in by_well.values():
            for r in rs:
                if r["processed_tif"] and allow_fast_path and not force_slow:
                    n_fast += 1
                elif allow_slow_path:
                    n_slow += 1
        summary = {
            "new_fields": n_total, "fast_path": n_fast, "slow_path": n_slow,
            "skipped_existing": 0, "skipped_no_data": n_total - n_fast - n_slow,
            "skipped_off_edge": 0,
        }
        logger.info("DRY RUN summary (no plate scan possible): %s", summary)
        return summary

    # Validate plate exists (workers each open their own root group).
    store, _ = _make_store(zarr_path)
    try:
        zarr.open_group(store, mode="r+")
    except (FileNotFoundError, zarr.errors.GroupNotFoundError) as exc:
        raise RuntimeError(
            f"HCS plate not found at {zarr_path}. "
            "Run without --dry-run to auto-create, or invoke "
            "tiff_to_zarr first to bootstrap the plate."
        ) from exc

    rotation_deg: int | None = None

    summary = {
        "new_fields": 0, "fast_path": 0, "slow_path": 0,
        "skipped_existing": 0, "skipped_no_data": 0, "skipped_off_edge": 0,
    }

    factors = sorted(level_chunks)
    axes = _make_axes()

    # Pre-warm ImagePaths in the main process to extract pickle-safe metadata
    # (exp_shape, channel_names, rotation_deg).  Each worker reconstructs its
    # own ImagePaths from these values, avoiding cross-process pickling of
    # Django model instances and reducing per-worker DB round-trips.
    # Every well needs exp_shape/channel_names to size its ROI fields (there is
    # no field 0 to read geometry from), so pre-warm whenever there is work.
    # We also resolve any unset physical scales (pixel_size/z_spacing/time_step)
    # from the experiment config here, so the OME multiscales metadata carries
    # real units instead of the 1.0 placeholders.
    exp_shape = None
    channel_names = None
    if by_well:
        try:
            ip = ImagePaths(experiment_name, root_dir=raw_dir)
            exp_shape = tuple(ip.exp_shape)
            channel_names = list(ip.channel_names)
            try:
                rotation_deg = int(ip.rotation or 0)
            except Exception:
                rotation_deg = 0
            pixel_size, z_spacing, time_step = _resolve_physical_scales(
                ip.experiment_config, pixel_size, z_spacing, time_step,
            )
            logger.info(
                "Pre-warmed ImagePaths metadata: exp_shape=%s rotation=%s° "
                "scales(px=%s µm, z=%s µm, t=%s s) (workers reconstruct lazily)",
                exp_shape, rotation_deg, pixel_size, z_spacing, time_step,
            )
        except Exception:
            logger.exception(
                "Failed to pre-warm ImagePaths; workers will fall back to DB lookup"
            )
            rotation_deg = 0

    # Fall back to 1.0 for anything still unresolved (no wells, or config read
    # failed above) so _make_datasets always gets numeric scales.
    pixel_size = 1.0 if pixel_size is None else pixel_size
    z_spacing = 1.0 if z_spacing is None else z_spacing
    time_step = 1.0 if time_step is None else time_step
    datasets = _make_datasets(factors, pixel_size, z_spacing, time_step)

    well_items = sorted(by_well.items())
    n_wells = len(well_items)

    common_kwargs = dict(
        zarr_path=zarr_path,
        experiment_name=experiment_name,
        raw_dir=raw_dir,
        experiment_shape=exp_shape,
        channel_names=channel_names,
        rotation_deg=rotation_deg,
        patch_size=patch_size,
        level_chunks=level_chunks,
        factors=factors,
        axes=axes,
        datasets=datasets,
        pixel_size=pixel_size,
        z_spacing=z_spacing,
        time_step=time_step,
        allow_fast_path=allow_fast_path,
        allow_slow_path=allow_slow_path,
        force_slow=force_slow,
        dry_run=dry_run,
    )

    if scheduler == "synchronous" or n_wells <= 1:
        for i, (mp, well_rois) in enumerate(well_items, 1):
            logger.info(
                "[%d/%d] well %s%s: processing %d catcher(s)…",
                i, n_wells, _row_name(mp[0]), _col_name(mp[1]), len(well_rois),
            )
            ws = _process_one_well(
                m_idx=mp[0], p_idx=mp[1], well_rois=well_rois, **common_kwargs,
            )
            for k in summary:
                summary[k] += ws.get(k, 0)
            logger.info(
                "[%d/%d] well %s%s done: %s",
                i, n_wells, _row_name(mp[0]), _col_name(mp[1]), ws,
            )
    else:
        client, cluster = _get_dask_client(
            scheduler=scheduler,
            num_workers=num_workers if num_workers is not None else 4,
            slurm_memory=slurm_memory,
            slurm_cores=slurm_cores,
            slurm_walltime=slurm_walltime,
            slurm_extra=slurm_extra,
        )
        try:
            logger.info(
                "Fanning out %d wells via dask scheduler='%s' (workers=%d)",
                n_wells, scheduler, num_workers if num_workers is not None else 4,
            )
            from dask.distributed import as_completed as dask_as_completed
            futures = {
                client.submit(
                    _process_one_well,
                    m_idx=mp[0], p_idx=mp[1], well_rois=well_rois,
                    pure=False, **common_kwargs,
                ): mp
                for mp, well_rois in well_items
            }
            done = 0
            for fut in dask_as_completed(list(futures.keys())):
                mp = futures[fut]
                done += 1
                try:
                    ws = fut.result()
                except Exception:
                    logger.exception(
                        "Well %s%s worker raised; counting as 0 new fields",
                        _row_name(mp[0]), _col_name(mp[1]),
                    )
                    continue
                for k in summary:
                    summary[k] += ws.get(k, 0)
                logger.info(
                    "[%d/%d] well %s%s done: %s",
                    done, n_wells, _row_name(mp[0]), _col_name(mp[1]), ws,
                )
        finally:
            if client is not None:
                client.close()
            if cluster is not None:
                cluster.close()

    if not dry_run and summary["new_fields"]:
        new_fc = _refresh_plate_field_count(zarr_path)
        logger.info("Updated plate field_count → %d", new_fc)

    logger.info("Summary: %s", summary)
    return summary


# ---------------------------------------------------------------------------
# Per-well worker (called once per well; safe to run concurrently)
# ---------------------------------------------------------------------------

def _process_one_well(
    *,
    m_idx: int,
    p_idx: int,
    well_rois: List[dict],
    zarr_path: str,
    experiment_name: str,
    raw_dir: str | None,
    experiment_shape: Tuple[int, int, int, int] | None,
    channel_names: list | None,
    rotation_deg: int | None,
    patch_size: int,
    level_chunks: Dict[int, Tuple[int | None, ...]],
    factors: List[int],
    axes: list[dict],
    datasets: list[dict],
    pixel_size: float,
    z_spacing: float,
    time_step: float,
    allow_fast_path: bool,
    allow_slow_path: bool,
    force_slow: bool,
    dry_run: bool,
) -> dict:
    """Process every ROI in ONE well; returns a summary delta dict.

    Safe to run concurrently as a dask task against the same plate so long
    as each call targets a distinct well (each worker writes only to its
    own well subdirectory).  Worker-locally constructs an
    :class:`ImagePaths` from ``experiment_shape`` + ``channel_names`` so
    that no Django objects are pickled across processes.
    """
    row = _row_name(m_idx)
    col = _col_name(p_idx)
    well_path = f"{row}/{col}"
    summary = {
        "new_fields": 0, "fast_path": 0, "slow_path": 0,
        "skipped_existing": 0, "skipped_no_data": 0, "skipped_off_edge": 0,
    }

    # Lazy-construct ImagePaths only if we end up needing it (slow path, or a
    # missing pre-warmed experiment_shape).  Pre-warmed metadata
    # (experiment_shape + channel_names) lets us skip the DB roundtrips that
    # those properties would otherwise trigger.
    _image_paths_cache: list[ImagePaths] = []
    def _get_image_paths() -> ImagePaths:
        if _image_paths_cache:
            return _image_paths_cache[0]
        try:
            ylm.db.connect()
        except Exception:
            pass
        ip = ImagePaths(
            experiment_name, root_dir=raw_dir,
            experiment_shape=experiment_shape,
            channel_names=channel_names,
        )
        _image_paths_cache.append(ip)
        return ip

    # Each worker opens its own root group (zarr LocalStore is concurrent-safe
    # for non-overlapping path writes).
    store, _ = _make_store(zarr_path)
    root = zarr.open_group(store, mode="r+")

    # Resolve the well group (create it lazily unless this is a dry run — an
    # ROI-only plate has no field 0 to key off of, so an as-yet-unwritten well
    # is simply an empty or absent group).
    try:
        well_group = root[well_path]
    except KeyError:
        well_group = None
    if well_group is None and not dry_run:
        well_group = root.require_group(well_path)

    # ROI field geometry / metadata come from the experiment (no field 0 to
    # read).  Prefer the pre-warmed experiment_shape; fall back to a DB-backed
    # ImagePaths only if it wasn't provided.  exp_shape order is (P, Z, C, T).
    if experiment_shape is not None:
        _, Z, C, T = experiment_shape
    else:
        _, Z, C, T = _get_image_paths().exp_shape
    cT = level_chunks[factors[0]][0]
    T_padded = _pad_t(T, cT) if cT else T
    T_real = T_padded
    dtype = ImagePaths.DTYPE
    comp = _make_compressor("zstd", 3)
    omero = _make_omero(channel_names, C) if channel_names else None

    existing = _existing_roi_ids(well_group) if well_group is not None else {}
    next_idx = _next_field_idx(
        well_group.keys() if well_group is not None else [],
    )
    roi_field_shape = (T_padded, C, Z, patch_size, patch_size)

    drifts_yx: np.ndarray | None = None
    if any(roi["drifts_yx_json"] for roi in well_rois):
        for roi in well_rois:
            drifts_yx = _load_drifts(roi["drifts_yx_json"], T_real)
            if drifts_yx is not None:
                break

    fast_rois: List[dict] = []
    slow_rois: List[dict] = []
    for roi in well_rois:
        if roi["id"] in existing:
            summary["skipped_existing"] += 1
            continue
        # Route by whether the DB has a processed_tif path — do NOT stat it
        # here (per-file existence checks over a remote store are the bottleneck
        # for large experiments).  A missing file is handled at load time below.
        has_tif = bool(roi["processed_tif"])
        if has_tif and allow_fast_path and not force_slow:
            fast_rois.append(roi)
        elif allow_slow_path:
            slow_rois.append(roi)
        else:
            summary["skipped_no_data"] += 1

    if not fast_rois and not slow_rois:
        return summary

    logger.info(
        "Well %s: %d new ROIs (%d fast, %d slow); existing=%d; next field=%d",
        well_path, len(fast_rois) + len(slow_rois),
        len(fast_rois), len(slow_rois), len(existing), next_idx,
    )

    if dry_run:
        summary["new_fields"] += len(fast_rois) + len(slow_rois)
        summary["fast_path"] += len(fast_rois)
        summary["slow_path"] += len(slow_rois)
        return summary

    # ---- FAST PATH ----------------------------------------------------
    if fast_rois:
        n_fast = len(fast_rois)
        # Sort by ROI id for deterministic field-idx assignment.
        for j, roi in enumerate(sorted(fast_rois, key=lambda r: r["id"]), 1):
            logger.debug(
                "Well %s: fast ROI %d/%d (id=%s) → field %d",
                well_path, j, n_fast, roi["id"], next_idx,
            )
            try:
                tif = _load_processed_tif_as_tczyx(roi["processed_tif"])
            except Exception as exc:
                # The processed_tif is missing/unreadable.  Re-derive from raw
                # frames if the slow path is available; otherwise skip.  (This
                # replaces the old up-front existence check, which was routing
                # such ROIs to the slow path but cost one stat per catcher.)
                if allow_slow_path and not force_slow:
                    logger.info(
                        "Fast load failed for ROI id=%s (%s); deferring to slow path",
                        roi["id"], exc,
                    )
                    slow_rois.append(roi)
                else:
                    logger.warning("Failed to load %s: %s", roi["processed_tif"], exc)
                    summary["skipped_no_data"] += 1
                continue
            if tif.shape[-2:] != (patch_size, patch_size):
                logger.warning(
                    "ROI id=%s tif spatial shape %s != patch_size %d; skipping",
                    roi["id"], tif.shape[-2:], patch_size,
                )
                summary["skipped_no_data"] += 1
                continue
            tif = _pad_t_array(tif, T_padded)
            if tif.shape[1:3] != (C, Z):
                logger.warning(
                    "ROI id=%s tif (C,Z)=%s vs expected (%d,%d); skipping",
                    roi["id"], tif.shape[1:3], C, Z,
                )
                summary["skipped_no_data"] += 1
                continue
            data = tif.astype(dtype, copy=False)
            roi_attrs = {
                "processed_catcher_id": int(roi["id"]),
                "processor_version_id": (
                    int(roi["processor_version_id"])
                    if roi["processor_version_id"] is not None else None
                ),
                "x_abs": int(roi["x_abs"]),
                "y_abs": int(roi["y_abs"]),
                "pos_idx": int(roi["pos_idx"]),
                "position_number": int(roi["position_number"]),
                "channel_number": (
                    int(roi["channel_number"])
                    if roi["channel_number"] is not None else None
                ),
                "name": roi["name"],
                "patch_size": int(patch_size),
                "source": "fast",
                "written_at": datetime.datetime.now(datetime.UTC).isoformat() + "Z",
            }
            field_group = _create_roi_field(
                well_group, next_idx, roi_field_shape, dtype, comp,
                datasets, axes, omero, roi_attrs, factors,
                level_chunks=level_chunks,
            )
            _write_roi_data(field_group, data, factors)
            next_idx += 1
            summary["fast_path"] += 1
            summary["new_fields"] += 1

    # ---- SLOW PATH ----------------------------------------------------
    if slow_rois:
        ip = _get_image_paths()
        if rotation_deg is None:
            try:
                rotation_deg = int(ip.rotation or 0)
            except Exception:
                rotation_deg = 0
        Z_ip, C_ip, T_ip = ip.exp_shape[1:]
        Y_ip, X_ip = ip.IMAGE_SHAPE
        T_real_ip = min(T_ip, T_padded)

        if drifts_yx is None:
            logger.warning(
                "Well %s slow-path requested but no drifts_yx in DB; "
                "applying zero drift (results may be misregistered)",
                well_path,
            )
            drifts_yx = np.zeros((T_real_ip, 2), dtype=float)

        p_abs = m_idx * POSITIONS_PER_MICROFLUIDICS_CHANNEL + p_idx
        half = patch_size // 2
        in_bounds = []
        for roi in slow_rois:
            x_abs, y_abs = roi["x_abs"], roi["y_abs"]
            if (y_abs - half >= 0 and y_abs + half <= Y_ip
                    and x_abs - half >= 0 and x_abs + half <= X_ip):
                in_bounds.append(roi)
            else:
                logger.warning(
                    "ROI id=%s x_abs=%d y_abs=%d off-edge for image %dx%d; skipping",
                    roi["id"], x_abs, y_abs, Y_ip, X_ip,
                )
                summary["skipped_off_edge"] += 1
        if in_bounds:
            stacks = _build_well_roi_stacks_slow(
                image_paths=ip,
                p_abs=p_abs,
                drifts_yx=drifts_yx,
                rois=in_bounds,
                rotation_deg=rotation_deg or 0,
                patch_size=patch_size,
                T_real=T_real_ip,
                Z=Z_ip, C=C_ip, Y=Y_ip, X=X_ip,
            )
            for roi in sorted(in_bounds, key=lambda r: r["id"]):
                data = stacks[roi["id"]]
                if data.shape[0] < T_padded:
                    data = _pad_t_array(data, T_padded)
                roi_attrs = {
                    "processed_catcher_id": int(roi["id"]),
                    "processor_version_id": (
                        int(roi["processor_version_id"])
                        if roi["processor_version_id"] is not None else None
                    ),
                    "x_abs": int(roi["x_abs"]),
                    "y_abs": int(roi["y_abs"]),
                    "pos_idx": int(roi["pos_idx"]),
                    "position_number": int(roi["position_number"]),
                    "channel_number": (
                        int(roi["channel_number"])
                        if roi["channel_number"] is not None else None
                    ),
                    "name": roi["name"],
                    "patch_size": int(patch_size),
                    "rotation_deg": int(rotation_deg or 0),
                    "source": "slow",
                    "written_at": datetime.datetime.now(datetime.UTC).isoformat() + "Z",
                }
                field_group = _create_roi_field(
                    well_group, next_idx, roi_field_shape, dtype, comp,
                    datasets, axes, omero, roi_attrs, factors,
                    level_chunks=level_chunks,
                )
                _write_roi_data(field_group, data.astype(dtype, copy=False), factors)
                next_idx += 1
                summary["slow_path"] += 1
                summary["new_fields"] += 1

    if fast_rois or slow_rois:
        _refresh_well_images(well_group)

    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Add ROI patches as additional HCS fields to an OME-Zarr plate.",
    )
    parser.add_argument("--experiment", "-e", required=True)
    parser.add_argument("--zarr-path", "-o", required=True)
    parser.add_argument("--raw-dir", default=None,
                        help="Raw TIFF root (only needed for slow path).")
    parser.add_argument("--no-fast-path", action="store_true",
                        help="Disable the fast path (load processed_tif).")
    parser.add_argument("--no-slow-path", action="store_true",
                        help="Skip ROIs that lack a processed_tif.")
    parser.add_argument("--force-slow", action="store_true",
                        help="Always use the slow path even if processed_tif exists.")
    parser.add_argument("--patch-size", type=int, default=DEFAULT_PATCH_SIZE)
    parser.add_argument(
        "--roi-level-chunks", action="append", metavar="FACTOR:T,C,Z,Y,X",
        default=None,
        help=(
            "Per-level chunk shape for ROI fields (5D: T, C, Z, Y, X).  "
            "Repeatable.  Use 'None' for full extent of a dim.  "
            "E.g.: --roi-level-chunks 1:16,None,None,256,256 "
            "--roi-level-chunks 8:64,None,None,32,32.  "
            f"Default: {dict(DEFAULT_ROI_LEVEL_CHUNKS)}"
        ),
    )
    parser.add_argument("--num-workers", type=int, default=None,
                        help="Number of dask workers for local/slurm schedulers (default: 4).")
    parser.add_argument("--scheduler", default="synchronous",
                        choices=["synchronous", "local", "slurm"],
                        help=(
                            "Dask scheduler: 'synchronous' (default, single-threaded), "
                            "'local' (LocalCluster), or 'slurm' (SLURMCluster via dask-jobqueue)."
                        ))
    parser.add_argument("--slurm-memory", default="8G",
                        help="Memory per SLURM worker job (default: 8G).")
    parser.add_argument("--slurm-cores", type=int, default=1,
                        help="CPU cores per SLURM worker job (default: 1).")
    parser.add_argument("--slurm-walltime", default="12:00:00",
                        help="Wall-clock limit per SLURM worker (default: 12:00:00).")
    parser.add_argument("--pixel-size", type=float, default=None,
                        help="µm/pixel (Y/X). Default: from experiment scope.")
    parser.add_argument("--z-spacing-um", type=float, default=None,
                        help="µm between Z planes. Default: from experiment config.")
    parser.add_argument("--time-step-seconds", type=float, default=None,
                        help="Seconds between timepoints. Default: from experiment config.")
    parser.add_argument("--include-failed", action="store_true",
                        help="Include catchers marked failed=True in the DB.")
    parser.add_argument(
        "--processor-version", type=int, default=None, metavar="N",
        help=(
            "Only include catchers from this CatcherProcessingVersion id "
            "(the 'v<N>' in catcher names / processed_tif filenames). "
            "Default: all versions."
        ),
    )
    parser.add_argument(
        "--max-rois-per-well", type=int, default=None, metavar="N",
        help=(
            "Test mode: process at most N ROIs (lowest DB id first) per well. "
            "Default: all ROIs."
        ),
    )
    parser.add_argument(
        "--first-roi-only", action="store_true",
        help="Test mode shortcut for --max-rois-per-well 1.",
    )
    parser.add_argument("--dry-run", action="store_true",
                        help="Plan only; write nothing.")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    )

    ylm.db.connect()

    # --first-roi-only is a shortcut for --max-rois-per-well 1.
    max_rois_per_well = args.max_rois_per_well
    if args.first_roi_only:
        if max_rois_per_well is not None and max_rois_per_well != 1:
            parser.error("--first-roi-only conflicts with --max-rois-per-well")
        max_rois_per_well = 1

    # Parse --roi-level-chunks specs
    lc: Dict[int, Tuple[int | None, ...]] | None = None
    if args.roi_level_chunks:
        lc = {}
        for spec in args.roi_level_chunks:
            factor_str, chunk_str = spec.split(":")
            factor = int(factor_str)
            chunks = tuple(
                None if x.strip().lower() == "none" else int(x)
                for x in chunk_str.split(",")
            )
            if len(chunks) != 5:
                parser.error(
                    f"--roi-level-chunks for factor {factor} must have 5 values "
                    f"(T,C,Z,Y,X), got {len(chunks)}: {chunks}"
                )
            lc[factor] = chunks

    summary = add_rois_to_plate(
        experiment_name=args.experiment,
        zarr_path=args.zarr_path,
        raw_dir=args.raw_dir,
        allow_fast_path=not args.no_fast_path,
        allow_slow_path=not args.no_slow_path,
        force_slow=args.force_slow,
        patch_size=args.patch_size,
        level_chunks=lc,
        num_workers=args.num_workers,
        pixel_size=args.pixel_size,
        z_spacing=args.z_spacing_um,
        time_step=args.time_step_seconds,
        skip_failed=not args.include_failed,
        processor_version_id=args.processor_version,
        max_rois_per_well=max_rois_per_well,
        dry_run=args.dry_run,
        scheduler=args.scheduler,
        slurm_memory=args.slurm_memory,
        slurm_cores=args.slurm_cores,
        slurm_walltime=args.slurm_walltime,
    )
    print("Summary:", json.dumps(summary, indent=2))
    return 0 if summary["new_fields"] >= 0 else 1


if __name__ == "__main__":
    sys.exit(main())
