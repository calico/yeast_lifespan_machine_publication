"""
Live-acquisition Zarr watcher (HCS layout).

Monitors the ``ExperimentStatusUpdate`` table for "Timepoint N Completed"
messages and incrementally writes completed chunks into a pre-created
HCS OME-Zarr plate.

Architecture
~~~~~~~~~~~~
The watcher runs on the **server** (not the acquisition machine).  TIFFs
land on ZFS via network transfer.  The watcher polls the database for
timepoint-completion messages, determines which (well, level, T-chunk)
slots are now complete, verifies the TIFF files exist on disk, and writes
them.

Different pyramid levels have different chunk sizes along T and therefore
different triggering conditions.  For example, a level-0 chunk with
``T=16`` becomes writable after 16 timepoints, while a level-1 (8×) chunk
with ``T=1`` can be written after every single timepoint.

Each well/field is independent in the HCS layout, so chunks are tracked
per ``(m_idx, p_idx, level_idx, t_chunk_idx)``.

Usage
-----

1. Create the empty plate first (or let the watcher do it)::

    python -m yeast_lifespan_machine.utils.zarr.conversion \\
        --experiment 20260130_ATP \\
        --output /path/to/20260130_ATP.ome.zarr \\
        --level-chunks 1:16,None,None,2048,2048 \\
        --level-chunks 8:1,None,None,256,256 \\
        --overwrite

2. Start the watcher::

    python -m yeast_lifespan_machine.utils.zarr.watcher \\
        --experiment 20260130_ATP \\
        --zarr-path /path/to/20260130_ATP.ome.zarr \\
        --overwrite  # optional
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import signal
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Set, Tuple

import fsspec
import numpy as np
import zarr

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import tifffile
from yeast_lifespan_machine.analysis.processor_pipeline.data_access import ImagePaths
from yeast_lifespan_machine.utils.zarr.conversion import (
    DEFAULT_FIELD,
    DEFAULT_LEVEL_CHUNKS,
    POSITIONS_PER_MICROFLUIDICS_CHANNEL,
    _col_name,
    _downsample,
    _make_store,
    _pad_t,
    _row_name,
    clamp_chunks,
    create_hcs_plate,
    resolve_level_chunks,
    store_exists,
)

logger = logging.getLogger(__name__)

STATE_FORMAT_VERSION = 2  # bumped from 1 (legacy 7D layout)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class WatcherConfig:
    """All tuneable parameters for the watcher."""

    experiment_name: str = ""
    zarr_path: str = ""
    raw_dir: str | None = None
    state_file: str | None = None

    # Per-level chunk shapes (5D: T, C, Z, Y, X).  Keys = downsample factor.
    level_chunks: Dict[int, Tuple[int | None, ...]] = field(
        default_factory=lambda: dict(DEFAULT_LEVEL_CHUNKS)
    )

    poll_interval_seconds: float = 30.0

    # File verification
    verify_files: bool = True
    file_settle_seconds: float = 5.0

    max_retries_per_chunk: int = 3

    # Stop the watcher if the experiment's first status update is older
    # than this many days (prevents running forever if acquisition is
    # interrupted).
    max_experiment_age_days: float = 14.0

    # Plate creation
    overwrite: bool = False
    pixel_size: float = 1.0
    z_spacing: float = 1.0
    time_step: float = 1.0

    # State file handling
    reset_state: bool = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TP_COMPLETED_RE = re.compile(r"Timepoint\s+(\d+)\s+Completed", re.IGNORECASE)


def _parse_completed_timepoint(message: str) -> int | None:
    m = _TP_COMPLETED_RE.search(message)
    return int(m.group(1)) if m else None


def _t_chunk_ranges(t_padded: int, t_chunk: int) -> List[Tuple[int, int]]:
    """Return ``(start, stop)`` ranges along T."""
    return [(s, min(s + t_chunk, t_padded)) for s in range(0, t_padded, t_chunk)]


# ---------------------------------------------------------------------------
# Chunk tracker
# ---------------------------------------------------------------------------

class ChunkTracker:
    """Tracks which per-well, per-level, T-chunk slots have been written.

    Every well in the plate is independent (no cross-well dependencies),
    so a chunk is "ready" once all the timepoints in its T range have
    been completed in the database.
    """

    def __init__(
        self,
        M: int,
        P_per_M: int,
        P_full: int,
        field_shape: Tuple[int, int, int, int, int],
        level_chunks: Dict[int, Tuple[int, ...]],
    ):
        """
        Parameters
        ----------
        M, P_per_M, P_full : plate shape (rows, cols, real wells)
        field_shape : (T, C, Z, Y, X) at full resolution (T pre-padding)
        level_chunks : {factor: (cT, cC, cZ, cY, cX)}
        """
        self.M = M
        self.P_per_M = P_per_M
        self.P_full = P_full
        self.field_shape = field_shape
        self.level_chunks = level_chunks
        self.factors = sorted(level_chunks)

        T, C, Z, Y, X = field_shape
        # Per-level metadata: padded shape, clamped chunks, T ranges.
        self.level_info: Dict[int, dict] = {}
        cT_lvl0 = level_chunks[self.factors[0]][0]
        T_padded = _pad_t(T, cT_lvl0)
        self.T_padded = T_padded
        for level_idx, factor in enumerate(self.factors):
            chunks = level_chunks[factor]
            level_shape = (T_padded, C, Z, Y // factor, X // factor)
            clamped = clamp_chunks(chunks, level_shape)
            self.level_info[factor] = {
                "level_idx": level_idx,
                "factor": factor,
                "level_shape": level_shape,
                "chunks": clamped,
                "t_chunk_size": clamped[0],
                "t_ranges": _t_chunk_ranges(T_padded, clamped[0]),
            }

        # key = (m_idx, p_idx, level_idx, t_idx)
        self.written: Set[Tuple[int, int, int, int]] = set()
        self.retries: Dict[Tuple[int, int, int, int], int] = {}

    def total_chunks(self) -> int:
        n_wells = sum(
            1 for m in range(self.M) for p in range(self.P_per_M)
            if m * self.P_per_M + p < self.P_full
        )
        per_well = sum(len(info["t_ranges"]) for info in self.level_info.values())
        return n_wells * per_well

    def get_ready_chunks(
        self,
        completed_timepoints: Set[int],
    ) -> List[dict]:
        """Return descriptors for chunks whose T range is fully completed."""
        ready: List[dict] = []
        T_real = self.field_shape[0]

        for m_idx in range(self.M):
            row = _row_name(m_idx)
            for p_idx in range(self.P_per_M):
                p_abs = m_idx * self.P_per_M + p_idx
                if p_abs >= self.P_full:
                    continue
                col = _col_name(p_idx)
                for factor, info in self.level_info.items():
                    level_idx = info["level_idx"]
                    for t_idx, (t_start, t_stop) in enumerate(info["t_ranges"]):
                        key = (m_idx, p_idx, level_idx, t_idx)
                        if key in self.written:
                            continue
                        required = set(range(t_start, min(t_stop, T_real)))
                        if not required:
                            # Entirely in the padded region — write once
                            # at least one real timepoint exists.
                            if not completed_timepoints:
                                continue
                        if required.issubset(completed_timepoints):
                            ready.append({
                                "m_idx": m_idx,
                                "p_idx": p_idx,
                                "p_abs": p_abs,
                                "row": row,
                                "col": col,
                                "factor": factor,
                                "level_idx": level_idx,
                                "t_start": t_start,
                                "t_stop": t_stop,
                                "level_shape": info["level_shape"],
                                "chunks": info["chunks"],
                                "key": key,
                            })
        return ready

    def mark_written(self, key: Tuple[int, int, int, int]) -> None:
        self.written.add(key)

    def increment_retry(self, key: Tuple[int, int, int, int]) -> int:
        self.retries[key] = self.retries.get(key, 0) + 1
        return self.retries[key]

    # -- State persistence -----------------------------------------------

    def save_state(self, path: str, status: str = "running",
                   completed_at: str | None = None) -> None:
        data = {
            "format_version": STATE_FORMAT_VERSION,
            "written": [list(k) for k in sorted(self.written)],
            "retries": {json.dumps(list(k)): v for k, v in self.retries.items()},
            "status": status,
        }
        if completed_at is not None:
            data["completed_at"] = completed_at
        tmp = path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)

    def load_state(self, path: str) -> int:
        """Restore state from JSON.  Raises if the file is incompatible."""
        if not os.path.exists(path):
            return 0
        with open(path) as f:
            data = json.load(f)
        version = data.get("format_version")
        if version != STATE_FORMAT_VERSION:
            raise RuntimeError(
                f"State file {path} has format_version={version!r}, expected "
                f"{STATE_FORMAT_VERSION}.  This watcher writes HCS plates "
                f"and is not compatible with older 7D state files.  "
                f"Delete the file or pass --reset-state to start fresh."
            )
        loaded = 0
        for k in data.get("written", []):
            self.written.add(tuple(k))
            loaded += 1
        for k_str, v in data.get("retries", {}).items():
            self.retries[tuple(json.loads(k_str))] = v
        return loaded


# ---------------------------------------------------------------------------
# Chunk writer (per well, per level, per T-chunk)
# ---------------------------------------------------------------------------

def write_chunk(
    zarr_path: str,
    image_paths: ImagePaths,
    chunk_desc: dict,
    verify_files: bool = True,
    file_settle_seconds: float = 5.0,
) -> bool:
    """Read TIFFs for one chunk and write to one field's array.

    Returns True on success.
    """
    import dask.array as da

    row = chunk_desc["row"]
    col = chunk_desc["col"]
    p_abs = chunk_desc["p_abs"]
    level_idx = chunk_desc["level_idx"]
    factor = chunk_desc["factor"]
    t_start = chunk_desc["t_start"]
    t_stop = chunk_desc["t_stop"]
    level_shape = chunk_desc["level_shape"]
    chunks = chunk_desc["chunks"]

    P_full = image_paths.exp_shape[0]
    Z = image_paths.exp_shape[1]
    C = image_paths.exp_shape[2]
    T_real = image_paths.exp_shape[3]
    Y, X = image_paths.IMAGE_SHAPE

    if p_abs >= P_full:
        return True  # padded well — nothing to do

    t_data_stop = min(t_stop, T_real)
    t_chunk_size = t_stop - t_start  # may include padded zeros

    # -- Verify files exist ------------------------------------------------
    if verify_files and t_start < T_real:
        missing: List[str] = []
        for t in range(t_start, t_data_stop):
            for z in range(Z):
                for c in range(C):
                    path = image_paths.get_img_absolute_path(p_abs, t, z, c)
                    if path is None:
                        continue
                    try:
                        fs, _ = fsspec.core.url_to_fs(path)
                        if not fs.exists(path):
                            missing.append(path)
                    except Exception:
                        missing.append(path)
        if missing:
            logger.warning(
                "Chunk %s/%s/%s/L%d T=%d:%d: %d files missing, skipping",
                row, col, DEFAULT_FIELD, level_idx, t_start, t_stop, len(missing),
            )
            for m_path in missing[:5]:
                logger.warning("  missing: %s", m_path)
            return False
        if file_settle_seconds > 0:
            time.sleep(file_settle_seconds)

    # -- Read TIFFs into (t_chunk, C, Z, Y, X) ----------------------------
    data = np.zeros((t_chunk_size, C, Z, Y, X), dtype=ImagePaths.DTYPE)
    for lt, t in enumerate(range(t_start, t_stop)):
        if t >= T_real:
            continue  # padded zero
        for z in range(Z):
            for c in range(C):
                path = image_paths.get_img_absolute_path(p_abs, t, z, c)
                if path is None:
                    continue
                try:
                    with fsspec.open(path, "rb") as f:
                        img = tifffile.imread(f).squeeze()
                    data[lt, c, z] = img[:Y, :X].astype(ImagePaths.DTYPE)
                except FileNotFoundError:
                    pass  # leave as zeros
                except Exception:
                    logger.warning("Failed to read %s – filling with zeros", path)

    # -- Downsample if needed ---------------------------------------------
    if factor > 1:
        data_da = da.from_array(data, chunks=data.shape)
        data_da = _downsample(data_da, factor)
        data = data_da.compute()

    # -- Write to Zarr ----------------------------------------------------
    store, _ = _make_store(zarr_path)
    root = zarr.open_group(store, mode="r+")
    arr = root[f"{row}/{col}/{DEFAULT_FIELD}/{level_idx}"]

    region = (
        slice(t_start, t_start + data.shape[0]),
        slice(0, data.shape[1]),
        slice(0, data.shape[2]),
        slice(0, data.shape[3]),
        slice(0, data.shape[4]),
    )
    arr[region] = data

    logger.info(
        "Wrote %s/%s/%s/L%d (%d×)  T=%d:%d  shape=%s",
        row, col, DEFAULT_FIELD, level_idx, factor,
        t_start, t_stop, data.shape,
    )
    return True


# ---------------------------------------------------------------------------
# Database polling
# ---------------------------------------------------------------------------

def get_completed_timepoints(experiment_name: str) -> Set[int]:
    """Query the DB for ALL completed timepoints for the experiment."""
    from django import db as django_db

    django_db.close_old_connections()
    updates = ylm.db.models.ExperimentStatusUpdate.objects.filter(
        experiment__name=experiment_name,
    ).values_list("message", flat=True)

    completed: Set[int] = set()
    for msg in updates:
        tp = _parse_completed_timepoint(msg)
        if tp is not None:
            completed.add(tp)
    return completed


def is_experiment_acquired(experiment_name: str) -> bool:
    from django import db as django_db

    django_db.close_old_connections()
    try:
        exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
        return exp.acquired
    except Exception:
        return False


def get_experiment_age_days(experiment_name: str) -> float | None:
    from django.utils import timezone
    from django import db as django_db

    django_db.close_old_connections()
    first = (
        ylm.db.models.ExperimentStatusUpdate.objects
        .filter(experiment__name=experiment_name)
        .order_by("timestamp")
        .values_list("timestamp", flat=True)
        .first()
    )
    if first is None:
        return None
    return (timezone.now() - first).total_seconds() / 86400.0


# ---------------------------------------------------------------------------
# Main watcher loop
# ---------------------------------------------------------------------------

def run_watcher(cfg: WatcherConfig):
    """Main watcher loop."""
    import math

    logger.info("=" * 60)
    logger.info("Zarr Watcher (HCS) starting for experiment '%s'", cfg.experiment_name)
    logger.info("Plate: %s", cfg.zarr_path)
    logger.info("Poll interval: %.0f s", cfg.poll_interval_seconds)
    logger.info("Levels: %s", sorted(cfg.level_chunks.keys()))
    logger.info("=" * 60)

    # If factor 1 (full-res) is not specified, add it but mark to skip
    # writing it — the level-1 array exists for spec compliance but is
    # left empty to save storage.
    auto_added_level_1 = False
    if 1 not in cfg.level_chunks:
        cfg.level_chunks[1] = DEFAULT_LEVEL_CHUNKS[1]
        auto_added_level_1 = True
        logger.info(
            "Full-resolution level (1×) not specified.  Adding with default "
            "chunks but will leave blank (no data written, saves storage)."
        )

    # -- Resolve experiment metadata --------------------------------------
    image_paths = ImagePaths(cfg.experiment_name, root_dir=cfg.raw_dir)
    P, Z, C, T = image_paths.exp_shape
    Y, X = image_paths.IMAGE_SHAPE

    P_per_M = POSITIONS_PER_MICROFLUIDICS_CHANNEL
    M = math.ceil(P / P_per_M)
    P_full = P
    field_shape = (T, C, Z, Y, X)
    cfg.level_chunks = resolve_level_chunks(cfg.level_chunks, field_shape)

    logger.info(
        "Plate shape: P=%d, M=%d, P_per_M=%d  field_shape=(T=%d, C=%d, Z=%d, Y=%d, X=%d)",
        P_full, M, P_per_M, T, C, Z, Y, X,
    )

    # -- Create plate if needed -------------------------------------------
    if not store_exists(cfg.zarr_path) or cfg.overwrite:
        logger.info("Creating empty HCS plate at %s", cfg.zarr_path)
        create_hcs_plate(
            output_path=cfg.zarr_path,
            experiment_name=cfg.experiment_name,
            field_shape=field_shape,
            P_full=P_full,
            M=M,
            P_per_M=P_per_M,
            dtype=ImagePaths.DTYPE,
            level_chunks=cfg.level_chunks,
            overwrite=cfg.overwrite,
            channel_names=image_paths.channel_names,
            pixel_size=cfg.pixel_size,
            z_spacing=cfg.z_spacing,
            time_step=cfg.time_step,
        )

    # -- Tracker ----------------------------------------------------------
    tracker = ChunkTracker(
        M=M, P_per_M=P_per_M, P_full=P_full,
        field_shape=field_shape,
        level_chunks=cfg.level_chunks,
    )

    # -- State file -------------------------------------------------------
    if cfg.state_file is not None:
        state_path = cfg.state_file
        logger.info("Using state file: %s", state_path)
    elif cfg.zarr_path.startswith(("gs://", "s3://", "http://", "https://")):
        state_path = f"{cfg.experiment_name}.watcher_state.json"
        logger.info("Remote zarr path; state file in cwd: %s", state_path)
    else:
        state_path = cfg.zarr_path.rstrip("/") + ".watcher_state.json"

    if cfg.reset_state and os.path.exists(state_path):
        logger.warning("--reset-state set: discarding existing %s", state_path)
        os.remove(state_path)

    loaded = tracker.load_state(state_path)
    if loaded:
        logger.info(
            "Restored %d previously written chunks from %s", loaded, state_path,
        )

    total_chunks = tracker.total_chunks()
    logger.info(
        "Tracking %d chunks across %d levels (%d already written)",
        total_chunks, len(cfg.level_chunks), len(tracker.written),
    )

    # -- Signal handlers --------------------------------------------------
    def signal_handler(signum, frame):
        logger.warning("Received signal %d, saving state and exiting...", signum)
        tracker.save_state(state_path)
        logger.info(
            "State saved.  Wrote %d / %d chunks before exit.",
            len(tracker.written), total_chunks,
        )
        sys.exit(0)

    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)

    # -- Poll loop --------------------------------------------------------
    prev_completed: Set[int] = set()

    try:
        while True:
            completed_timepoints = get_completed_timepoints(cfg.experiment_name)

            new_timepoints = completed_timepoints - prev_completed
            if new_timepoints:
                logger.info(
                    "New completed timepoints: %s  (total: %d)",
                    sorted(new_timepoints), len(completed_timepoints),
                )

            ready = tracker.get_ready_chunks(completed_timepoints)

            # Filter out auto-added level-1 chunks (mark as written, skip).
            if auto_added_level_1 and ready:
                to_skip = [c for c in ready if c["factor"] == 1]
                if to_skip:
                    logger.info(
                        "Auto-added level-1 (1×): skipping %d chunks "
                        "(leaving blank to save storage)",
                        len(to_skip),
                    )
                    for chunk_desc in to_skip:
                        tracker.mark_written(chunk_desc["key"])
                    tracker.save_state(state_path)
                    ready = [c for c in ready if c["factor"] != 1]

            if ready:
                ready.sort(key=lambda c: (
                    c["level_idx"], c["t_start"], c["m_idx"], c["p_idx"],
                ))
                logger.info(
                    "%d chunk(s) ready  (%d already written / %d total)",
                    len(ready), len(tracker.written), total_chunks,
                )

                for chunk_idx, chunk_desc in enumerate(ready, 1):
                    key = chunk_desc["key"]
                    logger.info(
                        "Processing %d/%d: %s/%s/L%d  T=%d:%d",
                        chunk_idx, len(ready),
                        chunk_desc["row"], chunk_desc["col"],
                        chunk_desc["level_idx"],
                        chunk_desc["t_start"], chunk_desc["t_stop"],
                    )
                    try:
                        ok = write_chunk(
                            zarr_path=cfg.zarr_path,
                            image_paths=image_paths,
                            chunk_desc=chunk_desc,
                            verify_files=cfg.verify_files,
                            file_settle_seconds=cfg.file_settle_seconds,
                        )
                    except Exception:
                        logger.exception(
                            "Error writing %s/%s/L%d T=%d:%d",
                            chunk_desc["row"], chunk_desc["col"],
                            chunk_desc["level_idx"],
                            chunk_desc["t_start"], chunk_desc["t_stop"],
                        )
                        ok = False

                    if ok:
                        tracker.mark_written(key)
                        tracker.save_state(state_path)
                    else:
                        retries = tracker.increment_retry(key)
                        if retries >= cfg.max_retries_per_chunk:
                            logger.error(
                                "Giving up on chunk %s after %d retries",
                                key, retries,
                            )
                            tracker.mark_written(key)  # skip
                            tracker.save_state(state_path)

            prev_completed = completed_timepoints

            # -- Stale-experiment guard ----------------------------------
            age_days = get_experiment_age_days(cfg.experiment_name)
            if age_days is not None and age_days > cfg.max_experiment_age_days:
                from django.utils import timezone as django_timezone
                tracker.save_state(
                    state_path,
                    status="completed",
                    completed_at=django_timezone.now().isoformat(),
                )
                logger.warning(
                    "Experiment '%s' started %.1f days ago (limit: %.1f).  "
                    "Stopping watcher.  Wrote %d / %d chunks.",
                    cfg.experiment_name, age_days, cfg.max_experiment_age_days,
                    len(tracker.written), total_chunks,
                )
                break

            # -- Acquired? ----------------------------------------------
            if is_experiment_acquired(cfg.experiment_name):
                final_completed = get_completed_timepoints(cfg.experiment_name)
                final_ready = tracker.get_ready_chunks(final_completed)
                for chunk_desc in final_ready:
                    try:
                        ok = write_chunk(
                            zarr_path=cfg.zarr_path,
                            image_paths=image_paths,
                            chunk_desc=chunk_desc,
                            verify_files=cfg.verify_files,
                            file_settle_seconds=cfg.file_settle_seconds,
                        )
                        if ok:
                            tracker.mark_written(chunk_desc["key"])
                            tracker.save_state(state_path)
                    except Exception:
                        logger.exception("Error in final write pass")

                from django.utils import timezone as django_timezone
                tracker.save_state(
                    state_path,
                    status="completed",
                    completed_at=django_timezone.now().isoformat(),
                )
                logger.info(
                    "Experiment '%s' marked as acquired.  Wrote %d / %d chunks.  Exiting.",
                    cfg.experiment_name, len(tracker.written), total_chunks,
                )
                break

            time.sleep(cfg.poll_interval_seconds)

    except Exception:
        logger.exception("Fatal error in watcher loop")
        raise
    finally:
        logger.info("Watcher shutting down, saving final state...")
        tracker.save_state(state_path)
        logger.info(
            "Final state saved: %d / %d chunks written",
            len(tracker.written), total_chunks,
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Watch for completed timepoints and incrementally write TIFF "
            "data into an HCS OME-Zarr plate."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--experiment", "-e", required=True,
                        help="Experiment name.")
    parser.add_argument("--zarr-path", "-o", required=True,
                        help="Path to the OME-Zarr HCS plate.")
    parser.add_argument("--raw-dir", default=None,
                        help="Root directory of raw TIFFs.")
    parser.add_argument("--state-file", default=None,
                        help="Path to watcher state file.")
    parser.add_argument(
        "--level-chunks", action="append", metavar="FACTOR:T,C,Z,Y,X",
        default=None,
        help=(
            "Per-level chunk shape (5D: T, C, Z, Y, X).  Repeatable.  Use "
            "'None' for full extent of a dim.  "
            "E.g.: --level-chunks 1:16,None,None,2048,2048 "
            "--level-chunks 8:1,None,None,256,256"
        ),
    )
    parser.add_argument("--poll-interval", type=float, default=30.0,
                        help="Seconds between DB polls (default: 30).")
    parser.add_argument("--no-verify-files", action="store_true",
                        help="Skip TIFF existence checks before writing.")
    parser.add_argument("--file-settle-seconds", type=float, default=5.0,
                        help="Wait N seconds after detecting all files (default: 5).")
    parser.add_argument("--max-age-days", type=float, default=14.0,
                        help="Stop the watcher after experiment age exceeds N days (default: 14).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Overwrite existing plate if it exists.")
    parser.add_argument("--reset-state", action="store_true",
                        help="Discard any existing watcher state file before starting.")
    parser.add_argument("--pixel-size", type=float, default=1.0)
    parser.add_argument("--z-spacing-um", type=float, default=1.0)
    parser.add_argument("--time-step-seconds", type=float, default=1.0)
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-8s [%(name)s] %(message)s",
    )

    lc: Dict[int, Tuple[int | None, ...]] | None = None
    if args.level_chunks:
        lc = {}
        for spec in args.level_chunks:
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
            lc[factor] = chunks

    ylm.db.connect()

    cfg = WatcherConfig(
        experiment_name=args.experiment,
        zarr_path=args.zarr_path,
        raw_dir=args.raw_dir,
        state_file=args.state_file,
        level_chunks=lc if lc is not None else dict(DEFAULT_LEVEL_CHUNKS),
        poll_interval_seconds=args.poll_interval,
        verify_files=not args.no_verify_files,
        file_settle_seconds=args.file_settle_seconds,
        max_experiment_age_days=args.max_age_days,
        overwrite=args.overwrite,
        reset_state=args.reset_state,
        pixel_size=args.pixel_size,
        z_spacing=args.z_spacing_um,
        time_step=args.time_step_seconds,
    )

    run_watcher(cfg)


if __name__ == "__main__":
    main()
