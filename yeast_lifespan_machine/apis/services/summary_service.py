"""
Business logic for the experiment summary dashboard.

Async SQLAlchemy version. Image-store, plotting_tools, and metadata_entry
async ports back the corresponding endpoints; this module composes them
with the SA-resident summary queries.
"""

import io
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy.helpers import string_to_array
from yeast_lifespan_machine.database.sqlalchemy.models import (
    CatcherProcessingVersion,
    ChannelLayout,
    DeviceLayout,
    ExperimentConfig,
    ExperimentImagingChannel,
    ExperimentStatusUpdate,
    ImagingChannel,
    LifespanPrediction,
    MicrofluidicChip,
    ProcessedCatcher,
    Scope,
)

from .image_cache import (
    encode_grid_as_png,
    img_to_bool_cache,
)

logger = logging.getLogger(__name__)


class ImageLoadError(Exception):
    """Raised when an image cannot be loaded."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


# ── Endpoints — migrated to async SQLAlchemy ────────────────────

async def list_experiments(session: AsyncSession) -> list[dict]:
    """Return all experiments with status flags, newest first."""
    # Channel-layout metadata (media/strain per microfluidic channel) is created
    # on the setup page and is required before processing can register its
    # stacks. Flag its presence so the UI can gate the "Trigger processing"
    # button on it.
    has_metadata = (
        select(ChannelLayout.id)
        .select_from(ChannelLayout)
        .join(DeviceLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .where(DeviceLayout.experiment_id == ExperimentConfig.id)
        .exists()
        .label("has_metadata")
    )
    rows = (await session.execute(
        select(
            ExperimentConfig.name,
            ExperimentConfig.acquired,
            ExperimentConfig.processed,
            ExperimentConfig.qc_performed,
            ExperimentConfig.owner_email,
            Scope.name.label("instrument"),
            has_metadata,
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .order_by(ExperimentConfig.id.desc())
    )).mappings().all()
    return [dict(r) for r in rows]


async def get_experiment_channels(
    session: AsyncSession, experiment_name: str
) -> dict:
    """Return channel names, z-slice count, and grid dimensions."""
    config_row = (await session.execute(
        select(
            ExperimentConfig.id,
            ExperimentConfig.img_to_bool,
            MicrofluidicChip.n_channels.label("n_mf_channels"),
        )
        .select_from(ExperimentConfig)
        .outerjoin(MicrofluidicChip, ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id)
        .where(ExperimentConfig.name == experiment_name)
    )).mappings().first()
    if config_row is None:
        raise NoResultFound(f"Experiment {experiment_name!r} not found")

    channel_names = [
        c[1] for c in await _get_img_names(session, config_row["id"])
    ]
    img_to_bool = await _get_img_to_bool(session, experiment_name)

    return {
        "channel_names": channel_names,
        "n_z_slices": img_to_bool.shape[1],
        "n_positions": img_to_bool.shape[0],
        "n_timepoints": img_to_bool.shape[3],
        "n_microfluidic_channels": config_row["n_mf_channels"],
    }


async def get_acquisition_grid_image(
    session: AsyncSession, experiment_name: str, c: int = 0, z: int = 0
) -> io.BytesIO:
    """Return the acquisition grid as a PNG image (n_positions x n_timepoints)."""
    img_to_bool = await _get_img_to_bool(session, experiment_name)
    progress_t, progress_p = await _get_progress(session, experiment_name)

    grid_slice = img_to_bool[:, z, c, :].astype(np.int8)
    for pos in range(grid_slice.shape[0]):
        for t in range(grid_slice.shape[1]):
            if grid_slice[pos, t]:
                if t < progress_t:
                    grid_slice[pos, t] = 2
                elif pos <= progress_p and t == progress_t:
                    grid_slice[pos, t] = 2

    return encode_grid_as_png(grid_slice)


async def get_messages(
    session: AsyncSession, experiment_name: str
) -> list[dict]:
    """Return status messages for an experiment."""
    rows = (await session.execute(
        select(
            ExperimentStatusUpdate.id,
            ExperimentStatusUpdate.timestamp,
            ExperimentStatusUpdate.message,
            ExperimentStatusUpdate.last_file_written,
        )
        .select_from(ExperimentStatusUpdate)
        .join(ExperimentConfig, ExperimentStatusUpdate.experiment_id == ExperimentConfig.id)
        .where(ExperimentConfig.name == experiment_name)
        .order_by(ExperimentStatusUpdate.id)
    )).mappings().all()
    if not rows:
        return []

    out = []
    for r in rows:
        ts = r["timestamp"]
        out.append({
            "id": r["id"],
            "timestamp": datetime.strftime(ts, "%Y-%m-%d %H:%M:%S") if ts else "",
            "message": r["message"],
            "last_file_written": r["last_file_written"],
        })
    return out


async def get_processor_versions(
    session: AsyncSession, experiment_name: str
) -> list[int]:
    """Return processor version IDs for an experiment (or [-1] if none)."""
    rows = (await session.execute(
        select(CatcherProcessingVersion.id)
        .select_from(CatcherProcessingVersion)
        .join(ExperimentConfig, CatcherProcessingVersion.experiment_id == ExperimentConfig.id)
        .where(ExperimentConfig.name == experiment_name)
    )).scalars().all()
    return list(rows) if rows else [-1]


async def get_predicted_ages(
    session: AsyncSession,
    experiment_name: str,
    p: int,
    t: int,
    z: int,
    version: int,
) -> list[dict]:
    """Return predicted ages at coordinates for overlay."""
    rows = (await session.execute(
        select(
            LifespanPrediction.id,
            LifespanPrediction.frame_start,
            LifespanPrediction.frame_stop,
            LifespanPrediction.event_type,
            LifespanPrediction.score,
            LifespanPrediction.age_at_frame,
            LifespanPrediction.cv_model_used_id,
            ProcessedCatcher.name.label("catcher_name"),
            ProcessedCatcher.id.label("catcher_id"),
        )
        .select_from(LifespanPrediction)
        .join(ProcessedCatcher, LifespanPrediction.catcher_id == ProcessedCatcher.id)
        .join(ExperimentConfig, ProcessedCatcher.experiment_id == ExperimentConfig.id)
        .where(ExperimentConfig.name == experiment_name)
        .where(ProcessedCatcher.position_number == p)
        .where(ProcessedCatcher.processor_version_id == version)
        .where(LifespanPrediction.z == z)
        .where(LifespanPrediction.c == 0)
    )).mappings().all()
    if not rows:
        return []

    df = pd.DataFrame(rows)
    df = _filter_by_best(df, groupby=["catcher_name"])

    try:
        df["age_at_frame"] = df.age_at_frame.apply(json.loads)
    except json.JSONDecodeError:
        return []

    df = df[(df.frame_start <= t) & (df.frame_stop >= t)]
    if df.empty:
        return []

    df["x"] = df.catcher_name.str.extract(r"Pos[0-9]+_?x([0-9]+)_?y[0-9]+").astype(int)
    df["y"] = df.catcher_name.str.extract(r"Pos[0-9]+_?x[0-9]+_?y([0-9]+)").astype(int)
    df["age"] = df[["age_at_frame", "frame_start"]].apply(
        lambda x: round(x[0][t - x[1] - 1]), axis=1
    )
    df["color"] = df[["frame_stop", "event_type"]].apply(
        lambda r: (
            {"wx": "#b05151", "x": "#000000", "w": "#ff0000"}.get(r[1], "#ff9900")
            if r[0] == t else "#96deb3"
        ),
        axis=1,
    )
    return df[["x", "y", "age", "color"]].to_dict("records")


async def stop_monitoring(
    session: AsyncSession, experiment_name: str
) -> bool:
    """Insert a 'STOP MONITORING' status update if not already present.

    Replaces Django's ExperimentConfig.stop_monitoring() — which was just a
    get_or_create over experimentstatusupdate_set with status=''.
    """
    config_id = (await session.execute(
        select(ExperimentConfig.id).where(ExperimentConfig.name == experiment_name)
    )).scalar_one_or_none()
    if config_id is None:
        raise NoResultFound(f"Experiment {experiment_name!r} not found")

    existing = (await session.execute(
        select(ExperimentStatusUpdate.id)
        .where(ExperimentStatusUpdate.experiment_id == config_id)
        .where(ExperimentStatusUpdate.status == "")
        .where(ExperimentStatusUpdate.message == "STOP MONITORING")
        .where(ExperimentStatusUpdate.last_file_written == "")
        .limit(1)
    )).scalar_one_or_none()
    if existing is not None:
        return True

    session.add(ExperimentStatusUpdate(
        experiment_id=config_id,
        status="",
        timestamp=datetime.utcnow(),
        message="STOP MONITORING",
        last_file_written="",
    ))
    await session.commit()
    return True


# ── Endpoints backed by helpers in other modules ────────────────

async def get_frame_jpeg(
    session: AsyncSession,
    experiment_name: str,
    p: int,
    t: int,
    z: int,
    c: int,
    brightness: int | None = None,
    full_res: bool = True,
    z_project: bool = False,
) -> io.BytesIO:
    """Return one summary frame as a JPEG.

    `p` is a flat position index across all microfluidic channels — split
    into (m, p_in_m) using POSITIONS_PER_CHANNEL the same way the raw-image
    layout does. `full_res=True` forces the TIFF backend; False tries zarr
    first and falls back to TIFF.
    """
    import cv2  # delayed — keep cv2 out of module load when unused

    from .image_store_async import build_image_store
    from yeast_lifespan_machine.utils.image_store import POSITIONS_PER_CHANNEL

    try:
        store = await build_image_store(
            session, experiment_name, full_res=full_res,
        )
    except NoResultFound:
        raise

    m = p // POSITIONS_PER_CHANNEL
    p_in_m = p % POSITIONS_PER_CHANNEL

    try:
        if z_project:
            stack = store[m, p_in_m, t, :, c, :, :]  # (Z, Y, X)
            frame = stack.max(axis=0).astype(np.float32)
        else:
            frame = store[m, p_in_m, t, z, c, :, :].astype(np.float32)
    except Exception as exc:
        logger.exception(
            "Failed to load summary frame for %s (p=%d, t=%d, z=%d, c=%d)",
            experiment_name, p, t, z, c,
        )
        raise ImageLoadError(
            f"Cannot load image for experiment {experiment_name!r} "
            f"(p={p}, t={t}, z={z}, c={c}): {exc}"
        )

    # Normalize to uint8 — matches viewer_service.get_frame_jpeg behavior.
    if brightness is not None and brightness == 0:
        bmax = max(1.0, float(frame.max()))
    elif brightness is None:
        bmax = 255.0 if store.dtype == np.uint8 else 65535.0
    else:
        bmax = max(1.0, float(brightness))
    frame = np.clip(frame, 0, bmax)
    frame_u8 = (frame / bmax * 255).astype(np.uint8)

    _, encoded = cv2.imencode(".jpg", frame_u8, [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


async def get_catcher_ids(
    session: AsyncSession, experiment_name: str, p: int, t: int, version: int
) -> list[dict]:
    """Return [{id, x, y}] catcher overlay locations for a position.

    `version=-1` means "no processor-version filter" (the wire convention
    the UI uses). Coordinates are drift-corrected at timepoint `t` when
    the processor stored a per-position drift table; otherwise raw values
    extracted from the catcher name are returned.
    """
    from yeast_lifespan_machine.analysis.plotting_tools_async import (
        get_catcher_ids_and_corrected_coords_async,
    )

    processor_version = None if version == -1 else version
    df = await get_catcher_ids_and_corrected_coords_async(
        session, experiment_name,
        position_number=p, t=t, processor_version=processor_version,
    )
    if df.empty:
        return []

    # CatcherLocation declares x/y as int; round so drift-corrected floats
    # don't truncate biased toward 0.
    out = []
    for _, row in df.iterrows():
        if pd.isna(row.get("x")) or pd.isna(row.get("y")):
            continue
        out.append({
            "id": int(row["id"]),
            "x": int(round(float(row["x"]))),
            "y": int(round(float(row["y"]))),
        })
    return out


async def get_metadata(
    session: AsyncSession, experiment_name: str
) -> list[dict]:
    """Return per-channel metadata for an experiment.

    Same shape as `/api/experiment_setup/experiments/{name}/metadata` —
    delegates to the same `metadata_entry_async.check_metadata` helper.
    Returns an empty list when the experiment has no metadata recorded
    (matches the experiment_setup endpoint's UserWarning fallback).
    """
    from yeast_lifespan_machine.utils.metadata_entry.metadata_entry_async import (
        check_metadata,
    )

    try:
        df = await check_metadata(session, experiment_name)
    except UserWarning:
        return []

    rows: list[dict] = []
    for ch_num, row in df.iterrows():
        culture_id = row.get("culture_id")
        culture_od = row.get("culture_od")
        rows.append({
            "channel": int(ch_num),
            "strain": row.get("strain"),
            "media": row.get("media"),
            "culture_id": (
                int(culture_id)
                if culture_id is not None and not pd.isna(culture_id)
                else None
            ),
            "culture_media": row.get("culture_media"),
            "culture_od": (
                float(culture_od)
                if culture_od is not None and not pd.isna(culture_od)
                else None
            ),
        })
    return rows


# ── Internal helpers ────────────────────────────────────────────

async def _get_img_names(
    session: AsyncSession, experiment_id: int
) -> list[tuple[int, Optional[str]]]:
    rows = (await session.execute(
        select(ExperimentImagingChannel.c_index, ImagingChannel.name)
        .select_from(ExperimentImagingChannel)
        .outerjoin(ImagingChannel, ExperimentImagingChannel.imaging_channel_id == ImagingChannel.id)
        .where(ExperimentImagingChannel.experiment_id == experiment_id)
        .order_by(ExperimentImagingChannel.c_index)
    )).all()
    return [(c_index, name) for c_index, name in rows]


async def _get_img_to_bool(
    session: AsyncSession, experiment_name: str
) -> np.ndarray:
    """Get and cache the img_to_bool array for an experiment."""
    cached = img_to_bool_cache.get(experiment_name)
    if cached is not None:
        return cached

    text = (await session.execute(
        select(ExperimentConfig.img_to_bool)
        .where(ExperimentConfig.name == experiment_name)
    )).scalar_one_or_none()
    if text is None:
        raise NoResultFound(f"Experiment {experiment_name!r} not found")

    arr = string_to_array(text)
    img_to_bool_cache.put(experiment_name, arr)
    return arr


async def _get_progress(
    session: AsyncSession, experiment_name: str
) -> tuple[int, int]:
    """Determine imaging progress from status messages."""
    rows = (await session.execute(
        select(ExperimentStatusUpdate.last_file_written)
        .select_from(ExperimentStatusUpdate)
        .join(ExperimentConfig, ExperimentStatusUpdate.experiment_id == ExperimentConfig.id)
        .where(ExperimentConfig.name == experiment_name)
        .order_by(ExperimentStatusUpdate.id)
    )).scalars().all()
    if not rows:
        return 0, 0

    last_file = next(
        (r for r in reversed(rows) if r),
        None,
    )
    if not last_file:
        return 0, 0
    try:
        parsed = json.loads(last_file)
        return parsed[0], parsed[2]
    except Exception:
        return 0, 0


def _filter_by_best(
    df: pd.DataFrame, metric: str = "score", groupby: list[str] | None = None
) -> pd.DataFrame:
    """Pure-pandas inline of plotting_tools.filter_by_best.

    Per group, keeps the row with the maximum `metric` value (random tiebreak).
    """
    if groupby is None:
        groupby = ["catcher_id", "cv_model_used_id"]
    df = df.sample(frac=1, random_state=12345).reset_index(drop=True)
    df = df.loc[df.reset_index().groupby(groupby, sort=False)[metric].idxmax()]
    df = df.reset_index(drop=True)
    assert not df.duplicated(subset=groupby).any()
    return df
