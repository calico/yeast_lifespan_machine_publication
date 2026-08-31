"""
Business logic for the catcher image viewer.

Async SQLAlchemy version. The DB layer uses the new session/engine in
database/sqlalchemy. File-loading paths still call into the existing
cloud_storage / tifffile / hyperstack_compression utility modules — these
don't depend on Django.
"""

import io
import json
import logging
import os
import traceback
from typing import Optional

import cv2
import numpy as np
import pandas as pd
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy.helpers import string_to_array
from yeast_lifespan_machine.database.sqlalchemy.models import (
    CatcherProcessingData,
    CatcherProcessingVersion,
    ChannelLayout,
    Culture,
    ExperimentConfig,
    ExperimentImagingChannel,
    ImagingChannel,
    LifespanPrediction,
    Media,
    MediaPort,
    ProcessedCatcher,
    Recipe,
    Segmentation,
    Strain,
)
from yeast_lifespan_machine.utils import cloud_storage, hyperstack_compression, stack_utils, tifffile
from yeast_lifespan_machine.utils.catcher_animation import forward_fill_unimaged_frames

from .image_cache import catcher_image_cache, encode_frame_as_jpeg

# Cache for loaded segmentation masks: catcher_id -> 3D array (T, Y, X)
_segmentation_cache: dict[int, np.ndarray | None] = {}

logger = logging.getLogger(__name__)

EVENT_TYPE_LABELS = {
    "w": "Washout",
    "wx": "Washout/Death",
    "x": "Death",
    "d": "Death",
}

Y_HEIGHT = 10  # vertical spacing between prediction traces


# ── Public service functions ────────────────────────────────────

async def get_catcher_metadata(session: AsyncSession, catcher_id: int) -> dict:
    """Return descriptive metadata for a catcher (strain, media, version, …)."""
    # One round-trip pulls the catcher + experiment + channel/strain/culture/media/recipe
    # + processor_version. mediaport rows are fetched separately because they're 1-N.
    row = (await session.execute(
        select(
            ProcessedCatcher.id,
            ProcessedCatcher.name,
            ProcessedCatcher.position_number,
            ProcessedCatcher.date_created,
            ProcessedCatcher.failed,
            ExperimentConfig.name.label("experiment_name"),
            ChannelLayout.id.label("channel_id"),
            ChannelLayout.channel_number,
            Strain.name.label("strain_name"),
            Strain.genotype_string,
            Recipe.name.label("culture_recipe_name"),
            CatcherProcessingVersion.description.label("processor_version_description"),
        )
        .select_from(ProcessedCatcher)
        .outerjoin(ExperimentConfig, ProcessedCatcher.experiment_id == ExperimentConfig.id)
        .outerjoin(ChannelLayout, ProcessedCatcher.channel_id == ChannelLayout.id)
        .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
        .outerjoin(Culture, ChannelLayout.culture_id == Culture.id)
        .outerjoin(Media, Culture.media_id == Media.id)
        .outerjoin(Recipe, Media.recipe_id == Recipe.id)
        .outerjoin(CatcherProcessingVersion, ProcessedCatcher.processor_version_id == CatcherProcessingVersion.id)
        .where(ProcessedCatcher.id == catcher_id)
    )).mappings().first()

    if row is None:
        raise NoResultFound(f"ProcessedCatcher id={catcher_id} not found")

    media_name = row["culture_recipe_name"]

    # Fall back to mediaport_set → media → recipe (one row per port, joined)
    if not media_name and row["channel_id"] is not None:
        port_rows = (await session.execute(
            select(MediaPort.port_letter, Recipe.name.label("recipe_name"))
            .select_from(MediaPort)
            .outerjoin(Media, MediaPort.media_id == Media.id)
            .outerjoin(Recipe, Media.recipe_id == Recipe.id)
            .where(MediaPort.channel_layout_id == row["channel_id"])
        )).mappings().all()
        port_labels = [
            f"Port {p['port_letter']}: {p['recipe_name']}"
            for p in port_rows
            if p["recipe_name"]
        ]
        if port_labels:
            media_name = ", ".join(port_labels)

    return {
        "experiment_name": row["experiment_name"],
        "catcher_name": row["name"],
        "position_number": row["position_number"],
        "channel_number": row["channel_number"],
        "strain_name": row["strain_name"],
        "genotype": row["genotype_string"],
        "media": media_name,
        "date_created": str(row["date_created"]) if row["date_created"] else None,
        "processor_version": row["processor_version_description"],
        "failed": row["failed"],
    }


async def get_catcher_info(session: AsyncSession, catcher_id: int) -> dict:
    """Return metadata for a catcher's image stack (shape, channels, brightness)."""
    row = (await session.execute(
        select(
            ProcessedCatcher.id,
            ProcessedCatcher.name,
            ProcessedCatcher.processed_tif,
            ProcessedCatcher.processed_jpg,
            ProcessedCatcher.position_number,
            ProcessedCatcher.experiment_id,
            ExperimentConfig.name.label("experiment_name"),
            ExperimentConfig.img_to_bool,
        )
        .select_from(ProcessedCatcher)
        .outerjoin(ExperimentConfig, ProcessedCatcher.experiment_id == ExperimentConfig.id)
        .where(ProcessedCatcher.id == catcher_id)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"ProcessedCatcher id={catcher_id} not found")

    img_to_bool = string_to_array(row["img_to_bool"])
    channels_used = list(
        img_to_bool[row["position_number"], :, :, :].max(axis=0).max(axis=-1)
    )
    all_channel_names = await _get_img_names(session, row["experiment_id"])
    channel_names = [
        f"{c[0]}-{c[1]}"
        for c, used in zip(all_channel_names, channels_used)
        if used
    ]

    image = await _load_catcher_image(session, catcher_id)
    max_brightness = 255 if image.dtype == np.uint8 else 65535

    return {
        "catcher_id": catcher_id,
        "experiment_name": row["experiment_name"],
        "catcher_name": row["name"],
        "shape": list(image.shape),
        "channel_names": channel_names,
        "max_brightness": max_brightness,
    }


class ImageLoadError(Exception):
    """Raised when an image cannot be loaded."""

    def __init__(self, message: str):
        self.message = message
        super().__init__(message)


async def get_frame_jpeg(
    session: AsyncSession,
    catcher_id: int,
    t: int,
    z: int,
    c: int,
    brightness: int | None = None,
    segmentation: bool = False,
    z_project: bool = False,
) -> io.BytesIO:
    """Return a single 2D frame as JPEG bytes."""
    try:
        image = await _load_catcher_image(session, catcher_id)
        if z_project:
            frame = image[t, :, c, :, :].max(axis=0).astype(np.float32)
        else:
            frame = image[t, z, c, :, :].astype(np.float32)
    except Exception:
        logger.error(
            "Failed to load catcher %d frame (t=%d, z=%d, c=%d, z_project=%s): %s",
            catcher_id, t, z, c, z_project, traceback.format_exc(),
        )
        raise ImageLoadError(
            f"Cannot load image for catcher {catcher_id} "
            f"(t={t}, z={z}, c={c}, z_project={z_project})."
        )

    # Normalize to uint8
    if brightness is not None and brightness == 0:
        bmax = max(1.0, float(frame.max()))
    elif brightness is None:
        bmax = 255.0 if image.dtype == np.uint8 else 65535.0
    else:
        bmax = max(1.0, float(brightness))
    frame = np.clip(frame, 0, bmax)
    frame_u8 = (frame / bmax * 255).astype(np.uint8)

    if segmentation:
        seg_mask = await _load_segmentation_mask(session, catcher_id)
        if seg_mask is not None and t < seg_mask.shape[0]:
            mask_2d = seg_mask[t]
            rgb = cv2.cvtColor(frame_u8, cv2.COLOR_GRAY2BGR)
            overlay = rgb.copy()
            overlay[mask_2d > 0] = [0, 200, 0]
            alpha = 0.35
            rgb = cv2.addWeighted(overlay, alpha, rgb, 1 - alpha, 0)
            _, encoded = cv2.imencode(".jpg", rgb, [cv2.IMWRITE_JPEG_QUALITY, 90])
            buf = io.BytesIO(encoded.tobytes())
            buf.seek(0)
            return buf

    _, encoded = cv2.imencode(".jpg", frame_u8, [cv2.IMWRITE_JPEG_QUALITY, 90])
    buf = io.BytesIO(encoded.tobytes())
    buf.seek(0)
    return buf


async def get_animation_bytes(
    session: AsyncSession,
    catcher_id: int,
    *,
    interval: int = 125,
    bf_z: Optional[int] = None,
    format: str = "gif",
) -> tuple[io.BytesIO, str]:
    """Build a catcher animation and return (buffer, media_type).

    `format` accepts "gif" (pillow writer) or "mp4" (ffmpeg writer; requires
    ffmpeg on PATH). Raises ValueError on an unsupported format,
    NoResultFound when the catcher doesn't exist, ImageLoadError when image
    loading or animation saving fails.
    """
    if format not in ("gif", "mp4"):
        raise ValueError(f"Unsupported format {format!r}; use 'gif' or 'mp4'")

    import os
    import tempfile

    import matplotlib
    matplotlib.use("Agg")  # safe in any thread; required for headless server
    import matplotlib.pyplot as plt

    from yeast_lifespan_machine.utils.catcher_animation import (
        prepare_animation_stack_async,
    )
    from yeast_lifespan_machine.utils.jupyter_utils import (
        create_animation_with_frame_index,
    )

    stack_tyx = await prepare_animation_stack_async(
        session, catcher_id, bf_z_index=bf_z,
    )

    suffix = ".gif" if format == "gif" else ".mp4"
    writer = "pillow" if format == "gif" else "ffmpeg"
    media_type = "image/gif" if format == "gif" else "video/mp4"

    fd, tmp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    try:
        anim = create_animation_with_frame_index(stack_tyx, interval=interval)
        try:
            anim.save(tmp_path, writer=writer)
        finally:
            # Drop the figure that create_animation_with_frame_index made,
            # otherwise repeated calls leak figures into the global registry.
            plt.close("all")

        with open(tmp_path, "rb") as f:
            buf = io.BytesIO(f.read())
    except Exception as exc:
        logger.exception("Failed to build animation for catcher %d", catcher_id)
        raise ImageLoadError(f"Animation build failed: {exc}")
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    buf.seek(0)
    return buf, media_type


async def get_predictions(session: AsyncSession, catcher_id: int) -> list[dict]:
    """Return parsed lifespan predictions for a catcher."""
    rows = (await session.execute(
        select(
            LifespanPrediction.id,
            LifespanPrediction.frame_start,
            LifespanPrediction.frame_stop,
            LifespanPrediction.event_type,
            LifespanPrediction.score,
            LifespanPrediction.z,
            LifespanPrediction.cv_model_used_id,
            LifespanPrediction.age_at_frame,
        )
        .where(LifespanPrediction.catcher_id == catcher_id)
    )).mappings().all()

    if not rows:
        return []

    result = []
    for plot_number, row in enumerate(rows):
        event_code = row["event_type"] or ""
        if event_code not in EVENT_TYPE_LABELS:
            logger.warning(
                "Unknown event type '%s' for prediction %s", event_code, row["id"]
            )
            continue

        age_at_frame = json.loads(row["age_at_frame"])
        age_at_frame_diff = (
            np.asarray([0] + np.diff(age_at_frame).tolist()) * 7.5
            + Y_HEIGHT * plot_number
        ).tolist()

        result.append({
            "prediction_id": row["id"],
            "frame_start": row["frame_start"],
            "frame_stop": row["frame_stop"],
            "event_type": EVENT_TYPE_LABELS[event_code],
            "score": row["score"],
            "z": row["z"],
            "cv_model_id": row["cv_model_used_id"],
            "age_at_frame": age_at_frame,
            "age_at_frame_diff": age_at_frame_diff,
            "plot_number": plot_number,
        })

    return result


# ── Internal helpers ────────────────────────────────────────────

async def _get_img_names(session: AsyncSession, experiment_id: int) -> list[tuple[int, Optional[str]]]:
    """Return [(c_index, channel_name)] for an experiment, ordered by c_index."""
    rows = (await session.execute(
        select(ExperimentImagingChannel.c_index, ImagingChannel.name)
        .select_from(ExperimentImagingChannel)
        .outerjoin(ImagingChannel, ExperimentImagingChannel.imaging_channel_id == ImagingChannel.id)
        .where(ExperimentImagingChannel.experiment_id == experiment_id)
        .order_by(ExperimentImagingChannel.c_index)
    )).all()
    return [(c_index, name) for c_index, name in rows]


async def _get_imaged_frames(
    session: AsyncSession, catcher_id: int
) -> Optional[np.ndarray]:
    """Return the (Z, C, T) bool array of which frames were imaged for this catcher.

    Mirrors Django's ProcessedCatcher.get_imaged_frames(): decodes the
    experiment's img_to_bool, slices by position_number, applies an optional
    limit_t from the processor's arguments JSON.
    """
    row = (await session.execute(
        select(
            ProcessedCatcher.position_number,
            ExperimentConfig.img_to_bool,
            CatcherProcessingVersion.arguments,
        )
        .select_from(ProcessedCatcher)
        .outerjoin(ExperimentConfig, ProcessedCatcher.experiment_id == ExperimentConfig.id)
        .outerjoin(
            CatcherProcessingData,
            ProcessedCatcher.processor_data_id == CatcherProcessingData.id,
        )
        .outerjoin(
            CatcherProcessingVersion,
            CatcherProcessingData.version_id == CatcherProcessingVersion.id,
        )
        .where(ProcessedCatcher.id == catcher_id)
    )).mappings().first()
    if row is None or row["img_to_bool"] is None:
        return None
    try:
        limit_t = json.loads(row["arguments"]).get("limit_t") if row["arguments"] else None
    except Exception:
        limit_t = None
    img_to_bool = string_to_array(row["img_to_bool"])
    return img_to_bool[row["position_number"], :, :, slice(None, limit_t)]


async def _load_catcher_image(session: AsyncSession, catcher_id: int) -> np.ndarray:
    """Load a catcher's image stack (using cache).

    Falls back through local → cloud → jpg variants the same way the Django
    method ProcessedCatcher.load() does. Sparse fluorescence channels are
    forward-filled along the time axis.
    """
    cached = catcher_image_cache.get(catcher_id)
    if cached is not None:
        return cached

    row = (await session.execute(
        select(
            ProcessedCatcher.id,
            ProcessedCatcher.processed_tif,
            ProcessedCatcher.processed_jpg,
        )
        .where(ProcessedCatcher.id == catcher_id)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"ProcessedCatcher id={catcher_id} not found")

    try:
        image = _load_stack_from_paths(
            row["processed_tif"], row["processed_jpg"], tif=True
        )
    except Exception:
        image = _load_stack_from_paths(
            row["processed_tif"], row["processed_jpg"], tif=False
        )

    imaged_frames = await _get_imaged_frames(session, catcher_id)
    if imaged_frames is not None:
        try:
            image = forward_fill_unimaged_frames(image, imaged_frames)
        except Exception:
            logger.exception("Forward-fill failed for catcher %d; using raw stack", catcher_id)

    catcher_image_cache.put(catcher_id, image)
    return image


def _load_stack_from_paths(
    processed_tif: str,
    processed_jpg: str,
    tif: bool = True,
    credentials=None,
) -> np.ndarray:
    """Standalone version of Django ProcessedCatcher.load() — no Django dependency.

    Resolves the path through :func:`cloud_storage.localize`, which handles
    local, gs://, and legacy sci-backups paths transparently.
    """
    path = processed_tif if tif else processed_jpg
    local = cloud_storage.localize(path, credentials=credentials)
    if tif:
        return stack_utils.to_tzcyx(tifffile.imread(local))
    return hyperstack_compression.load_tiled_jpg_as_hyperstack(local)


async def _load_segmentation_mask(session: AsyncSession, catcher_id: int) -> np.ndarray | None:
    """Load and cache the segmentation mask for a catcher (3D array T, Y, X)."""
    if catcher_id in _segmentation_cache:
        return _segmentation_cache[catcher_id]

    seg_path = (await session.execute(
        select(Segmentation.path)
        .where(Segmentation.catcher_id == catcher_id)
        .limit(1)
    )).scalar_one_or_none()
    if seg_path is None:
        _segmentation_cache[catcher_id] = None
        return None

    image = await _load_catcher_image(session, catcher_id)
    img_size = (image.shape[0], image.shape[-2], image.shape[-1])

    mask = _load_segmentation_array(seg_path)

    if len(mask.shape) == 5:
        mask = mask[:, :, 0, :, :].sum(axis=1)
    elif len(mask.shape) == 4:
        mask = mask[:, :, :, :].sum(axis=1)

    restored = np.zeros(img_size, dtype=mask.dtype)
    restored[
        : mask.shape[0],
        restored.shape[1] // 2 - mask.shape[1] // 2 :
            restored.shape[1] // 2 + mask.shape[1] // 2,
        restored.shape[2] // 2 - mask.shape[2] // 2 :
            restored.shape[2] // 2 + mask.shape[2] // 2,
    ] = mask

    _segmentation_cache[catcher_id] = restored
    logger.info("Loaded segmentation mask for catcher %d", catcher_id)
    return restored


def _load_segmentation_array(seg_path: str, credentials=None) -> np.ndarray:
    """Standalone version of Django Segmentation.load() — no Django dependency.

    Resolves the path through :func:`cloud_storage.localize`, which handles
    local, gs://, and legacy sci-backups paths transparently.
    """
    local = cloud_storage.localize(seg_path, credentials=credentials)
    tif = tifffile.TiffFile(local)
    if tif.imagej_metadata:
        tif.imagej_metadata.pop("channels", None)
    return stack_utils.to_tzcyx(tif.asarray())
