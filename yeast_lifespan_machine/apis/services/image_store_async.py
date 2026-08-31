"""Async-SA-aware adapter for ImageStore.

Reuses the existing TiffImageStore / ZarrImageStore loading logic in
yeast_lifespan_machine.utils.image_store, but feeds TiffImageStore a
pre-fetched config snapshot (built via async SQLAlchemy) instead of the
Django ExperimentConfig instance the parent class expects.

Why this design (vs. modifying the parent class):
- TiffImageStore's Django coupling is contained to four spots
  (`_get_experiment_config`, `channel_names`, `img_to_bool`, `metadata`).
- The parent already accepts `experiment_config=...` so the lazy-load
  branch can be skipped entirely if we hand it a pre-built object.
- A snapshot that quacks like the Django model (`get_img_to_bool` /
  `get_img_names`) lets us override only `metadata` and inherit everything
  else (file resolution, GCS fallback, threaded loading, __getitem__).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy.helpers import string_to_array
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ExperimentConfig,
    ExperimentImagingChannel,
    ImagingChannel,
    Scope,
)
from yeast_lifespan_machine.utils.image_store import (
    ImageStore,
    TiffImageStore,
    ZarrImageStore,
    _find_zarr,
)

logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfigSnapshot:
    """Detached, dependency-free stand-in for the Django ExperimentConfig
    that TiffImageStore expects. Method names mirror the Django ones so
    the parent class can call them transparently.
    """

    num_positions: int
    num_z_planes: int
    num_channels: int
    num_timepoints: int
    img_names: list[tuple[int, Optional[str]]]
    img_to_bool: np.ndarray
    scope_camera_rotation: int = 0
    scope_pixel_size: float = 0.0
    scope_name: str = ""

    # Keep a `.scope` attribute so any code that still does
    # `ec.scope.<x>` doesn't crash. Exposes the same three fields the
    # parent's `metadata` property used.
    @dataclass
    class _ScopeSnapshot:
        camera_rotation: int = 0
        pixel_size: float = 0.0
        name: str = ""

    scope: "ExperimentConfigSnapshot._ScopeSnapshot" = field(
        default_factory=_ScopeSnapshot
    )

    def get_img_to_bool(self) -> np.ndarray:
        return self.img_to_bool

    def get_img_names(self) -> list[tuple[int, Optional[str]]]:
        return self.img_names


class TiffImageStoreAsync(TiffImageStore):
    """TiffImageStore subclass with the Django dependency lifted out.

    All the heavy lifting (file resolution, GCS fallback, threaded loads,
    7-D indexing) is inherited untouched. The parent's `_get_experiment_config`
    short-circuits because we always pass `experiment_config=snapshot` at
    construction time.
    """

    def __init__(
        self,
        experiment_name: str,
        snapshot: ExperimentConfigSnapshot,
        **kwargs,
    ):
        super().__init__(experiment_name, experiment_config=snapshot, **kwargs)

    @property
    def metadata(self) -> dict:
        # Parent does ec.scope.camera_rotation / pixel_size / name — works on
        # the snapshot's `.scope` field, but go through the snapshot's flat
        # attributes here for clarity / one less indirection.
        snap: ExperimentConfigSnapshot = self._experiment_config
        return {
            "camera_rotation": snap.scope_camera_rotation,
            "pixel_size": snap.scope_pixel_size,
            "acquired_on": snap.scope_name,
        }


# ── Snapshot builder ────────────────────────────────────────────

async def build_snapshot(
    session: AsyncSession, experiment_name: str
) -> ExperimentConfigSnapshot:
    """Fetch one ExperimentConfig + its scope + channels via async SA and
    return an ExperimentConfigSnapshot. Raises NoResultFound on miss."""
    row = (await session.execute(
        select(
            ExperimentConfig.id,
            ExperimentConfig.num_positions,
            ExperimentConfig.num_z_planes,
            ExperimentConfig.num_channels,
            ExperimentConfig.num_timepoints,
            ExperimentConfig.img_to_bool,
            Scope.camera_rotation.label("scope_camera_rotation"),
            Scope.pixel_size.label("scope_pixel_size"),
            Scope.name.label("scope_name"),
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .where(ExperimentConfig.name == experiment_name)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"Experiment {experiment_name!r} not found")

    img_names_rows = (await session.execute(
        select(ExperimentImagingChannel.c_index, ImagingChannel.name)
        .select_from(ExperimentImagingChannel)
        .outerjoin(
            ImagingChannel,
            ExperimentImagingChannel.imaging_channel_id == ImagingChannel.id,
        )
        .where(ExperimentImagingChannel.experiment_id == row["id"])
        .order_by(ExperimentImagingChannel.c_index)
    )).all()
    img_names = [(c_idx, name) for c_idx, name in img_names_rows]

    img_to_bool = string_to_array(row["img_to_bool"])

    scope_rotation = row["scope_camera_rotation"] or 0
    scope_pixel = row["scope_pixel_size"] or 0.0
    scope_name = row["scope_name"] or ""

    return ExperimentConfigSnapshot(
        num_positions=row["num_positions"],
        num_z_planes=row["num_z_planes"],
        num_channels=row["num_channels"],
        num_timepoints=row["num_timepoints"],
        img_names=img_names,
        img_to_bool=img_to_bool,
        scope_camera_rotation=scope_rotation,
        scope_pixel_size=scope_pixel,
        scope_name=scope_name,
        scope=ExperimentConfigSnapshot._ScopeSnapshot(
            camera_rotation=scope_rotation,
            pixel_size=scope_pixel,
            name=scope_name,
        ),
    )


# ── Factory ─────────────────────────────────────────────────────

async def build_image_store(
    session: AsyncSession,
    experiment_name: str,
    *,
    full_res: bool = True,
    zarr_level: int = 1,
) -> ImageStore:
    """Async port of `ImageStore.from_experiment`.

    full_res=True forces TIFF (pixel-perfect, slower). full_res=False tries
    zarr first (fast pyramid level), falls back to TIFF. Raises NoResultFound
    if `experiment_name` doesn't exist.

    ``zarr_level`` defaults to 1 (the 8× downsample) because that is the level
    the live watcher / conversion actually populate — level 0 (full resolution)
    is created but left blank to save storage, so reading it returns zeros.
    """
    if not full_res:
        zarr_path = _find_zarr(experiment_name)
        if zarr_path is not None:
            return ZarrImageStore(zarr_path, level=zarr_level)

    snapshot = await build_snapshot(session, experiment_name)
    return TiffImageStoreAsync(experiment_name, snapshot=snapshot)
