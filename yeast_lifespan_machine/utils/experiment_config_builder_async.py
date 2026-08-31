"""Async port of `experiment_config_builder.py`.

Mirrors the API surface used by the Phase 3d migrated endpoints
(POST /api/experiment_setup/experiments/standard and PUT
/api/experiment_setup/experiments/{name}). Methods that don't touch the
database stay synchronous so the fluent chain still reads naturally; the
DB-touching methods (`set_scope`, `add_imaging_channel`, `build`) take an
AsyncSession and must be awaited.

The original sync builder remains intact for non-API callers (notebooks,
acquisition workflows). Optional methods that are not used by the API
(`from_existing`, `from_json`, `to_json`, `visualize_schedule`,
`set_custom_pattern`, `add_metadata_from_dataframe`, `add_media_port`) were
deliberately not ported here — call paths that need them stay on the sync
builder until the rest of those callers are migrated.

Behaviour parity notes:
- Same fluent setters and validation rules.
- `build()` returns a summary dict (instead of the Django ExperimentConfig
  Mock or ORM object) so the router doesn't depend on Django model methods
  like `get_img_to_bool()` post-build.
- `build(dry_run=True)` writes nothing and returns the same summary.
"""
from __future__ import annotations

import datetime
import getpass
import re
from typing import List, Optional

import numpy as np
from sqlalchemy import select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.acquisition.position_constants import POSITION_OFFSETS
from yeast_lifespan_machine.database.sqlalchemy.helpers import array_to_string
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ChannelLayout,
    DeviceLayout,
    ExperimentConfig,
    ExperimentImagingChannel,
    ImagingChannel,
    MediaPort,
    MicrofluidicChip,
    Scope,
)


class ExperimentConfigBuilderAsync:
    """Async fluent builder for YLM experiment configurations.

    Usage:
        builder = ExperimentConfigBuilderAsync()
        builder.set_name(name)
        if email: builder.set_owner(email)
        await builder.set_scope(session, scope_name)
        builder.set_chip(chip_name, n_channels=24)
        builder.set_timepoints(396, interval_minutes=15)
        builder.set_z_stack(num_slices=5, range_um=8)
        await builder.add_imaging_channel(session, "BF", all_timepoints=True)
        await builder.add_imaging_channel(session, "GFP", every_n_timepoints=8)
        builder.skip_positions([0, 1])
        summary = await builder.build(session, dry_run=False)
    """

    def __init__(self):
        # Basic configuration
        self._name: Optional[str] = None
        self._owner_email: Optional[str] = None
        self._scope: Optional[Scope] = None
        self._chip_kwargs: dict = {}

        # Dimensions
        self._num_t: Optional[int] = None  # Timepoints
        self._num_m: Optional[int] = None  # Microfluidic channels
        self._num_p: Optional[int] = None  # Positions per microfluidic channel
        self._num_z: Optional[int] = None  # Z-slices
        self._num_c: int = 0               # Imaging channels (grows)

        # Timing
        self._time_interval_minutes = 15
        self._z_range_um = 8

        # 5D arrays (T, M, P, Z, C)
        self._img_to_bool_5d: Optional[np.ndarray] = None
        self._img_to_z_offset_5d: Optional[np.ndarray] = None
        self._img_to_time_offset_5d: Optional[np.ndarray] = None

        # Resolved imaging channels: list of (c_index, ImagingChannel SA row)
        self._imaging_channels: list[tuple[int, ImagingChannel]] = []

    # ── Sync chainable setters ──────────────────────────────────

    def set_name(self, name: str) -> "ExperimentConfigBuilderAsync":
        self._name = name
        return self

    def set_owner(self, owner_email: str) -> "ExperimentConfigBuilderAsync":
        if owner_email and "@" in owner_email:
            self._owner_email = owner_email.split("@")[0]
        else:
            self._owner_email = owner_email
        return self

    def set_chip(
        self,
        chip_name: str,
        n_channels: int = 24,
        date_made: Optional[datetime.date] = None,
        **kwargs,
    ) -> "ExperimentConfigBuilderAsync":
        self._num_m = n_channels
        self._chip_kwargs = {
            "name": chip_name,
            "n_channels": n_channels,
            "date_made": date_made or datetime.date.today(),
            **kwargs,
        }
        return self

    def set_timepoints(
        self, num_timepoints: int, interval_minutes: int = 15
    ) -> "ExperimentConfigBuilderAsync":
        self._num_t = num_timepoints
        self._time_interval_minutes = interval_minutes
        return self

    def set_z_stack(
        self, num_slices: int, range_um: float = 8
    ) -> "ExperimentConfigBuilderAsync":
        self._num_z = num_slices
        self._z_range_um = range_um
        return self

    def skip_positions(
        self,
        position_indices: List[int],
        channels: Optional[List[int]] = None,
    ) -> "ExperimentConfigBuilderAsync":
        if channels is None:
            channels = list(range(self._num_m))
        for m in channels:
            for p in position_indices:
                if p < self._num_p:
                    self._img_to_bool_5d[:, m, p, :, :] = False
        return self

    def skip_channels(
        self, channel_numbers: List[int]
    ) -> "ExperimentConfigBuilderAsync":
        for ch_num in channel_numbers:
            if 1 <= ch_num <= self._num_m:
                m = ch_num - 1
                self._img_to_bool_5d[:, m, :, :, :] = False
        return self

    # ── Async DB-touching methods ───────────────────────────────

    async def set_scope(
        self, session: AsyncSession, scope_name: str
    ) -> "ExperimentConfigBuilderAsync":
        """Resolve the scope row and seed `_num_p` from its magnification.

        Same green/red name-substring shortcut as the sync builder + the
        list_imaging_channels read service. Raises NoResultFound on miss.
        """
        lower = scope_name.lower()
        if "green" in lower:
            scope_filter = Scope.name.ilike("%green%")
        elif "red" in lower:
            scope_filter = Scope.name.ilike("%red%")
        else:
            scope_filter = Scope.name == scope_name
        scope = (await session.execute(
            select(Scope).where(scope_filter).limit(1)
        )).scalar_one_or_none()
        if scope is None:
            raise NoResultFound(f"Scope {scope_name!r} not found")
        self._scope = scope

        if scope.mag not in POSITION_OFFSETS:
            raise ValueError(f"Unsupported magnification: {scope.mag}")
        self._num_p = len(POSITION_OFFSETS[scope.mag])
        return self

    async def add_imaging_channel(
        self,
        session: AsyncSession,
        channel_name: str,
        all_timepoints: bool = False,
        every_n_timepoints: Optional[int] = None,
        stagger_by_channel: bool = False,
        image_mf_channels: Optional[List[int] | str] = "all",
    ) -> "ExperimentConfigBuilderAsync":
        """Add an imaging channel by name. Allocates / expands the 5D arrays.

        The schedule fill-in logic is identical to the sync builder.
        """
        if self._scope is None:
            raise ValueError("set_scope() must be awaited before add_imaging_channel()")

        imaging_channel = (await session.execute(
            select(ImagingChannel)
            .where(ImagingChannel.scope_id == self._scope.id)
            .where(ImagingChannel.name == channel_name)
            .limit(1)
        )).scalar_one_or_none()
        if imaging_channel is None:
            raise NoResultFound(
                f"ImagingChannel {channel_name!r} not found for scope "
                f"{self._scope.name!r}"
            )

        if image_mf_channels == "all":
            image_mf_channels = list(range(1, self._num_m + 1))
        image_mf_channels = [m - 1 for m in image_mf_channels]  # → 0-indexed

        self._num_c += 1
        self._init_arrays()

        c_idx = self._num_c - 1

        if all_timepoints:
            self._img_to_bool_5d[:, image_mf_channels, :, :, c_idx] = True
        elif every_n_timepoints is not None:
            if stagger_by_channel:
                for m in range(self._num_m):
                    if m not in image_mf_channels:
                        continue
                    t_offset = m % every_n_timepoints
                    self._img_to_bool_5d[
                        t_offset::every_n_timepoints, m, :, :, c_idx
                    ] = True
            else:
                for t in range(0, self._num_t, every_n_timepoints):
                    self._img_to_bool_5d[t, :, :, :, c_idx] = True

        self._setup_z_offsets()
        self._setup_time_offsets()
        self._imaging_channels.append((c_idx, imaging_channel))
        return self

    async def build(
        self,
        session: AsyncSession,
        *,
        dry_run: bool = False,
    ) -> dict:
        """Validate state, optionally persist, return a summary dict.

        Summary fields: name, num_positions, num_z_planes, num_imaging_channels,
        num_timepoints, total_images, scope_name, chip_name. The router uses
        these directly in both dry-run and live paths so it doesn't need to
        re-read the row after the write.
        """
        self._validate()

        img_to_bool_4d = self._convert_5d_to_4d(self._img_to_bool_5d)

        summary = {
            "name": self._name,
            "scope_name": self._scope.name,
            "chip_name": self._chip_kwargs["name"],
            "num_positions": self._num_m * self._num_p,
            "num_z_planes": self._num_z,
            "num_imaging_channels": self._num_c,
            "num_timepoints": self._num_t,
            "total_images": int(img_to_bool_4d.sum()),
        }

        if dry_run:
            return summary

        img_to_z_offset_4d = self._convert_5d_to_4d(self._img_to_z_offset_5d)
        img_to_time_offset_4d = self._convert_5d_to_4d(self._img_to_time_offset_5d)

        # 1. Get-or-create chip on (name, n_channels, date_made) — same
        # uniqueness contract as Django's get_or_create with all kwargs.
        chip = await self._get_or_create_chip(session)

        # 2. Pack the field values once so we can populate at INSERT or UPDATE.
        # All Text columns must be non-NULL on INSERT (MySQL won't accept NULL
        # for the compressed-numpy columns) so we set them up-front.
        owner = self._owner_email or getpass.getuser()
        new_values = dict(
            scope_id=self._scope.id,
            microfluidic_chip_id=chip.id,
            owner_email=owner,
            output_directory=f"{self._name}/data",
            img_to_bool=array_to_string(img_to_bool_4d),
            img_to_z_offset=array_to_string(img_to_z_offset_4d),
            img_to_time_offset=array_to_string(img_to_time_offset_4d),
            num_positions=self._num_m * self._num_p,
            num_z_planes=self._num_z,
            num_channels=self._num_c,
            num_timepoints=self._num_t,
        )

        # 3. Get-or-create the experiment row by name. Construct with all
        # fields populated so the INSERT satisfies NOT NULL constraints.
        exp = (await session.execute(
            select(ExperimentConfig)
            .where(ExperimentConfig.name == self._name)
            .limit(1)
        )).scalar_one_or_none()
        if exp is None:
            exp = ExperimentConfig(
                name=self._name,
                version=1,
                description="",
                **new_values,
            )
            session.add(exp)
        else:
            for field, value in new_values.items():
                setattr(exp, field, value)
        await session.flush()

        # 4. DeviceLayout (1-1, get-or-create on experiment_id).
        device_layout = (await session.execute(
            select(DeviceLayout)
            .where(DeviceLayout.experiment_id == exp.id)
            .limit(1)
        )).scalar_one_or_none()
        if device_layout is None:
            device_layout = DeviceLayout(experiment_id=exp.id)
            session.add(device_layout)
            await session.flush()

        # 5. ExperimentImagingChannel rows (one per imaging channel).
        for c_idx, imaging_channel in self._imaging_channels:
            exists = (await session.execute(
                select(ExperimentImagingChannel.id)
                .where(ExperimentImagingChannel.experiment_id == exp.id)
                .where(ExperimentImagingChannel.c_index == c_idx)
                .limit(1)
            )).scalar_one_or_none()
            if exists is None:
                session.add(ExperimentImagingChannel(
                    experiment_id=exp.id,
                    c_index=c_idx,
                    imaging_channel_id=imaging_channel.id,
                ))
        await session.flush()

        await session.commit()
        return summary

    # ── Internal pure-Python helpers (copied from the sync builder) ──

    def _init_arrays(self):
        if self._img_to_bool_5d is None:
            shape = (self._num_t, self._num_m, self._num_p, self._num_z, self._num_c)
            self._img_to_bool_5d = np.zeros(shape, dtype=bool)
            self._img_to_z_offset_5d = np.zeros(shape, dtype=float)
            self._img_to_time_offset_5d = np.zeros(shape, dtype=int)
            return

        old_shape = self._img_to_bool_5d.shape
        new_shape = (self._num_t, self._num_m, self._num_p, self._num_z, self._num_c)
        if old_shape == new_shape:
            return

        new_bool = np.zeros(new_shape, dtype=bool)
        new_z = np.zeros(new_shape, dtype=float)
        new_t = np.zeros(new_shape, dtype=int)
        min_c = min(old_shape[4], new_shape[4])
        new_bool[:, :, :, :, :min_c] = self._img_to_bool_5d[:, :, :, :, :min_c]
        new_z[:, :, :, :, :min_c] = self._img_to_z_offset_5d[:, :, :, :, :min_c]
        new_t[:, :, :, :, :min_c] = self._img_to_time_offset_5d[:, :, :, :, :min_c]
        self._img_to_bool_5d = new_bool
        self._img_to_z_offset_5d = new_z
        self._img_to_time_offset_5d = new_t

    def _setup_z_offsets(self):
        z_positions = np.linspace(
            -self._z_range_um / 2, self._z_range_um / 2, self._num_z
        )
        for i, z_pos in enumerate(z_positions):
            self._img_to_z_offset_5d[:, :, :, i, :] = z_pos

    def _setup_time_offsets(self):
        for t in range(self._num_t):
            self._img_to_time_offset_5d[t, :, :, :, :] = t * self._time_interval_minutes

    def _convert_5d_to_4d(self, array_5d: np.ndarray) -> np.ndarray:
        """(T, M, P, Z, C) → (total_positions, Z, C, T) with position_idx = m*P + p."""
        array_4d = np.zeros(
            (self._num_m * self._num_p, self._num_z, self._num_c, self._num_t),
            dtype=array_5d.dtype,
        )
        for t in range(self._num_t):
            for m in range(self._num_m):
                for p in range(self._num_p):
                    array_4d[m * self._num_p + p, :, :, t] = array_5d[t, m, p, :, :]
        return array_4d

    def _validate(self):
        errors = []
        if not self._name:
            errors.append("Name is required")
        elif not re.match(r"^\d{8}_\w+", self._name):
            errors.append("Name should follow YYYYMMDD_ExperimentName format")
        if not self._scope:
            errors.append("Scope is required (await set_scope)")
        if not self._chip_kwargs:
            errors.append("Chip is required (call set_chip)")
        if self._num_t is None or self._num_t <= 0:
            errors.append("Number of timepoints must be > 0 (call set_timepoints)")
        if self._num_z is None or self._num_z <= 0:
            errors.append("Number of z-slices must be > 0 (call set_z_stack)")
        if self._num_c == 0:
            errors.append("At least one imaging channel is required")

        names = [ch.name for _, ch in self._imaging_channels]
        if len(names) != len(set(names)):
            errors.append("Duplicate imaging channel names detected")

        if errors:
            raise ValueError(
                "Configuration validation failed:\n  - " + "\n  - ".join(errors)
            )

    # ── DB get-or-create helpers ────────────────────────────────

    async def _get_or_create_chip(self, session: AsyncSession) -> MicrofluidicChip:
        chip = (await session.execute(
            select(MicrofluidicChip)
            .where(MicrofluidicChip.name == self._chip_kwargs["name"])
            .where(MicrofluidicChip.n_channels == self._chip_kwargs["n_channels"])
            .where(MicrofluidicChip.date_made == self._chip_kwargs["date_made"])
            .limit(1)
        )).scalar_one_or_none()
        if chip is not None:
            return chip
        chip = MicrofluidicChip(
            name=self._chip_kwargs["name"],
            n_channels=self._chip_kwargs["n_channels"],
            date_made=self._chip_kwargs["date_made"],
            wafer=self._chip_kwargs.get("wafer", ""),
            position=self._chip_kwargs.get("position", ""),
            notes=self._chip_kwargs.get("notes", ""),
        )
        session.add(chip)
        await session.flush()
        return chip
