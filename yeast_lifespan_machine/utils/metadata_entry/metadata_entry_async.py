"""Async port of the metadata_entry module.

Phase 3d ports the three public functions used by the API:
- `check_metadata` (slice 3) — backs GET /api/experiment_setup/experiments/{name}/metadata
- `enter_experiment_table` and `enter_switch_experiment` (slice 4) — back
  POST /api/experiment_setup/experiments/{name}/metadata

The original sync module at metadata_entry.py stays intact for non-API callers
(notebooks, acquisition workflows). All async functions take an AsyncSession
as the first argument and commit at the end of the public entrypoints.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional, Union

import numpy as np
import pandas as pd
from sqlalchemy import and_, select
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.analysis.media_utils_async import (
    parse_media_for_experiment,
)
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ChannelLayout,
    Culture,
    DeviceLayout,
    ExperimentConfig,
    Media,
    MediaPort,
    Recipe,
    Strain,
)

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "channel",
    "strain",
    "Genotype",
    "media_recipe_name",
    "media_date_made",
    "media_creators_initials",
    "media_measured_pH",
]


# Final column order returned to callers. Matches the original sync version.
_OUTPUT_COLUMNS = [
    "strain",
    "media",
    "culture_id",
    "culture_media",
    "culture_od",
    "culture_notes",
]


async def check_metadata(
    session: AsyncSession,
    experiment_name: str,
    channels: Optional[Union[int, list[int]]] = None,
) -> pd.DataFrame:
    """Return per-channel metadata for an experiment as a DataFrame.

    Index: channel_number (int).
    Columns: strain, media, culture_id, culture_media, culture_od, culture_notes.

    Behaviour mirrors the sync `check_metadata`:
    - Raises NoResultFound when the experiment doesn't exist.
    - Raises UserWarning("No metadata entered") when the experiment exists but
      no channels have been recorded yet (caller treats as empty).
    """
    device_layout_id = (await session.execute(
        select(DeviceLayout.id)
        .select_from(ExperimentConfig)
        .join(DeviceLayout, DeviceLayout.experiment_id == ExperimentConfig.id)
        .where(ExperimentConfig.name == experiment_name)
    )).scalar_one_or_none()

    if device_layout_id is None:
        # Distinguish "no experiment" from "experiment with no DeviceLayout".
        # The Django version raised ExperimentConfig.DoesNotExist for missing
        # experiments and silently returned no rows for missing layouts; we
        # collapse the second case into the empty-metadata UserWarning below.
        exp_exists = (await session.execute(
            select(ExperimentConfig.id)
            .where(ExperimentConfig.name == experiment_name)
        )).scalar_one_or_none()
        if exp_exists is None:
            raise NoResultFound(f"Experiment {experiment_name!r} not found")
        raise UserWarning("No metadata entered")

    stmt = (
        select(
            ChannelLayout.channel_number,
            ChannelLayout.culture_id,
            Strain.name.label("strain"),
            Recipe.name.label("culture_media"),
            Culture.od600.label("culture_od"),
            Culture.notes.label("culture_notes"),
        )
        .select_from(ChannelLayout)
        .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
        .outerjoin(Culture, ChannelLayout.culture_id == Culture.id)
        .outerjoin(Media, Culture.media_id == Media.id)
        .outerjoin(Recipe, Media.recipe_id == Recipe.id)
        .where(ChannelLayout.device_layout_id == device_layout_id)
    )
    if isinstance(channels, int):
        stmt = stmt.where(ChannelLayout.channel_number == channels)
    elif isinstance(channels, list):
        stmt = stmt.where(ChannelLayout.channel_number.in_(channels))

    rows = (await session.execute(stmt)).mappings().all()
    if not rows:
        raise UserWarning("No metadata entered")

    df = pd.DataFrame(rows).set_index("channel_number")

    media_df = await parse_media_for_experiment(session, experiment_name)
    df = df.merge(media_df, left_index=True, right_index=True, how="left")

    # parse_media_for_experiment returns an empty frame on failure (caught
    # internally and warned). When that happens the merge leaves no `media`
    # column — fill it so the output shape stays stable.
    if "media" not in df.columns:
        df["media"] = None

    return df[_OUTPUT_COLUMNS]


# ── Write entrypoints ───────────────────────────────────────────

async def enter_experiment_table(
    session: AsyncSession,
    table: pd.DataFrame,
    experiment_name: str,
    overwrite_genotypes: bool = False,
) -> list[str]:
    """Async port of the sync `enter_experiment_table`.

    Single-port (port `a`) metadata entry. Walks each row, get-or-creates
    Recipe/Media/Strain/Culture/MediaPort/ChannelLayout, and links them.
    Returns the same list of warning strings as the sync version (newly
    auto-created recipe names get one warning each). Commits once at the end
    so a partial failure rolls back cleanly.
    """
    warnings: list[str] = []
    device_layout_id = await _get_device_layout_id(session, experiment_name)

    table = table.reset_index(drop=False)
    for col in REQUIRED_COLUMNS:
        if col not in table.columns:
            raise ValueError(f"Missing column in dataframe -- {col}")

    table = table.assign(
        Genotype=table["Genotype"].astype("string").str.replace("∆|Δ", "d", regex=True)
    )

    for _idx, row in table.iterrows():
        if _is_missing(row.get("strain")):
            continue

        channel_layout = await _get_or_create_channel_layout(
            session, device_layout_id, int(row["channel"])
        )

        media_port_a = await _get_or_create_media_port(
            session, channel_layout.id, "a"
        )
        recipe = await _get_or_create_recipe(
            session, str(row["media_recipe_name"]), warnings
        )
        media = await _get_or_create_media(
            session,
            recipe_id=recipe.id,
            date_made=row.get("media_date_made"),
            creators_initials=row.get("media_creators_initials"),
            measured_pH=row.get("media_measured_pH"),
        )

        strain = await _get_or_create_strain(
            session, str(row["strain"]), row.get("Genotype"), overwrite_genotypes,
        )

        culture = await _maybe_make_culture(
            session, row, strain.id, default_media_id=media.id, warnings=warnings,
        )

        # Link media to port and strain/culture to channel.
        media_port_a.media_id = media.id
        channel_layout.strain_id = strain.id
        if culture is not None:
            channel_layout.culture_id = culture.id
        await session.flush()

    await session.commit()
    return warnings


async def enter_switch_experiment(
    session: AsyncSession,
    table: pd.DataFrame,
    experiment_name: str,
    overwrite_genotypes: bool = False,
) -> list[str]:
    """Async port of the sync `enter_switch_experiment`.

    Multi-port (ports `a`, `b`, `c`) metadata entry for switching experiments.
    Each row may specify any subset of the three ports — at least one must be
    present. Same warning-list contract as `enter_experiment_table`.
    """
    warnings: list[str] = []
    device_layout_id = await _get_device_layout_id(session, experiment_name)

    table = table.reset_index(drop=False)
    table = table.assign(
        Genotype=table["Genotype"].astype("string").str.replace("∆|Δ", "d", regex=True)
    )

    for _idx, row in table.iterrows():
        if _is_missing(row.get("strain")):
            continue

        channel_layout = await _get_or_create_channel_layout(
            session, device_layout_id, int(row["channel"])
        )

        media_ports: dict[str, MediaPort] = {}
        primary_media_id: Optional[int] = None
        for letter in ("a", "b", "c"):
            recipe_name = row.get(f"media_{letter}_recipe_name")
            if _is_missing(recipe_name):
                continue
            date_made = row.get(f"media_{letter}_date_made")
            creators_initials = row.get(f"media_{letter}_creators_initials")
            measured_pH = row.get(f"media_{letter}_measured_pH")
            if _is_missing(date_made) or _is_missing(creators_initials):
                raise ValueError(
                    f"Channel {row['channel']}, media port {letter.upper()}: "
                    "date_made and creators_initials are required when recipe "
                    "is provided"
                )

            mp = await _get_or_create_media_port(
                session, channel_layout.id, letter
            )
            recipe = await _get_or_create_recipe(
                session, str(recipe_name), warnings
            )
            media = await _get_or_create_media(
                session,
                recipe_id=recipe.id,
                date_made=date_made,
                creators_initials=creators_initials,
                measured_pH=measured_pH,
            )
            mp.media_id = media.id
            media_ports[letter] = mp
            if primary_media_id is None:
                primary_media_id = media.id

        if not media_ports:
            raise ValueError(
                f"Channel {row['channel']}: no media ports provided"
            )

        strain = await _get_or_create_strain(
            session, str(row["strain"]), row.get("Genotype"), overwrite_genotypes,
        )

        culture = await _maybe_make_culture(
            session,
            row,
            strain.id,
            default_media_id=primary_media_id,
            warnings=warnings,
            recipe_field="media_culture_recipe_name",
            date_field="media_culture_date_made",
            initials_field="media_culture_creators_initials",
            ph_field="media_culture_measured_pH",
        )

        channel_layout.strain_id = strain.id
        if culture is not None:
            channel_layout.culture_id = culture.id
        await session.flush()

    await session.commit()
    return warnings


# ── Internal helpers ────────────────────────────────────────────

async def _get_device_layout_id(
    session: AsyncSession, experiment_name: str
) -> int:
    """Resolve the DeviceLayout id for an experiment, raising if missing.

    Both write entrypoints assume the experiment + layout already exist
    (the API contract: create the experiment via /experiments/standard first,
    then enter metadata).
    """
    row = (await session.execute(
        select(ExperimentConfig.id, DeviceLayout.id.label("layout_id"))
        .select_from(ExperimentConfig)
        .outerjoin(
            DeviceLayout, DeviceLayout.experiment_id == ExperimentConfig.id
        )
        .where(ExperimentConfig.name == experiment_name)
    )).mappings().first()
    if row is None:
        raise NoResultFound(f"Experiment {experiment_name!r} not found")
    if row["layout_id"] is None:
        raise ValueError(
            f"Experiment {experiment_name!r} has no DeviceLayout — create it "
            "via the experiment creation flow before entering metadata"
        )
    return row["layout_id"]


async def _get_or_create_channel_layout(
    session: AsyncSession, device_layout_id: int, channel_number: int
) -> ChannelLayout:
    obj = (await session.execute(
        select(ChannelLayout)
        .where(ChannelLayout.device_layout_id == device_layout_id)
        .where(ChannelLayout.channel_number == channel_number)
        .limit(1)
    )).scalar_one_or_none()
    if obj is not None:
        return obj
    obj = ChannelLayout(
        device_layout_id=device_layout_id,
        channel_number=channel_number,
    )
    session.add(obj)
    await session.flush()
    return obj


async def _get_or_create_media_port(
    session: AsyncSession, channel_layout_id: int, port_letter: str
) -> MediaPort:
    obj = (await session.execute(
        select(MediaPort)
        .where(MediaPort.channel_layout_id == channel_layout_id)
        .where(MediaPort.port_letter == port_letter)
        .limit(1)
    )).scalar_one_or_none()
    if obj is not None:
        return obj
    obj = MediaPort(
        channel_layout_id=channel_layout_id,
        port_letter=port_letter,
    )
    session.add(obj)
    await session.flush()
    return obj


async def _get_or_create_recipe(
    session: AsyncSession, name: str, warnings: list[str]
) -> Recipe:
    obj = (await session.execute(
        select(Recipe).where(Recipe.name == name).limit(1)
    )).scalar_one_or_none()
    if obj is not None:
        return obj
    obj = Recipe(name=name)
    session.add(obj)
    await session.flush()
    msg = f"Created new recipe: '{name}'"
    logger.warning(msg)
    if msg not in warnings:
        warnings.append(msg)
    return obj


async def _get_or_create_media(
    session: AsyncSession,
    *,
    recipe_id: int,
    date_made: Any,
    creators_initials: Any,
    measured_pH: Any,
) -> Media:
    date_value = _coerce_date(date_made)
    initials_value = _coerce_str(creators_initials, default="")
    pH_value = _coerce_float(measured_pH)

    obj = (await session.execute(
        select(Media).where(and_(
            Media.recipe_id == recipe_id,
            _eq_or_isnull(Media.date_made, date_value),
            Media.creators_initials == initials_value,
            _eq_or_isnull(Media.measured_pH, pH_value),
        )).limit(1)
    )).scalar_one_or_none()
    if obj is not None:
        return obj
    obj = Media(
        recipe_id=recipe_id,
        date_made=date_value,
        creators_initials=initials_value,
        measured_pH=pH_value,
    )
    session.add(obj)
    await session.flush()
    return obj


async def _get_or_create_strain(
    session: AsyncSession,
    name: str,
    genotype: Any,
    overwrite_genotypes: bool,
) -> Strain:
    obj = (await session.execute(
        select(Strain).where(Strain.name == name).limit(1)
    )).scalar_one_or_none()
    created = obj is None
    if created:
        obj = Strain(name=name)
        session.add(obj)
        await session.flush()

    new_genotype = _coerce_str(genotype, default="")
    if obj.genotype_string == "" or overwrite_genotypes:
        if new_genotype != obj.genotype_string:
            obj.genotype_string = new_genotype
            await session.flush()
    return obj


async def _get_or_create_culture(
    session: AsyncSession,
    *,
    strain_id: int,
    media_id: int,
    od600: Optional[float],
    notes: str,
) -> Culture:
    obj = (await session.execute(
        select(Culture).where(and_(
            Culture.strain_id == strain_id,
            Culture.media_id == media_id,
            _eq_or_isnull(Culture.od600, od600),
            Culture.notes == notes,
        )).limit(1)
    )).scalar_one_or_none()
    if obj is not None:
        return obj
    obj = Culture(
        strain_id=strain_id,
        media_id=media_id,
        od600=od600,
        notes=notes,
    )
    session.add(obj)
    await session.flush()
    return obj


async def _maybe_make_culture(
    session: AsyncSession,
    row: pd.Series,
    strain_id: int,
    *,
    default_media_id: Optional[int],
    warnings: list[str],
    recipe_field: str = "culture_media_recipe_name",
    date_field: str = "culture_media_date_made",
    initials_field: str = "culture_media_creators_initials",
    ph_field: str = "culture_media_measured_pH",
) -> Optional[Culture]:
    """Recreate the optional culture-creation branch of the sync helpers.

    Both `enter_experiment_table` and `enter_switch_experiment` only create a
    Culture when the row carries a `loaded_od` field. The culture's media
    defaults to the channel's primary media (port A); if culture-specific
    media columns are populated, get-or-create a separate Media first. The
    field-name prefix differs between the two callers (`culture_media_*` vs
    `media_culture_*`), so the field names are passed in.
    """
    if "loaded_od" not in row.index:
        return None

    culture_recipe_name = row.get(recipe_field)
    culture_date_made = row.get(date_field)
    culture_initials = row.get(initials_field)
    culture_pH = row.get(ph_field)

    culture_media_id = default_media_id
    if (
        not _is_missing(culture_recipe_name)
        and not _is_missing(culture_date_made)
        and not _is_missing(culture_initials)
    ):
        culture_recipe = await _get_or_create_recipe(
            session, str(culture_recipe_name), warnings
        )
        culture_media = await _get_or_create_media(
            session,
            recipe_id=culture_recipe.id,
            date_made=culture_date_made,
            creators_initials=culture_initials,
            measured_pH=culture_pH,
        )
        culture_media_id = culture_media.id

    if culture_media_id is None:
        return None

    od_value = _coerce_float(row.get("loaded_od"))
    notes_payload = json.dumps({
        "pregrowth_format": _coerce_str(row.get("pregrowth_format"), default=None),
    })

    return await _get_or_create_culture(
        session,
        strain_id=strain_id,
        media_id=culture_media_id,
        od600=od_value,
        notes=notes_payload,
    )


def _is_missing(value: Any) -> bool:
    """Treat None / NaN / empty strings as "not provided"."""
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    if isinstance(value, str) and value == "":
        return True
    return False


def _eq_or_isnull(column, value):
    """SQLAlchemy uniqueness comparison that handles NULL correctly."""
    if value is None:
        return column.is_(None)
    return column == value


def _coerce_date(value: Any):
    """Pass through dates / None; parse YYYY-MM-DD strings; treat NaN as None."""
    if _is_missing(value):
        return None
    if isinstance(value, str):
        import datetime
        return datetime.date.fromisoformat(value)
    return value


def _coerce_float(value: Any) -> Optional[float]:
    if _is_missing(value):
        return None
    return float(value)


def _coerce_str(value: Any, *, default):
    if _is_missing(value):
        return default
    return str(value)
