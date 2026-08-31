"""Async SQLAlchemy port of the subset of analysis/media_utils.py used by
the FastAPI surface (list_samples / experiment summary endpoints).

Reuses the pure pandas helpers from media_utils.py — only the DB-bound
functions (get_channel_information, get_intervention_schedule,
parse_media_for_experiment) are reimplemented with async SQLAlchemy.
"""
import json
import logging
import traceback
import warnings
from typing import Optional

import pandas as pd
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

# Pure pandas helpers — no Django dependency at the function level
from yeast_lifespan_machine.analysis.media_utils import (
    generate_state_strings,
    prepare_media_from_state_lookup_table,
    prepare_valve_state_df,
    value_lookup,
)
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ChannelLayout,
    Culture,
    DeviceLayout,
    ExperimentConfig,
    Intervention,
    InterventionType,
    Media,
    MediaPort,
    MicrofluidicChip,
    Recipe,
)

logger = logging.getLogger(__name__)


async def get_channel_information(
    session: AsyncSession, experiment_name: str
) -> pd.DataFrame:
    """One row per (ChannelLayout, MediaPort) with culture media and recipe joined.

    Mirrors media_utils.get_channel_information — the column names are kept
    identical so the downstream pure-pandas helpers work unchanged.
    """
    # Aliased Recipe joins for media_port vs culture media
    rows = (await session.execute(
        select(
            ChannelLayout.id,
            ChannelLayout.channel_number,
            MediaPort.port_letter.label("media_port_letter"),
            Recipe.name.label("media_port_media"),
            Media.alias.label("media_port_alias"),
        )
        .select_from(ChannelLayout)
        .join(DeviceLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .join(ExperimentConfig, DeviceLayout.experiment_id == ExperimentConfig.id)
        .outerjoin(MediaPort, MediaPort.channel_layout_id == ChannelLayout.id)
        .outerjoin(Media, MediaPort.media_id == Media.id)
        .outerjoin(Recipe, Media.recipe_id == Recipe.id)
        .where(ExperimentConfig.name == experiment_name)
    )).mappings().all()

    # Culture media is a separate join chain — fetch in a second query and merge
    culture_rows = (await session.execute(
        select(
            ChannelLayout.id,
            Recipe.name.label("culture_media"),
        )
        .select_from(ChannelLayout)
        .join(DeviceLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .join(ExperimentConfig, DeviceLayout.experiment_id == ExperimentConfig.id)
        .outerjoin(Culture, ChannelLayout.culture_id == Culture.id)
        .outerjoin(Media, Culture.media_id == Media.id)
        .outerjoin(Recipe, Media.recipe_id == Recipe.id)
        .where(ExperimentConfig.name == experiment_name)
    )).mappings().all()

    if not rows:
        raise ValueError(f"No channel information for experiment: {experiment_name}")

    df = pd.DataFrame(rows)
    culture_df = pd.DataFrame(culture_rows).drop_duplicates(subset=["id"])
    df = df.merge(culture_df, on="id", how="left")

    df = df.assign(media_port_media=df.media_port_media.replace({"Undefined Recipe": None}))
    df = df.assign(media_port_media=df["media_port_media"].fillna(df["media_port_alias"]))
    return df


async def get_intervention_schedule(
    session: AsyncSession, experiment_name: str
) -> pd.DataFrame:
    """Mirror of media_utils.get_intervention_schedule."""
    rows = (await session.execute(
        select(
            Intervention.id,
            Intervention.experiment_id,
            Intervention.update_type_id,
            Intervention.data,
        )
        .select_from(Intervention)
        .join(ExperimentConfig, Intervention.experiment_id == ExperimentConfig.id)
        .join(InterventionType, Intervention.update_type_id == InterventionType.id)
        .where(ExperimentConfig.name == experiment_name)
        .where(InterventionType.name == "change_valve")
    )).mappings().all()

    if not rows:
        return pd.DataFrame(
            [], columns=["id", "experiment_id", "update_type_id", "minutes", "data"]
        )

    df = pd.DataFrame(rows)
    df["data"] = df["data"].apply(lambda x: json.loads(x))
    df["data"] = df["data"].apply(
        lambda data: [data[0], data[1].lower().replace("-", "_")]
    )
    df["data"] = df["data"].apply(json.dumps)
    return df


async def parse_media_for_experiment(
    session: AsyncSession, experiment_name: str, verbose: bool = False
) -> pd.DataFrame:
    """Async port of media_utils.parse_media_for_experiment.

    Returns a DataFrame with channel_number index and a `media` column
    containing the state-transition string.
    """
    try:
        channel_df = await get_channel_information(session, experiment_name)
        intervention_df = await get_intervention_schedule(session, experiment_name)
        n_channels_row = (await session.execute(
            select(MicrofluidicChip.n_channels)
            .select_from(ExperimentConfig)
            .join(MicrofluidicChip, ExperimentConfig.microfluidic_chip_id == MicrofluidicChip.id)
            .where(ExperimentConfig.name == experiment_name)
        )).scalar_one_or_none()
        if n_channels_row is None:
            raise ValueError(f"No microfluidic chip linked to experiment {experiment_name}")
        state_df = prepare_valve_state_df(intervention_df, nchannels=n_channels_row).sort_index()
        media_from_state = prepare_media_from_state_lookup_table(channel_df)
        state_df = value_lookup(state_df, media_from_state)

        culture_media_df = (
            channel_df[["channel_number", "culture_media"]]
            .drop_duplicates("channel_number")
            .set_index("channel_number")
        )
        return generate_state_strings(state_df.fillna(""), culture_media_df=culture_media_df)
    except Exception:
        warnings.warn(f"Unable to parse media for experiment {experiment_name}")
        warnings.warn(traceback.format_exc())
        return pd.DataFrame([], columns=["channel_number", "media"])
