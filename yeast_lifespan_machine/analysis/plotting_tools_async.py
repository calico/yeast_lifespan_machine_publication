"""Async SQLAlchemy port of the analysis/plotting_tools.py functions used
by the FastAPI surface.

Per the migration plan, the original `*args, **kwargs` interface of
`get_results_as_df` is replaced with an explicit `LifespanFilter` dataclass.
The synchronous Django `plotting_tools.py` stays intact for notebook callers.
"""
from __future__ import annotations

import json
import logging
import traceback
import warnings
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.analysis.media_utils_async import (
    parse_media_for_experiment,
)
from yeast_lifespan_machine.analysis.plotting_tools import (
    get_catcher_position_um,
)
from yeast_lifespan_machine.database.sqlalchemy.helpers import string_to_array
from yeast_lifespan_machine.database.sqlalchemy.models import (
    CatcherProcessingData,
    CatcherProcessingVersion,
    ChannelLayout,
    ComputerVisionModel,
    ExperimentConfig,
    LifespanPrediction,
    ModeOfDeathPrediction,
    ProcessedCatcher,
    Scope,
    Strain,
)

logger = logging.getLogger(__name__)


@dataclass
class LifespanFilter:
    """Replacement for plotting_tools.get_results_as_df's dynamic kwargs.

    Captures every filter actually used by the FastAPI lifespan_service.
    Add fields here as new filtering needs come up.
    """
    experiment_name: Optional[str] = None
    channel_numbers: Optional[list[int]] = None
    processor_version: Optional[int] = None
    cv_versions: Optional[list[float]] = None
    catcher_failed: Optional[bool] = False
    channel_failed: Optional[bool] = False
    c: Optional[int] = None
    score_or_negative_threshold: Optional[float] = None  # score>=t OR score<0


async def get_results_as_df(
    session: AsyncSession, f: LifespanFilter
) -> pd.DataFrame:
    """Return a DataFrame of LifespanPrediction rows joined with their
    catcher/channel/strain/cv-model context. Column shape mirrors the
    Django get_results_as_df output exactly so downstream pandas code in
    lifespan_service / plotting_tools doesn't need to change.

    cv_versions is translated to ComputerVisionModel ids first to keep the
    `WHERE cv_model_used_id IN (…)` filter cheap (the Django version did
    the same id-substitution trick).
    """
    cv_id_filter: Optional[list[int]] = None
    if f.cv_versions:
        v2id = {
            row.version: row.id
            for row in (await session.execute(
                select(ComputerVisionModel.id, ComputerVisionModel.version)
                .where(ComputerVisionModel.name == "lifespan_prediction_model")
            )).all()
        }
        cv_id_filter = [v2id.get(v, v) for v in f.cv_versions]

    stmt = (
        select(
            LifespanPrediction.id,
            LifespanPrediction.catcher_id,
            LifespanPrediction.image_used_id,
            LifespanPrediction.frame_start,
            LifespanPrediction.frame_stop,
            LifespanPrediction.bud_cnt,
            LifespanPrediction.score,
            LifespanPrediction.event_type,
            LifespanPrediction.age_at_frame,
            LifespanPrediction.cv_model_used_id,
            LifespanPrediction.z,
            LifespanPrediction.c,
            ChannelLayout.channel_number.label("channel"),
            ChannelLayout.failed.label("channel_failed"),
            ProcessedCatcher.failed.label("catcher_failed"),
            Strain.name.label("strain"),
            Strain.genotype_string.label("genotype"),
            ProcessedCatcher.processor_version_id.label("processor_version"),
            ProcessedCatcher.name.label("catcher_name"),
            ExperimentConfig.name.label("experiment"),
            (LifespanPrediction.frame_stop - LifespanPrediction.frame_start).label("tls"),
            ChannelLayout.culture_id.label("culture_id"),
            ProcessedCatcher.processed_tif.label("tif_path"),
            ProcessedCatcher.position_number.label("position_number"),
            ComputerVisionModel.version.label("cv_model_used_version"),
            ModeOfDeathPrediction.predicted_class.label("mode_of_death_prediction"),
        )
        .select_from(LifespanPrediction)
        .join(ProcessedCatcher, LifespanPrediction.catcher_id == ProcessedCatcher.id)
        .outerjoin(ChannelLayout, ProcessedCatcher.channel_id == ChannelLayout.id)
        .outerjoin(ExperimentConfig, ProcessedCatcher.experiment_id == ExperimentConfig.id)
        .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
        .outerjoin(ComputerVisionModel, LifespanPrediction.cv_model_used_id == ComputerVisionModel.id)
        .outerjoin(
            ModeOfDeathPrediction,
            ModeOfDeathPrediction.lifespanprediction_id == LifespanPrediction.id,
        )
    )

    if f.experiment_name is not None:
        stmt = stmt.where(ExperimentConfig.name == f.experiment_name)
    if f.channel_numbers:
        stmt = stmt.where(ChannelLayout.channel_number.in_(f.channel_numbers))
    if f.processor_version is not None:
        stmt = stmt.where(ProcessedCatcher.processor_version_id == f.processor_version)
    if cv_id_filter is not None:
        stmt = stmt.where(LifespanPrediction.cv_model_used_id.in_(cv_id_filter))
    if f.catcher_failed is not None:
        stmt = stmt.where(ProcessedCatcher.failed == f.catcher_failed)
    if f.channel_failed is not None:
        stmt = stmt.where(ChannelLayout.failed == f.channel_failed)
    if f.c is not None:
        stmt = stmt.where(LifespanPrediction.c == f.c)
    if f.score_or_negative_threshold is not None:
        stmt = stmt.where(or_(
            LifespanPrediction.score >= f.score_or_negative_threshold,
            LifespanPrediction.score < 0,
        ))

    rows = (await session.execute(stmt)).mappings().all()
    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Override the SQL `frame_stop - frame_start` with a real time delta in
    # hours, derived per-experiment from img_to_time_offset_actual (falls
    # back to img_to_time_offset). Mirrors plotting_tools.get_results_as_df:
    # without this the column is in *frames*, not hours, and looks ~10-100x
    # too large for typical 15-min interval experiments.
    await _convert_tls_to_hours(session, df)
    # Per-experiment merge of the channel→media state-string table. Mirrors
    # the post-query block in plotting_tools.get_results_as_df.
    df = await _merge_media_per_experiment(session, df)
    # Per-experiment catcher (x, y) coordinates in microns. Same source
    # block in the sync version (line ~165).
    await _add_catcher_locations_per_experiment(session, df)
    return df


async def _add_catcher_locations_per_experiment(
    session: AsyncSession, df: pd.DataFrame
) -> None:
    """Populate `channel_location_x_um` / `channel_location_y_um` columns
    in-place from each catcher's name + the experiment's scope geometry.

    Mirrors the second per-experiment block in
    `plotting_tools.get_results_as_df`. One batched query fetches every
    needed scope (pixel_size + idp_buffer_shape) keyed by experiment name;
    `get_catcher_position_um` (pure-python helper from the sync module)
    does the per-row math. Per-experiment AttributeError / parse failures
    fall back to (0, 0), matching the sync `except AttributeError` branch.
    """
    if df.empty or "experiment" not in df.columns or "catcher_name" not in df.columns:
        df["channel_location_x_um"] = 0
        df["channel_location_y_um"] = 0
        return

    exp_names = df["experiment"].dropna().unique().tolist()
    if not exp_names:
        df["channel_location_x_um"] = 0
        df["channel_location_y_um"] = 0
        return

    rows = (await session.execute(
        select(
            ExperimentConfig.name,
            Scope.pixel_size,
            Scope.idp_buffer_shape,
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .where(ExperimentConfig.name.in_(exp_names))
    )).mappings().all()
    geom_by_exp = {r["name"]: r for r in rows}

    # Pre-allocate with the sync version's fallback (0, 0). Per-experiment
    # successes overwrite below.
    df["channel_location_x_um"] = 0.0
    df["channel_location_y_um"] = 0.0

    for name in exp_names:
        geom = geom_by_exp.get(name)
        if geom is None:
            continue
        try:
            pixel_size = geom["pixel_size"]
            img_shape_px = [
                int(d) for d in geom["idp_buffer_shape"].split(",")[1:]
            ]
        except (AttributeError, ValueError, TypeError):
            continue

        mask = df["experiment"] == name
        try:
            coords = np.stack(
                df.loc[mask, "catcher_name"].apply(
                    lambda catcher_name: get_catcher_position_um(
                        catcher_name, pixel_size, img_shape_px,
                    )
                ).values
            )
        except (AttributeError, ValueError, TypeError):
            continue
        df.loc[mask, "channel_location_x_um"] = coords[:, 0]
        df.loc[mask, "channel_location_y_um"] = coords[:, 1]


async def _merge_media_per_experiment(
    session: AsyncSession, df: pd.DataFrame
) -> pd.DataFrame:
    """Merge in the per-experiment, per-channel media state-string column.

    The sync `plotting_tools.get_results_as_df` calls
    `media_utils.parse_media_for_experiment(exp_name)` once per experiment
    and merges its `media`-indexed-by-channel_number frame into the result.
    Without this the async port returns a DataFrame with no `media`
    column. Per-experiment failures are swallowed so the rest of the rows
    still come back populated.
    """
    if df.empty or "experiment" not in df.columns or "channel" not in df.columns:
        if "media" not in df.columns:
            df["media"] = None
        return df

    exp_names = df["experiment"].dropna().unique().tolist()
    pieces: list[pd.DataFrame] = []
    for name in exp_names:
        try:
            media_df = await parse_media_for_experiment(session, name)
        except Exception:
            logger.exception("parse_media_for_experiment failed for %s", name)
            continue
        if media_df is None or media_df.empty:
            continue
        # parse_media_for_experiment returns a DataFrame indexed by
        # channel_number with a `media` column. Flatten + tag for join.
        flat = media_df.reset_index()
        if "channel_number" in flat.columns:
            flat = flat.rename(columns={"channel_number": "channel"})
        if "media" not in flat.columns or "channel" not in flat.columns:
            continue
        flat = flat[["channel", "media"]].copy()
        flat["experiment"] = name
        pieces.append(flat[["experiment", "channel", "media"]])

    if not pieces:
        df["media"] = None
        return df

    media_combined = pd.concat(pieces, ignore_index=True)
    # Cast both join keys to the same dtype to avoid silent merge misses
    # (left.channel often arrives as object/int64 mix from .mappings()).
    media_combined["channel"] = media_combined["channel"].astype("Int64")
    df["channel"] = df["channel"].astype("Int64")
    return df.merge(media_combined, on=["experiment", "channel"], how="left")


async def _convert_tls_to_hours(
    session: AsyncSession, df: pd.DataFrame
) -> None:
    """In-place override of df['tls'] from frame-count to hours.

    One per-experiment query batched across all experiments in the frame.
    Per-experiment failures (corrupt array, etc.) leave the original frame
    delta in place — same fallback as the sync version's `except (OSError,
    ValueError)` branch.
    """
    if "experiment" not in df.columns:
        return
    exp_names = df["experiment"].dropna().unique().tolist()
    if not exp_names:
        return

    rows = (await session.execute(
        select(
            ExperimentConfig.name,
            ExperimentConfig.img_to_time_offset,
            ExperimentConfig.img_to_time_offset_actual,
        ).where(ExperimentConfig.name.in_(exp_names))
    )).mappings().all()

    for r in rows:
        text = r["img_to_time_offset_actual"] or r["img_to_time_offset"]
        if not text:
            continue
        try:
            # img_to_time_offset shape: (P, Z, C, T) in minutes.
            t_offsets = string_to_array(text)[0, 0, 0, :]
        except Exception:
            continue
        mask = df["experiment"] == r["name"]
        sub = df.loc[mask, ["frame_start", "frame_stop"]].astype(int)
        starts = sub["frame_start"].to_numpy()
        stops = sub["frame_stop"].to_numpy()
        try:
            df.loc[mask, "tls"] = (t_offsets[stops] - t_offsets[starts]) / 60
        except (IndexError, ValueError):
            # frame indices outside the time-offset array — leave the
            # frame delta alone for these rows.
            continue


async def get_catcher_ids_and_corrected_coords_async(
    session: AsyncSession,
    experiment_name: str,
    position_number: int,
    t: int = 20,
    processor_version: Optional[int] = None,
) -> pd.DataFrame:
    """Async port of `get_catcher_ids_and_corrected_coords`.

    Returns a DataFrame with columns ``id``, ``name``, ``x``, ``y`` for the
    catchers at ``position_number`` in ``experiment_name``. The (x, y) values
    are extracted from the catcher names ("Pos…_xNNN_yNNN") and, when the
    processor stored a per-position drift table, corrected by the YX drift at
    timepoint ``t``. Falls back to uncorrected coordinates with a warning if
    drift data is missing or unparseable (matches the sync version).

    The Django ``**kwargs`` filter forwarding is replaced with a single
    explicit knob — ``processor_version`` — since the API only ever passes
    that one. Add more parameters here if a future caller needs them.
    """
    stmt = (
        select(ProcessedCatcher.id, ProcessedCatcher.name)
        .select_from(ProcessedCatcher)
        .join(
            ExperimentConfig,
            ProcessedCatcher.experiment_id == ExperimentConfig.id,
        )
        .where(ExperimentConfig.name == experiment_name)
        .where(ProcessedCatcher.position_number == position_number)
    )
    if processor_version is not None:
        stmt = stmt.where(ProcessedCatcher.processor_version_id == processor_version)

    rows = (await session.execute(stmt)).mappings().all()
    if not rows:
        return pd.DataFrame(columns=["id", "name", "x", "y"], dtype="object")

    df = pd.DataFrame(rows)
    df["x"] = df["name"].str.extract(r"Pos[0-9]+_?x([0-9]+)_?y[0-9]+").astype(float)
    df["y"] = df["name"].str.extract(r"Pos[0-9]+_?x[0-9]+_?y([0-9]+)").astype(float)

    try:
        drift_stmt = (
            select(CatcherProcessingData.data)
            .select_from(CatcherProcessingData)
            .join(
                CatcherProcessingVersion,
                CatcherProcessingData.version_id == CatcherProcessingVersion.id,
            )
            .join(
                ExperimentConfig,
                CatcherProcessingVersion.experiment_id == ExperimentConfig.id,
            )
            .where(ExperimentConfig.name == experiment_name)
            .where(CatcherProcessingData.position == position_number)
        )
        if processor_version is not None:
            drift_stmt = drift_stmt.where(
                CatcherProcessingVersion.id == processor_version
            )
        drift_stmt = drift_stmt.limit(1)

        data_text = (await session.execute(drift_stmt)).scalar_one_or_none()
        if data_text:
            yx_drifts = np.asarray(json.loads(data_text)["drifts_yx"])[t]
            df["y"] += yx_drifts[0]
            df["x"] += yx_drifts[1]
    except Exception:
        msg = "Unable to correct catcher coordinates for drifts!\nException:\n"
        msg += traceback.format_exc()
        msg += "\n Becareful using these uncorrected coordinates!"
        warnings.warn(msg)

    return df
