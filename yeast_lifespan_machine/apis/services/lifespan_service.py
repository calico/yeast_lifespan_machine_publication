"""
Service for lifespan data retrieval and survival curve fitting.

Async SQLAlchemy version. Wraps plotting_tools_async.get_results_as_df and
lifelines fitting, with the same two-layer cache (observations + curves)
as the original Django version.
"""

import logging
from typing import Optional

import lifelines
import numpy as np
import pandas as pd
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.analysis import plotting_tools_async
from yeast_lifespan_machine.analysis.plotting_tools_async import LifespanFilter

from .cache import observation_cache, curve_cache

logger = logging.getLogger(__name__)

# Column mapping from Bokeh app's SPLIT_BY_OPTIONS to DataFrame columns
SPLIT_BY_COLUMN_MAP = {
    "strain": "strain",
    "genotype": "genotype",
    "media": "media",
    "channel": "channel",
    "experiment": "experiment",
    "order": "order",
    "position": "position",
    "version": "version",
    "cv_version": "cv_version",
}

# Event type parsing — mirrors LifespanPlotApp.parse_event
EVENT_TYPE_MAP = {
    "Death": lambda row: "x" in str(row.event_type),
    "Washout": lambda row: "x" not in str(row.event_type),
    "Elongated Death": lambda row: getattr(row, "mode_of_death_prediction", "") == "e",
    "Round Death": lambda row: getattr(row, "mode_of_death_prediction", "") == "r",
    "Unknown Death": lambda row: getattr(row, "mode_of_death_prediction", "") == "u",
}


async def get_lifespan_observations(
    session: AsyncSession,
    channels: list[dict],
    score_threshold: float = 0.5,
) -> pd.DataFrame:
    """Retrieve lifespan observations for the specified channels.

    Uses the observation cache (Layer 1) to avoid repeated DB queries.
    """
    dfs: list[pd.DataFrame] = []

    grouped: dict[tuple, list[int]] = {}
    for ch in channels:
        key = (ch["experiment_name"], ch["processor_version"], ch["cv_version"])
        grouped.setdefault(key, []).append(ch["channel_number"])

    for (experiment, pv, cv), channel_numbers in grouped.items():
        channels_to_query = []

        for c in channel_numbers:
            cached = observation_cache.get(experiment, c, pv, cv)
            if cached is not None:
                logger.debug("Cache hit for %s ch%d v%s cv%s", experiment, c, pv, cv)
                dfs.append(cached)
            else:
                channels_to_query.append(c)

        if not channels_to_query:
            continue

        logger.info(
            "Querying DB for %s channels %s (v=%s, cv=%s)",
            experiment, channels_to_query, pv, cv,
        )
        try:
            df = await plotting_tools_async.get_results_as_df(
                session,
                LifespanFilter(
                    experiment_name=experiment,
                    channel_numbers=channels_to_query,
                    processor_version=pv,
                    cv_versions=[cv],
                    catcher_failed=False,
                    channel_failed=False,
                    c=0,
                ),
            )
            df = df.rename(columns={
                "position_number": "position",
                "processor_version": "version",
                "cv_model_used_version": "cv_version",
            })
            if "position" in df.columns:
                df = df.assign(position=df.position % 9 + 1)

            for c, c_df in df.groupby("channel"):
                observation_cache.put(experiment, c, pv, cv, c_df)

            dfs.append(df)
        except Exception:
            logger.exception("Failed to query %s", experiment)
            continue

    if not dfs:
        return pd.DataFrame()

    combined = pd.concat(dfs, ignore_index=True)

    combined = combined[
        (combined.score >= score_threshold) | (combined.score < 0)
    ]

    combined = _filter_by_best(combined, groupby=["catcher_id", "cv_version"])

    combined = combined.assign(
        death_observed=combined.event_type.str.contains("x", case=False, na=False),
        washout_observed=combined.event_type.str.contains("w", case=False, na=False),
        round_death_observed=combined.mode_of_death_prediction == "r",
        elongated_death_observed=combined.mode_of_death_prediction == "e",
    )

    return combined


async def compute_survival_curves(
    session: AsyncSession,
    channels: list[dict],
    metric: str = "bud_cnt",
    split_by: Optional[list[str]] = None,
    plot_type: str = "km",
    event_type: str = "Death",
    nonevent_handling: str = "censored",
    score_threshold: float = 0.5,
) -> list[dict]:
    """Compute survival or hazard curves for the given channels and settings."""
    if split_by is None:
        split_by = ["strain"]

    channel_keys = [
        (ch["experiment_name"], ch["channel_number"],
         ch["processor_version"], ch["cv_version"])
        for ch in channels
    ]

    cached_curves = curve_cache.get(
        channel_keys, metric, split_by, plot_type,
        event_type, nonevent_handling, score_threshold,
    )
    if cached_curves is not None:
        logger.info("Returning cached curves (%d groups)", len(cached_curves))
        return cached_curves

    df = await get_lifespan_observations(session, channels, score_threshold=score_threshold)
    if df.empty:
        return []

    order_map = {}
    for ch in channels:
        order_val = ch.get("order")
        if order_val is not None:
            key = (ch["experiment_name"], ch["channel_number"],
                   ch["processor_version"], ch["cv_version"])
            order_map[key] = order_val
    if order_map:
        df = df.assign(order=df.apply(
            lambda row: order_map.get(
                (row.experiment, row.channel, row.version, row.cv_version), 99
            ),
            axis=1,
        ))
    elif "order" not in df.columns:
        df = df.assign(order=99)

    df = df.assign(is_event=_parse_events(df, event_type))
    df = _apply_nonevent_handling(df, nonevent_handling)
    if df.empty:
        return []

    groupby_cols = [SPLIT_BY_COLUMN_MAP.get(s, s) for s in split_by]
    groupby_cols = [c for c in groupby_cols if c in df.columns]

    fitter = _fit_km if plot_type == "km" else _fit_hazard

    curves = []
    if not groupby_cols:
        result = fitter(df, metric, "All Selected")
        result["split_values"] = {}
        curves.append(result)
    else:
        channel_only = "channel" in groupby_cols and "experiment" not in groupby_cols
        effective_groupby = groupby_cols.copy()
        if channel_only:
            effective_groupby.append("experiment")

        if "order" in df.columns:
            df = df.sort_values("order")

        for group_name, sub_df in df.groupby(effective_groupby, sort=False):
            if isinstance(group_name, tuple) and channel_only:
                display_name = str(group_name[:-1])
            else:
                display_name = str(group_name)

            if isinstance(group_name, tuple):
                sv = {k: str(v) for k, v in zip(effective_groupby, group_name)}
            else:
                sv = {effective_groupby[0]: str(group_name)}

            result = fitter(sub_df, metric, display_name)
            result["split_values"] = sv
            curves.append(result)

    curve_cache.put(
        channel_keys, metric, split_by, plot_type,
        event_type, nonevent_handling, score_threshold, curves,
    )
    return curves


# ── pure-pandas helpers (no DB) ─────────────────────────────────

def _parse_events(df: pd.DataFrame, event_type: str) -> pd.Series:
    parser = EVENT_TYPE_MAP.get(event_type)
    if parser is None:
        raise ValueError(f"Unknown event_type: {event_type}")
    return df.apply(parser, axis=1)


def _apply_nonevent_handling(df: pd.DataFrame, handling: str) -> pd.DataFrame:
    if handling == "censored":
        pass  # lifelines treats is_event=False as censored
    elif handling == "as_event":
        df = df.copy()
        df["is_event"] = True
    elif handling == "excluded":
        df = df[df.is_event].copy()
    else:
        raise ValueError(f"Unknown nonevent_handling: {handling}")
    return df


def _filter_by_best(
    df: pd.DataFrame, metric: str = "score", groupby: list[str] | None = None
) -> pd.DataFrame:
    """Inline of plotting_tools.filter_by_best (pure pandas)."""
    if groupby is None:
        groupby = ["catcher_id", "cv_model_used_id"]
    if df.empty:
        return df
    df = df.sample(frac=1, random_state=12345).reset_index(drop=True)
    df = df.loc[df.reset_index().groupby(groupby, sort=False)[metric].idxmax()]
    df = df.reset_index(drop=True)
    assert not df.duplicated(subset=groupby).any()
    return df


def _fit_km(df: pd.DataFrame, metric: str, name: str) -> dict:
    kmf = lifelines.KaplanMeierFitter()
    kmf.fit(durations=df[metric], event_observed=df.is_event)
    sf = kmf.survival_function_
    ci = kmf.confidence_interval_survival_function_
    return {
        "name": name,
        "x": sf.index.values.tolist(),
        "y": sf["KM_estimate"].values.tolist(),
        "ci_lower": ci["KM_estimate_lower_0.95"].values.tolist(),
        "ci_upper": ci["KM_estimate_upper_0.95"].values.tolist(),
        "at_risk": kmf.event_table.at_risk.values.tolist(),
        "n": int(df.shape[0]),
    }


def _fit_hazard(df: pd.DataFrame, metric: str, name: str, min_at_risk: int = 10) -> dict:
    naf = lifelines.NelsonAalenFitter()
    naf.fit(durations=df[metric], event_observed=df.is_event)
    bandwidth = 5
    surv = naf.smoothed_hazard_(bandwidth)
    ci = naf.smoothed_hazard_confidence_intervals_(bandwidth)
    if np.any(naf.event_table.at_risk < min_at_risk):
        cutoff_idx = int(np.argmax(naf.event_table.at_risk < min_at_risk))
        cutoff = naf.event_table.index[cutoff_idx]
        surv = surv.loc[:cutoff]
        ci = ci.loc[:cutoff]
    return {
        "name": name,
        "x": surv.index.values.tolist(),
        "y": surv["differenced-NA_estimate"].values.tolist(),
        "ci_lower": ci["NA_estimate_lower_0.95"].values.tolist(),
        "ci_upper": ci["NA_estimate_upper_0.95"].values.tolist(),
        "at_risk": naf.event_table.at_risk.iloc[: len(surv)].values.tolist(),
        "n": int(df.shape[0]),
    }
