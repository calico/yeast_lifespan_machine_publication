"""
Service for experiment and sample queries.

Async SQLAlchemy version. Powers the /api/experiments and /api/search routers.
"""

import logging

import pandas as pd
from sqlalchemy import and_, distinct, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import aliased

from yeast_lifespan_machine.analysis import media_utils_async
from yeast_lifespan_machine.database.sqlalchemy.models import (
    ChannelLayout,
    ComputerVisionModel,
    DeviceLayout,
    ExperimentConfig,
    LifespanPrediction,
    Media,
    MediaPort,
    Mutation,
    ProcessedCatcher,
    Recipe,
    Scope,
    Strain,
    StrainMutation,
)

logger = logging.getLogger(__name__)


async def list_experiments(
    session: AsyncSession, filter_on: str = "processed"
) -> list[dict]:
    """Return experiments matching the given filter (newest first).

    `filter_on` selects the boolean ExperimentConfig column to require True.
    """
    column = getattr(ExperimentConfig, filter_on)
    rows = (await session.execute(
        select(
            ExperimentConfig.name,
            Scope.name.label("scope__name"),
            ExperimentConfig.owner_email,
        )
        .select_from(ExperimentConfig)
        .outerjoin(Scope, ExperimentConfig.scope_id == Scope.id)
        .where(column.is_(True))
        .order_by(ExperimentConfig.id.desc())
    )).mappings().all()
    return [dict(r) for r in rows]


async def list_samples(
    session: AsyncSession,
    experiment_names: list[str],
    version_view: str = "all",
) -> list[dict]:
    """Return channel/version combinations for the given experiments.

    `version_view`: 'all', 'latest', or 'first' — when not 'all', collapse
    to one (processor_version, cv_version) per channel.
    """
    if not experiment_names:
        return []

    rows = (await session.execute(
        select(
            ExperimentConfig.name.label("device_layout__experiment__name"),
            ChannelLayout.channel_number,
            Strain.name.label("strain__name"),
            Strain.genotype_string.label("strain__genotype_string"),
            ProcessedCatcher.processor_version_id.label("processor_version"),
            ComputerVisionModel.version.label("cv_version"),
        )
        .select_from(ChannelLayout)
        .join(DeviceLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .join(ExperimentConfig, DeviceLayout.experiment_id == ExperimentConfig.id)
        .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
        .outerjoin(ProcessedCatcher, ProcessedCatcher.channel_id == ChannelLayout.id)
        .outerjoin(LifespanPrediction, LifespanPrediction.catcher_id == ProcessedCatcher.id)
        .outerjoin(ComputerVisionModel, LifespanPrediction.cv_model_used_id == ComputerVisionModel.id)
        .where(ExperimentConfig.name.in_(experiment_names))
        .distinct()
    )).mappings().all()

    if not rows:
        return []

    sample_df = pd.DataFrame(rows).dropna(subset=["cv_version"])
    if sample_df.empty:
        return []

    if version_view != "all":
        sample_df = (
            sample_df.sort_values(
                ["processor_version", "cv_version"],
                ascending=(version_view == "first"),
            )
            .drop_duplicates(
                subset=["device_layout__experiment__name", "channel_number"]
            )
        )

    # Per-experiment: join media state strings parsed from the intervention
    # schedule. parse_media_for_experiment returns a DataFrame indexed by
    # channel_number.
    results = []
    for exp_name, edf in sample_df.groupby("device_layout__experiment__name"):
        media_table = await media_utils_async.parse_media_for_experiment(
            session, exp_name
        )
        edf = edf.merge(
            right=media_table,
            left_on="channel_number",
            right_index=True,
            how="left",
        )
        results.append(edf)

    sample_df = pd.concat(results) if results else sample_df

    sample_df = sample_df.rename(columns={
        "device_layout__experiment__name": "experiment_name",
        "strain__name": "strain_name",
        "strain__genotype_string": "genotype",
    })
    return sample_df.where(pd.notnull(sample_df), None).to_dict("records")


async def search_channels(
    session: AsyncSession, query_terms: list[str]
) -> list[ChannelLayout]:
    """Search for channels matching ALL terms (AND across terms).

    Each term must match in at least one category: strain name (prefix),
    genotype (substring), media recipe (substring), or gene name (substring).

    Returns deduped ChannelLayout instances.
    """
    if not query_terms:
        return []

    matched_ids: set[int] | None = None
    for term in query_terms:
        # OR across categories — all yield ChannelLayout.id
        per_term = (
            select(ChannelLayout.id)
            .select_from(ChannelLayout)
            .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
            .outerjoin(MediaPort, MediaPort.channel_layout_id == ChannelLayout.id)
            .outerjoin(Media, MediaPort.media_id == Media.id)
            .outerjoin(Recipe, Media.recipe_id == Recipe.id)
            .outerjoin(StrainMutation, StrainMutation.strain_id == Strain.id)
            .outerjoin(Mutation, StrainMutation.mutation_id == Mutation.id)
            .where(or_(
                Strain.name.ilike(f"{term}%"),
                Strain.genotype_string.ilike(f"%{term}%"),
                Recipe.name.ilike(f"%{term}%"),
                Mutation.gene.ilike(f"%{term}%"),
            ))
            .distinct()
        )
        rows = (await session.execute(per_term)).scalars().all()
        ids = set(rows)
        matched_ids = ids if matched_ids is None else matched_ids & ids
        if not matched_ids:
            return []

    if not matched_ids:
        return []

    channels = (await session.scalars(
        select(ChannelLayout).where(ChannelLayout.id.in_(matched_ids))
    )).all()
    return list(channels)


async def search_channels_by_category(
    session: AsyncSession,
    strain_terms: list[str] | None = None,
    genotype_terms: list[str] | None = None,
    media_terms: list[str] | None = None,
    gene_terms: list[str] | None = None,
) -> list[ChannelLayout]:
    """Per-category AND search — all terms within each category and across
    categories must match.
    """
    if not any([strain_terms, genotype_terms, media_terms, gene_terms]):
        return []

    stmt = (
        select(ChannelLayout)
        .select_from(ChannelLayout)
        .outerjoin(Strain, ChannelLayout.strain_id == Strain.id)
        .outerjoin(MediaPort, MediaPort.channel_layout_id == ChannelLayout.id)
        .outerjoin(Media, MediaPort.media_id == Media.id)
        .outerjoin(Recipe, Media.recipe_id == Recipe.id)
        .outerjoin(StrainMutation, StrainMutation.strain_id == Strain.id)
        .outerjoin(Mutation, StrainMutation.mutation_id == Mutation.id)
        .distinct()
    )

    if strain_terms:
        for t in strain_terms:
            stmt = stmt.where(Strain.name.ilike(f"{t}%"))
    if genotype_terms:
        for t in genotype_terms:
            stmt = stmt.where(Strain.genotype_string.ilike(f"%{t}%"))
    if media_terms:
        for t in media_terms:
            stmt = stmt.where(Recipe.name.ilike(f"%{t}%"))
    if gene_terms:
        for t in gene_terms:
            stmt = stmt.where(Mutation.gene.ilike(f"%{t}%"))

    return list((await session.scalars(stmt)).all())


async def search_experiments_and_samples(
    session: AsyncSession,
    query: str = "",
    version_view: str = "all",
    max_channels: int = 100,
    strain: str = "",
    genotype: str = "",
    media: str = "",
    gene: str = "",
) -> dict:
    """High-level search: returns matching experiment names and channel rows."""
    strain_terms = strain.strip().split() if strain.strip() else None
    genotype_terms = genotype.strip().split() if genotype.strip() else None
    media_terms = media.strip().split() if media.strip() else None
    gene_terms = gene.strip().split() if gene.strip() else None

    has_category = any([strain_terms, genotype_terms, media_terms, gene_terms])

    if has_category:
        matched_channels = await search_channels_by_category(
            session,
            strain_terms=strain_terms,
            genotype_terms=genotype_terms,
            media_terms=media_terms,
            gene_terms=gene_terms,
        )
    elif query.strip():
        matched_channels = await search_channels(session, query.strip().split())
    else:
        return {"experiments": [], "channels": []}

    if not matched_channels:
        return {"experiments": [], "channels": []}

    matched_channel_ids = [ch.id for ch in matched_channels]

    # Distinct experiment names for the matched channels
    exp_rows = (await session.execute(
        select(ExperimentConfig.name)
        .select_from(ExperimentConfig)
        .join(DeviceLayout, DeviceLayout.experiment_id == ExperimentConfig.id)
        .join(ChannelLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .where(ChannelLayout.id.in_(matched_channel_ids))
        .distinct()
    )).scalars().all()
    experiment_names = list(exp_rows)

    if len(matched_channel_ids) > max_channels:
        return {"experiments": experiment_names, "channels": []}

    # Map matched channel id -> (experiment_name, channel_number) for filtering
    key_rows = (await session.execute(
        select(
            ExperimentConfig.name.label("experiment_name"),
            ChannelLayout.channel_number,
        )
        .select_from(ChannelLayout)
        .join(DeviceLayout, ChannelLayout.device_layout_id == DeviceLayout.id)
        .join(ExperimentConfig, DeviceLayout.experiment_id == ExperimentConfig.id)
        .where(ChannelLayout.id.in_(matched_channel_ids))
    )).all()
    matched_channel_keys = {(r[0], r[1]) for r in key_rows}

    samples = await list_samples(session, experiment_names, version_view=version_view)
    matched_samples = [
        s for s in samples
        if (s["experiment_name"], s["channel_number"]) in matched_channel_keys
    ]
    return {"experiments": experiment_names, "channels": matched_samples}
