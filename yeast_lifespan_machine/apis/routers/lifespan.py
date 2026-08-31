"""
Router for lifespan data and survival curve endpoints.
"""

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy import get_session

from ..lifespan_models import (
    CacheStats,
    CurveGroup,
    LifespanDataRequest,
    LifespanDataResponse,
    LifespanObservation,
    SurvivalCurveRequest,
    SurvivalCurveResponse,
)
from ..services import lifespan_service
from ..services.cache import curve_cache, observation_cache

router = APIRouter(prefix="/api/lifespan", tags=["lifespan"])

_OBS_FIELDS = [
    "id", "catcher_id", "experiment", "strain", "genotype", "media",
    "channel", "bud_cnt", "tls", "frame_start", "frame_stop",
    "event_type", "mode_of_death_prediction", "score",
    "version", "cv_version", "culture_id", "z", "position",
    "death_observed", "washout_observed", "round_death_observed", "elongated_death_observed",
]


@router.post("/data", response_model=LifespanDataResponse)
async def get_lifespan_data(
    request: LifespanDataRequest,
    session: AsyncSession = Depends(get_session),
):
    """Retrieve raw lifespan observations for the specified channels."""
    channels = [ch.model_dump() for ch in request.channels]
    df = await lifespan_service.get_lifespan_observations(
        session, channels, score_threshold=request.score_threshold,
    )
    if df.empty:
        return LifespanDataResponse(observations=[], count=0)

    available = [c for c in _OBS_FIELDS if c in df.columns]
    result_df = df[available].where(df[available].notnull(), None)
    observations = [
        LifespanObservation(**row) for row in result_df.to_dict("records")
    ]
    return LifespanDataResponse(observations=observations, count=len(observations))


@router.post("/curves", response_model=SurvivalCurveResponse)
async def get_survival_curves(
    request: SurvivalCurveRequest,
    session: AsyncSession = Depends(get_session),
):
    """Compute KM or hazard curves for the specified channels and settings."""
    channels = [ch.model_dump() for ch in request.channels]
    curves = await lifespan_service.compute_survival_curves(
        session,
        channels=channels,
        metric=request.metric,
        split_by=request.split_by,
        plot_type=request.plot_type,
        event_type=request.event_type,
        nonevent_handling=request.nonevent_handling,
        score_threshold=request.score_threshold,
    )
    return SurvivalCurveResponse(
        curves=[CurveGroup(**c) for c in curves],
        metric=request.metric,
        plot_type=request.plot_type,
    )


@router.get("/cache", response_model=CacheStats)
def get_cache_stats():
    """Return current cache sizes."""
    return CacheStats(
        observation_cache_size=observation_cache.size,
        curve_cache_size=curve_cache.size,
    )


@router.delete("/cache")
def clear_cache():
    """Clear both observation and curve caches."""
    observation_cache.clear()
    curve_cache.clear()
    return {"message": "All caches cleared"}
