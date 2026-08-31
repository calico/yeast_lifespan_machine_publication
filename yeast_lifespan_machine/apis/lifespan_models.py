"""
Pydantic models for the lifespan plotting API.
"""

from typing import Optional

from pydantic import BaseModel, Field


# ── Experiment listing ──────────────────────────────────────────────

class ExperimentListItem(BaseModel):
    """Single row in the experiment table."""
    name: str
    scope_name: Optional[str] = None
    owner_email: Optional[str] = None


# ── Sample / channel listing ────────────────────────────────────────

class SampleItem(BaseModel):
    """A channel+version combination available for plotting."""
    experiment_name: str
    channel_number: int
    strain_name: Optional[str] = None
    genotype: Optional[str] = None
    media: Optional[str] = None
    processor_version: Optional[int] = None
    cv_version: Optional[float] = None


# ── Search ──────────────────────────────────────────────────────────

class SearchResult(BaseModel):
    """Search result containing matched experiments and channels."""
    experiments: list[str]
    channels: list[SampleItem]


# ── Lifespan data request/response ──────────────────────────────────

class ChannelSelection(BaseModel):
    """Identifies a specific channel + processing version to retrieve."""
    experiment_name: str
    channel_number: int
    processor_version: int
    cv_version: float
    order: Optional[int] = None


class LifespanDataRequest(BaseModel):
    """Request body for retrieving raw lifespan observations."""
    channels: list[ChannelSelection]
    score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class LifespanObservation(BaseModel):
    """Single lifespan prediction row returned to the frontend."""
    id: Optional[int] = None
    catcher_id: int
    experiment: str
    strain: Optional[str] = None
    genotype: Optional[str] = None
    media: Optional[str] = None
    channel: int
    bud_cnt: Optional[int] = None
    tls: Optional[float] = None
    frame_start: Optional[int] = None
    frame_stop: Optional[int] = None
    event_type: Optional[str] = None
    mode_of_death_prediction: Optional[str] = None
    score: Optional[float] = None
    version: Optional[int] = None
    cv_version: Optional[float] = None
    culture_id: Optional[int] = None
    z: Optional[int] = None
    position: Optional[int] = None
    death_observed: Optional[bool] = None
    washout_observed: Optional[bool] = None
    round_death_observed: Optional[bool] = None
    elongated_death_observed: Optional[bool] = None


class LifespanDataResponse(BaseModel):
    """Response containing raw lifespan observations."""
    observations: list[LifespanObservation]
    count: int


# ── Survival curve request/response ─────────────────────────────────

class SurvivalCurveRequest(BaseModel):
    """Request body for computing survival curves."""
    channels: list[ChannelSelection]
    metric: str = Field(default="bud_cnt", pattern="^(bud_cnt|tls)$")
    split_by: list[str] = Field(default_factory=lambda: ["strain"])
    plot_type: str = Field(default="km", pattern="^(km|hazard)$")
    event_type: str = Field(
        default="Death",
        pattern="^(Death|Washout|Elongated Death|Round Death|Unknown Death)$",
    )
    nonevent_handling: str = Field(
        default="censored", pattern="^(censored|as_event|excluded)$"
    )
    score_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class CurveGroup(BaseModel):
    """A single fitted curve (one per split-by group)."""
    name: str
    split_values: dict[str, str] = Field(default_factory=dict)
    x: list[float]
    y: list[float]
    ci_lower: list[float]
    ci_upper: list[float]
    at_risk: list[float]
    n: int


class SurvivalCurveResponse(BaseModel):
    """Response containing fitted survival/hazard curves."""
    curves: list[CurveGroup]
    metric: str
    plot_type: str


# ── Cache management ────────────────────────────────────────────────

class CacheStats(BaseModel):
    """Current cache statistics."""
    observation_cache_size: int
    curve_cache_size: int
