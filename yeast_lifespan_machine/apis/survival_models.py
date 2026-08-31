"""Pydantic models for the survival-analysis API."""

from typing import Any

from pydantic import BaseModel, Field


class CoxPHCreateRequest(BaseModel):
    """Request body for fitting a generic ``CoxPHModel``."""

    df: list[dict[str, Any]] = Field(
        ..., description="Lifespan observations as records (one dict per row)."
    )
    formula: str = Field(
        ..., description="Right-hand side of the R-style model formula."
    )
    duration_col: str = "T"
    event_col: str = "E"


class YlmCoxPHCreateRequest(BaseModel):
    """Request body for fitting a ``YlmCoxPHModel`` over YLM lifespan data."""

    df: list[dict[str, Any]] = Field(
        ..., description="YLM lifespan observations as records."
    )
    formula: str = "strain * media + cluster(experiment_channel)"
    duration_col: str = "bud_cnt"
    event_col: str = "E"


class ModelTokenResponse(BaseModel):
    """Metadata returned after fitting a model or looking one up."""

    token: str
    model_type: str
    formula: str
    duration_col: str
    event_col: str
    predictor_names: list[str]
    n_obs: int


class CacheStats(BaseModel):
    size: int
    maxsize: int
    ttl_seconds: int


class RecordsResponse(BaseModel):
    """Generic records-orient response for tabular method results."""

    records: list[dict[str, Any]]
