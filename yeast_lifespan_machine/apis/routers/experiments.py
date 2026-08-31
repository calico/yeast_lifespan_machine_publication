"""
Router for experiment and sample listing endpoints.
"""

from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy import get_session

from ..lifespan_models import ExperimentListItem, SampleItem
from ..services import experiment_service

router = APIRouter(prefix="/api/experiments", tags=["experiments"])


@router.get("", response_model=list[ExperimentListItem])
async def list_experiments(
    filter_on: str = Query(
        default="processed",
        pattern="^(processed|qc_performed)$",
        description="Filter experiments by status",
    ),
    session: AsyncSession = Depends(get_session),
):
    """List experiments, newest first."""
    rows = await experiment_service.list_experiments(session, filter_on=filter_on)
    return [
        ExperimentListItem(
            name=r["name"],
            scope_name=r.get("scope__name"),
            owner_email=r.get("owner_email"),
        )
        for r in rows
    ]


@router.get("/samples", response_model=list[SampleItem])
async def list_samples_multi(
    name: Annotated[
        list[str],
        Query(description="Experiment name(s) — repeat for multiple: ?name=exp1&name=exp2"),
    ],
    version_view: str = Query(
        default="all",
        pattern="^(all|latest|first)$",
        description="Which processing versions to show",
    ),
    session: AsyncSession = Depends(get_session),
):
    """List channel/version combinations for one or more experiments."""
    rows = await experiment_service.list_samples(
        session, experiment_names=name, version_view=version_view,
    )
    return [SampleItem(**r) for r in rows]


@router.get("/{experiment_name}/samples", response_model=list[SampleItem])
async def list_samples(
    experiment_name: str,
    version_view: str = Query(
        default="all",
        pattern="^(all|latest|first)$",
        description="Which processing versions to show",
    ),
    session: AsyncSession = Depends(get_session),
):
    """List channel/version combinations available for a single experiment."""
    rows = await experiment_service.list_samples(
        session, experiment_names=[experiment_name], version_view=version_view,
    )
    return [SampleItem(**r) for r in rows]
