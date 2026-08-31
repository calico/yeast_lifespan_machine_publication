"""
Router for experiment summary endpoints.
"""

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy import get_session

from ..viewer_models import (
    CatcherLocation,
    ExperimentChannelInfo,
    ExperimentSummaryItem,
    PredictedAge,
    StatusMessage,
)
from ..services import summary_service

router = APIRouter(prefix="/api/summary", tags=["summary"])


@router.get("/experiments", response_model=list[ExperimentSummaryItem])
async def list_experiments(session: AsyncSession = Depends(get_session)):
    """List all experiments with status flags."""
    return await summary_service.list_experiments(session)


@router.get("/{experiment_name}/channels", response_model=ExperimentChannelInfo)
async def get_channels(
    experiment_name: str, session: AsyncSession = Depends(get_session)
):
    """Return channel names and grid dimensions for an experiment."""
    try:
        return await summary_service.get_experiment_channels(session, experiment_name)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name!r} not found")


@router.get("/{experiment_name}/grid")
async def get_acquisition_grid(
    experiment_name: str,
    c: int = Query(0, ge=0),
    z: int = Query(0, ge=0),
    session: AsyncSession = Depends(get_session),
):
    """Return the acquisition grid as a PNG image."""
    try:
        buf = await summary_service.get_acquisition_grid_image(
            session, experiment_name, c=c, z=z
        )
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name!r} not found")
    return StreamingResponse(buf, media_type="image/png")


@router.get("/{experiment_name}/frame")
async def get_frame(
    experiment_name: str,
    p: int = Query(0, ge=0),
    t: int = Query(0, ge=0),
    z: int = Query(0, ge=0),
    c: int = Query(0, ge=0),
    brightness: Optional[int] = Query(None, ge=0),
    full_res: bool = Query(True),
    z_project: bool = Query(False, description="Max-project across z (ignores z)"),
    session: AsyncSession = Depends(get_session),
):
    """Return one summary frame as a JPEG."""
    try:
        buf = await summary_service.get_frame_jpeg(
            session, experiment_name,
            p=p, t=t, z=z, c=c,
            brightness=brightness, full_res=full_res, z_project=z_project,
        )
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name!r} not found")
    except summary_service.ImageLoadError as e:
        raise HTTPException(status_code=502, detail=str(e))
    return StreamingResponse(buf, media_type="image/jpeg")


@router.get("/{experiment_name}/messages", response_model=list[StatusMessage])
async def get_messages(
    experiment_name: str, session: AsyncSession = Depends(get_session)
):
    """Return status messages for an experiment."""
    return await summary_service.get_messages(session, experiment_name)


@router.get("/{experiment_name}/predictions", response_model=list[PredictedAge])
async def get_predictions(
    experiment_name: str,
    p: int = Query(0, ge=0),
    t: int = Query(0, ge=0),
    z: int = Query(0, ge=0),
    version: int = Query(-1),
    session: AsyncSession = Depends(get_session),
):
    """Return predicted ages at coordinates for overlay."""
    return await summary_service.get_predicted_ages(
        session, experiment_name, p, t, z, version
    )


@router.get("/{experiment_name}/catchers", response_model=list[CatcherLocation])
async def get_catchers(
    experiment_name: str,
    p: int = Query(0, ge=0),
    t: int = Query(0, ge=0),
    version: int = Query(-1),
    session: AsyncSession = Depends(get_session),
):
    """Return catcher overlay locations (id + drift-corrected x/y) for one position."""
    rows = await summary_service.get_catcher_ids(
        session, experiment_name, p=p, t=t, version=version,
    )
    return [CatcherLocation(**r) for r in rows]


@router.get("/{experiment_name}/versions")
async def get_versions(
    experiment_name: str, session: AsyncSession = Depends(get_session)
):
    """Return available processor version IDs."""
    return await summary_service.get_processor_versions(session, experiment_name)


@router.get("/{experiment_name}/metadata")
async def get_metadata(
    experiment_name: str, session: AsyncSession = Depends(get_session)
):
    """Return per-channel metadata for an experiment."""
    try:
        return await summary_service.get_metadata(session, experiment_name)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name!r} not found")


@router.post("/{experiment_name}/stop")
async def stop_monitoring(
    experiment_name: str, session: AsyncSession = Depends(get_session)
):
    """Stop monitoring an experiment."""
    try:
        await summary_service.stop_monitoring(session, experiment_name)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Experiment {experiment_name!r} not found")
    return {"message": f"Stopped monitoring {experiment_name}"}
