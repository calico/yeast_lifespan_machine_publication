"""
Router for catcher image viewer endpoints.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import NoResultFound
from sqlalchemy.ext.asyncio import AsyncSession

from yeast_lifespan_machine.database.sqlalchemy import get_session

logger = logging.getLogger(__name__)

from ..viewer_models import (
    CatcherInfo,
    CatcherMetadata,
    ImageCacheStats,
    PredictionInfo,
)
from ..services import viewer_service
from ..services.image_cache import catcher_image_cache, experiment_loader_cache

router = APIRouter(prefix="/api/viewer", tags=["viewer"])


@router.get("/catcher/{catcher_id}/metadata", response_model=CatcherMetadata)
async def get_catcher_metadata(
    catcher_id: int, session: AsyncSession = Depends(get_session)
):
    """Return descriptive metadata (strain, media, etc.) for a catcher."""
    try:
        meta = await viewer_service.get_catcher_metadata(session, catcher_id)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Catcher {catcher_id} not found")
    return CatcherMetadata(**meta)


@router.get("/catcher/{catcher_id}/info", response_model=CatcherInfo)
async def get_catcher_info(
    catcher_id: int, session: AsyncSession = Depends(get_session)
):
    """Return metadata for a catcher's image stack."""
    try:
        info = await viewer_service.get_catcher_info(session, catcher_id)
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Catcher {catcher_id} not found")
    return CatcherInfo(**info)


@router.get("/catcher/{catcher_id}/frame")
async def get_catcher_frame(
    catcher_id: int,
    t: int = Query(0, ge=0),
    z: int = Query(0, ge=0),
    c: int = Query(0, ge=0),
    brightness: Optional[int] = Query(None, ge=0),
    segmentation: bool = Query(False),
    z_project: bool = Query(False, description="Max-project across z (ignores z)"),
    session: AsyncSession = Depends(get_session),
):
    """Return a single 2D frame as a JPEG image."""
    try:
        buf = await viewer_service.get_frame_jpeg(
            session, catcher_id, t, z, c, brightness,
            segmentation=segmentation, z_project=z_project,
        )
    except viewer_service.ImageLoadError as e:
        raise HTTPException(status_code=502, detail=e.message)
    return StreamingResponse(buf, media_type="image/jpeg")


@router.get("/catcher/{catcher_id}/predictions", response_model=list[PredictionInfo])
async def get_catcher_predictions(
    catcher_id: int, session: AsyncSession = Depends(get_session)
):
    """Return all lifespan predictions for a catcher."""
    predictions = await viewer_service.get_predictions(session, catcher_id)
    return [PredictionInfo(**p) for p in predictions]


@router.get("/catcher/{catcher_id}/animation")
async def get_catcher_animation(
    catcher_id: int,
    interval: int = Query(125, ge=10, description="Frame interval in ms"),
    bf_z: Optional[int] = Query(None, description="BF z-slice index (None for middle)"),
    format: str = Query("gif", description="Output format: 'gif' or 'mp4'"),
    session: AsyncSession = Depends(get_session),
):
    """Return a montaged animation (GIF or MP4) for a ProcessedCatcher."""
    try:
        buf, media_type = await viewer_service.get_animation_bytes(
            session, catcher_id,
            interval=interval, bf_z=bf_z, format=format,
        )
    except NoResultFound:
        raise HTTPException(status_code=404, detail=f"Catcher {catcher_id} not found")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except viewer_service.ImageLoadError as e:
        raise HTTPException(status_code=502, detail=e.message)
    return StreamingResponse(buf, media_type=media_type)


@router.get("/cache", response_model=ImageCacheStats)
def get_cache_stats():
    """Return current image cache sizes."""
    return ImageCacheStats(
        catcher_cache_size=catcher_image_cache.size,
        experiment_loader_cache_size=experiment_loader_cache.size,
    )


@router.delete("/cache")
def clear_cache():
    """Clear all image caches."""
    catcher_image_cache.clear()
    experiment_loader_cache.clear()
    return {"message": "Image caches cleared"}
