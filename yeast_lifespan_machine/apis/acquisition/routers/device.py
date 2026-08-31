"""Device setup + exploration: origin/reference, explore, device map.

Mirrors the tkinter checklist step 1-2 flow: set origin & second reference, run
device exploration (with cancel + overwrite confirmation), view/load the device
map. Completion of a running exploration is finalized by the status poller (see
``session.service_explore``), replacing MainYlmGui.monitor_device_explore.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException, Response

from ..models import (
    ActionResponse,
    ExploreRequest,
    LoadDeviceMapRequest,
    SetReferenceRequest,
)
from ..session import AcquisitionSession, ExploreOverwriteError, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-device"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session: AcquisitionSession, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except ExploreOverwriteError as e:
        raise HTTPException(
            status_code=409,
            detail={"confirm": "explore_overwrite", "message": str(e)},
        ) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/device/origin", response_model=ActionResponse)
async def set_origin(
    req: SetReferenceRequest = SetReferenceRequest(),
    session: AcquisitionSession = Depends(session_dep),
):
    await _run(session, session.act_set_origin, req.refine)
    return ActionResponse(detail="origin set")


@router.post("/device/second_reference", response_model=ActionResponse)
async def set_second_reference(
    req: SetReferenceRequest = SetReferenceRequest(),
    session: AcquisitionSession = Depends(session_dep),
):
    await _run(session, session.act_set_second_reference, req.refine)
    return ActionResponse(detail="second reference set")


@router.post("/explore/start", response_model=ActionResponse)
async def start_explore(
    req: ExploreRequest = ExploreRequest(),
    session: AcquisitionSession = Depends(session_dep),
):
    await _run(session, session.act_start_explore, req.force)
    return ActionResponse(detail="exploration started")


@router.post("/explore/cancel", response_model=ActionResponse)
async def cancel_explore(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_cancel_explore)
    return ActionResponse(detail="exploration canceled")


@router.get("/device/map")
async def device_map(session: AcquisitionSession = Depends(session_dep)):
    """PNG render of the current device channel map."""
    png = await _run(session, session.render_device_map)
    return Response(content=png, media_type="image/png")


@router.get("/device/maps", response_model=list[str])
async def list_device_maps(session: AcquisitionSession = Depends(session_dep)):
    return await _run(session, session.list_device_maps)


@router.post("/device/load", response_model=ActionResponse)
async def load_device_map(
    req: LoadDeviceMapRequest, session: AcquisitionSession = Depends(session_dep)
):
    await _run(session, session.load_device_map, req.path)
    return ActionResponse(detail="device map loaded")
