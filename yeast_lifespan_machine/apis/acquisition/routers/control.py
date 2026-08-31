"""Live acquisition control: live view, snap, z-stack, autofocus, record.

Thin router — each endpoint funnels the corresponding session action onto the
owner thread via ``asyncio.to_thread(session.call, ...)`` so the event loop is
never blocked and all hardware access stays serialized. Mirrors the button
handlers in ``interfaces/main_acquisition_gui.py``.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, ContrastRequest, StackRequest
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-control"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session: AcquisitionSession, fn, *args) -> object:
    """Run a session action on the owner thread, mapping errors to HTTP 500."""
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001 — surface hardware errors to the client
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.post("/live/start", response_model=ActionResponse)
async def start_live(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_start_live)
    return ActionResponse(detail="live started")


@router.post("/live/stop", response_model=ActionResponse)
async def stop_live(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_stop_live)
    return ActionResponse(detail="live stopped")


@router.post("/snap", response_model=ActionResponse)
async def snap(session: AcquisitionSession = Depends(session_dep)):
    path = await _run(session, session.act_snap)
    return ActionResponse(detail="snapped", path=path)


@router.post("/stack", response_model=ActionResponse)
async def stack(
    req: StackRequest, session: AcquisitionSession = Depends(session_dep)
):
    path = await _run(session, session.act_stack, req.num_slices, req.width_microns)
    return ActionResponse(detail="stack acquired", path=path)


@router.post("/focus", response_model=ActionResponse)
async def focus(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_focus)
    return ActionResponse(detail="focus attempted")


@router.post("/clear_scope_tasks", response_model=ActionResponse)
async def clear_scope_tasks(session: AcquisitionSession = Depends(session_dep)):
    """Recover a wedged microscope after a crash.

    Runs the recovery directly in a threadpool (NOT via the owner thread) so it
    works even when a hung hardware call has blocked the owner thread.
    """
    try:
        result = await asyncio.to_thread(session.clear_scope_tasks)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e
    return ActionResponse(detail=f"scope tasks cleared (freed {result['custody_released']})")


@router.get("/live/contrast")
async def get_contrast(session: AcquisitionSession = Depends(session_dep)):
    """Current live-view contrast settings + most recent frame range."""
    return session.get_contrast()


@router.post("/live/contrast")
async def set_contrast(
    req: ContrastRequest, session: AcquisitionSession = Depends(session_dep)
):
    """Set live-view contrast (pure display state; no hardware)."""
    return session.set_contrast(req.auto, req.min, req.max)


@router.post("/record/start", response_model=ActionResponse)
async def start_record(session: AcquisitionSession = Depends(session_dep)):
    path = await _run(session, session.act_start_record)
    return ActionResponse(detail="recording started", path=path)


@router.post("/record/stop", response_model=ActionResponse)
async def stop_record(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_stop_record)
    return ActionResponse(detail="recording stopped")
