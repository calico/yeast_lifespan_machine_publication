"""Positioning: origin/second-reference coords + goto, channel summary.

Mirrors the essentials of YlmPositioningWindow. The full per-position click grid
is represented read-only here (counts); the device-map PNG visualizes the layout.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, ChannelRef, PositionRef
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-positions"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/positions")
async def positions(session: AcquisitionSession = Depends(session_dep)):
    return await _run(session, session.positions_state)


@router.post("/positions/goto_origin", response_model=ActionResponse)
async def goto_origin(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_goto_origin)
    return ActionResponse(detail="moved to origin")


@router.post("/positions/goto_second_reference", response_model=ActionResponse)
async def goto_second_reference(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_goto_second_reference)
    return ActionResponse(detail="moved to second reference")


@router.post("/positions/goto", response_model=ActionResponse)
async def goto_position(req: PositionRef, session: AcquisitionSession = Depends(session_dep)):
    """Move the stage to a saved imaging position (channel, position)."""
    await _run(session, session.act_goto_position, req.channel, req.position)
    return ActionResponse(detail=f"moved to {req.channel}-{req.position}")


@router.post("/positions/goto_marker", response_model=ActionResponse)
async def goto_marker(req: ChannelRef, session: AcquisitionSession = Depends(session_dep)):
    """Move the stage to a channel's marker."""
    await _run(session, session.act_goto_channel_marker, req.channel)
    return ActionResponse(detail=f"moved to marker {req.channel}")
