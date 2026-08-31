"""Microfluidics pressure control (mirrors microfluidics_controller_gui).

404s if the experiment has no microfluidics controller.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, PressureRequest
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-microfluidics"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/microfluidics")
async def microfluidics(session: AcquisitionSession = Depends(session_dep)):
    state = await _run(session, session.microfluidics_state)
    if state is None:
        raise HTTPException(status_code=404, detail="No microfluidics controller")
    return state


@router.post("/microfluidics/pressure", response_model=ActionResponse)
async def set_pressure(
    req: PressureRequest, session: AcquisitionSession = Depends(session_dep)
):
    await _run(session, session.act_set_pressure, req.channel, req.psi)
    return ActionResponse(detail=f"channel {req.channel} -> {req.psi} psi")
