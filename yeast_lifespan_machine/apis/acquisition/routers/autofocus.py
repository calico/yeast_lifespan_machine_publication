"""PureFocus autofocus panel (mirrors prior_purefocus_gui).

All endpoints require a hardware autofocus; they 404 if the scope has none.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, ServoRequest, ValueRequest
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-autofocus"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/autofocus")
async def autofocus(session: AcquisitionSession = Depends(session_dep)):
    state = await _run(session, session.autofocus_state)
    if state is None:
        raise HTTPException(status_code=404, detail="No hardware autofocus")
    return state


@router.post("/autofocus/piezo", response_model=ActionResponse)
async def set_piezo(req: ValueRequest, session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_set_piezo_voltage, req.value)
    return ActionResponse(detail="piezo voltage set")


@router.post("/autofocus/offset", response_model=ActionResponse)
async def set_offset(req: ValueRequest, session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_set_af_offset, req.value)
    return ActionResponse(detail="offset set")


@router.post("/autofocus/servo", response_model=ActionResponse)
async def set_servo(req: ServoRequest, session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_set_af_servo, req.enable)
    return ActionResponse(detail="servo " + ("enabled" if req.enable else "disabled"))


@router.post("/autofocus/laser", response_model=ActionResponse)
async def set_laser(req: ValueRequest, session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_set_af_laser, req.value)
    return ActionResponse(detail="laser power set")
