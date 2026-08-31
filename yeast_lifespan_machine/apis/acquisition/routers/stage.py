"""Stage jog: single-click relative moves (mirrors stage_controller_gui)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, JogRequest
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-stage"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/stage")
async def stage_position(session: AcquisitionSession = Depends(session_dep)):
    return await _run(session, session.stage_position)


@router.post("/stage/jog", response_model=ActionResponse)
async def jog(req: JogRequest, session: AcquisitionSession = Depends(session_dep)):
    pos = await _run(session, session.act_jog_stage, req.axis, req.step, req.direction)
    return ActionResponse(detail=f"{req.axis} moved", path=str(pos))
