"""Imaging channel selection (mirrors YlmMmGroupSelector for the YLM scope)."""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import ActionResponse, SelectChannelRequest
from ..session import AcquisitionSession, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-channels"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/channels")
async def channels(session: AcquisitionSession = Depends(session_dep)):
    return await _run(session, session.channels_state)


@router.post("/channels/select", response_model=ActionResponse)
async def select_channel(
    req: SelectChannelRequest, session: AcquisitionSession = Depends(session_dep)
):
    await _run(session, session.act_set_channel, req.name)
    return ActionResponse(detail=f"channel {req.name}")
