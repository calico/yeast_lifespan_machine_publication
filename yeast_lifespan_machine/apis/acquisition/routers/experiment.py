"""Experiment lifecycle: select experiment, run/pause/resume, config re-pull.

Mirrors the experiment-picker and timelapse controls of the tkinter GUI
(``choose_from_available_experiments``, ``start_imaging_action``,
``stop_timelapse``, ``_resume_imaging_action``). All hardware/ORM work is
funnelled onto the session owner thread.
"""

from __future__ import annotations

import asyncio

from fastapi import APIRouter, Depends, HTTPException

from ..models import (
    ActionResponse,
    ExperimentInfo,
    ResumeRequest,
    SelectExperimentRequest,
)
from ..session import AcquisitionSession, SafetyFaultError, get_session

router = APIRouter(prefix="/api/acquisition", tags=["acquisition-experiment"])


def session_dep() -> AcquisitionSession:
    return get_session()


async def _run(session: AcquisitionSession, fn, *args):
    try:
        return await asyncio.to_thread(session.call, fn, *args)
    except SafetyFaultError as e:
        # Not an error — the UI must confirm and retry with clear_fault=True.
        raise HTTPException(
            status_code=409,
            detail={"safety_fault": True, "message": str(e)},
        ) from e
    except Exception as e:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(e)) from e


@router.get("/experiments", response_model=list[ExperimentInfo])
async def list_experiments(session: AcquisitionSession = Depends(session_dep)):
    """Experiments available for this instrument (active one flagged)."""
    return await _run(session, session.list_experiments)


@router.post("/experiment/select", response_model=ActionResponse)
async def select_experiment(
    req: SelectExperimentRequest,
    session: AcquisitionSession = Depends(session_dep),
):
    """Load a different experiment (only allowed when idle)."""
    result = await _run(session, session.select_experiment, req.name)
    return ActionResponse(detail=f"selected {result['name']}")


@router.post("/experiment/reset", response_model=ActionResponse)
async def reset_experiment(session: AcquisitionSession = Depends(session_dep)):
    """Restart the current experiment fresh (zeroes progress; keeps device map)."""
    result = await _run(session, session.reset_experiment)
    return ActionResponse(detail=f"reset {result.get('name')}")


@router.post("/run/start", response_model=ActionResponse)
async def start_run(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_start_run)
    return ActionResponse(detail="timelapse started")


@router.post("/run/pause", response_model=ActionResponse)
async def pause_run(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_pause_run)
    return ActionResponse(detail="timelapse paused")


@router.post("/run/resume", response_model=ActionResponse)
async def resume_run(
    req: ResumeRequest = ResumeRequest(),
    session: AcquisitionSession = Depends(session_dep),
):
    await _run(session, session.act_resume_run, req.clear_fault)
    return ActionResponse(detail="timelapse resumed")


@router.post("/config/repull", response_model=ActionResponse)
async def repull_config(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_repull_config)
    return ActionResponse(detail="experiment config re-pulled")


@router.post("/config/repull_scope", response_model=ActionResponse)
async def repull_scope_config(session: AcquisitionSession = Depends(session_dep)):
    await _run(session, session.act_repull_scope_config)
    return ActionResponse(detail="scope config re-pulled")
