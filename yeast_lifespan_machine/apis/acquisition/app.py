"""Web acquisition control API.

Recreates the tkinter acquisition GUI as a FastAPI app. It runs single-worker on
an instrument PC (or fully mocked for demos) and owns one live ``YlmExperiment``
through the ``AcquisitionSession`` single-owner-thread model (see ``session.py``).

Run:
    python -m yeast_lifespan_machine.apis.main --app acquisition
    # or, fully mocked for local dev / demo:
    MOCK_YLM_HARDWARE=True MOCK_YLM_DISPLAY=True MOCK_MICROFLUIDICS=True \
        python -m yeast_lifespan_machine.apis.main --app acquisition

IMPORTANT: single worker only, and no ``--reload`` in production — the session
owns per-process hardware singletons and child processes (spawn start method).
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles

from .events import close_bus, get_bus, init_bus
from .logstream import get_log_buffer, install_log_capture
from .routers import autofocus as autofocus_router
from .routers import channels as channels_router
from .routers import control as control_router
from .routers import device as device_router
from .routers import experiment as experiment_router
from .routers import microfluidics as microfluidics_router
from .routers import positions as positions_router
from .routers import stage as stage_router
from .session import AcquisitionSession, close_session, get_session, init_session

logger = logging.getLogger(__name__)

# Live-view stream pacing.
_LIVE_TARGET_FPS = 15
# Status poll cadence (replaces the tkinter master.after(1000, ...) monitors).
_STATUS_POLL_SECONDS = 1.0


async def _poll_status() -> None:
    """Poll session state on a fixed tick and publish diffs over SSE."""
    bus = get_bus()
    session = get_session()
    prev = None
    while True:
        try:
            # Finalize a completed device exploration, if any, and announce it.
            explore_event = await asyncio.to_thread(session.service_explore)
            if explore_event is not None:
                bus.publish("explore_done", explore_event)
            # Detect the run thread ending / crashing and surface it.
            run_event = await asyncio.to_thread(session.service_run)
            if run_event is not None:
                bus.publish("run_ended", run_event)
            st = await asyncio.to_thread(session.status)
            if st != prev:
                bus.publish("status", st)
                prev = st
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 — a bad poll must not kill the loop
            logger.debug("status poll error: %s", e)
        await asyncio.sleep(_STATUS_POLL_SECONDS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Build the hardware/experiment once, off the event loop (it spawns the
    # camera subprocess). Wire up the SSE bus and status poller.
    init_bus(asyncio.get_running_loop())
    # Capture LifespanLogger output for the web console (before building the
    # session so its startup messages are captured too).
    install_log_capture()
    await asyncio.to_thread(init_session)
    poller = asyncio.create_task(_poll_status())
    try:
        yield
    finally:
        poller.cancel()
        try:
            await poller
        except asyncio.CancelledError:
            pass
        await asyncio.to_thread(close_session)
        close_bus()


app = FastAPI(
    title="YLM Acquisition API",
    description=(
        "Live microscope acquisition control for the Yeast Lifespan Machine: "
        "live view, snap, z-stack, autofocus, device exploration, and timelapse "
        "control. Recreates the tkinter acquisition GUI as a webapp."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(control_router.router)
app.include_router(experiment_router.router)
app.include_router(device_router.router)
app.include_router(stage_router.router)
app.include_router(channels_router.router)
app.include_router(autofocus_router.router)
app.include_router(microfluidics_router.router)
app.include_router(positions_router.router)


# ── Async accessor dependency ────────────────────────────────────────
def session_dep() -> AcquisitionSession:
    return get_session()


# ── Health & status ──────────────────────────────────────────────────
@app.get("/health")
async def health() -> dict:
    return {"status": "healthy"}


@app.get("/api/acquisition/health")
async def api_health() -> dict:
    return {"status": "healthy"}


@app.get("/api/acquisition/status")
async def status(session: AcquisitionSession = Depends(session_dep)) -> dict:
    """Full session/experiment snapshot — the reconnect/replay payload."""
    return await asyncio.to_thread(session.status)


# ── Real-time streams ────────────────────────────────────────────────
@app.get("/api/acquisition/live.mjpeg")
async def live_mjpeg(session: AcquisitionSession = Depends(session_dep)):
    """MJPEG multipart stream of the latest acquired frame.

    Frames only change while something is acquiring (live/record/snap/stack/run);
    otherwise the last frame is held. Cheap when idle (no re-encoding).
    """
    interval = 1.0 / _LIVE_TARGET_FPS

    async def gen():
        last_version = -1
        while True:
            version, jpeg = session.frame_sink.snapshot()
            if jpeg is not None and version != last_version:
                last_version = version
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n"
                    b"Content-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n"
                    + jpeg + b"\r\n"
                )
            await asyncio.sleep(interval)

    return StreamingResponse(
        gen(), media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.get("/api/acquisition/events")
async def events():
    """Server-Sent Events stream of session state (status, alerts, prompts)."""
    bus = get_bus()
    q = bus.subscribe()

    async def gen():
        try:
            while True:
                event = await q.get()
                yield bus.format_sse(event)
        finally:
            bus.unsubscribe(q)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/acquisition/log")
async def get_log(after: int = 0) -> dict:
    """Recent console lines (LifespanLogger output). Poll with ?after=<seq> or
    just load once and tail live via the SSE `log` event."""
    return {"lines": get_log_buffer().since(after)}


@app.get("/api/acquisition/debug/threads")
async def debug_threads() -> dict:
    """TEMP: dump all thread stacks to locate a hang."""
    import sys
    import traceback

    frames = sys._current_frames()
    out = {}
    for th in __import__("threading").enumerate():
        fr = frames.get(th.ident)
        stack = "".join(traceback.format_stack(fr)[-8:]) if fr else ""
        out[f"{th.name}({th.ident})"] = {"alive": th.is_alive(), "stack": stack}
    return out


@app.get("/")
async def root() -> dict:
    return {
        "message": "YLM Acquisition API",
        "version": "1.0.0",
        "endpoints": {
            "status": "/api/acquisition/status",
            "live": "/api/acquisition/live.mjpeg",
            "events": "/api/acquisition/events",
            "ui": "/api/static/acquisition.html",
        },
    }


# Serve the acquisition frontend page(s) at /api/static (same-origin with the
# API, mirroring the main app).
_FRONTEND_DIR = Path(__file__).resolve().parents[3] / "frontend"
if _FRONTEND_DIR.is_dir():
    app.mount(
        "/api/static",
        StaticFiles(directory=str(_FRONTEND_DIR), html=True),
        name="static",
    )
