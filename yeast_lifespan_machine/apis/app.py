"""
Combined YLM API server.

Includes all non-processor services on a single FastAPI application:
- Experiment configuration (/api/experiment_setup/...)
- Analysis: experiment listing, search, lifespan data & curves (/api/...)
- Viewer: catcher images, experiment summaries (/api/viewer/..., /api/summary/...)

Usage:
    uvicorn yeast_lifespan_machine.apis.app:app --reload
    python -m yeast_lifespan_machine.apis.main --app main

The DB layer is async SQLAlchemy 2.x over aiomysql against a local MySQL server
(driven by the YLM_DB_* env vars); the engine lifecycle is managed by
`_sa_startup` / `_sa_shutdown` below, and `/api/_sa_health` is a connectivity
smoke test. The sync Django ORM stays in use by non-API consumers (dashboard,
notebooks, acquisition, pipelines) — see `database/ylm/settings.py` (plain mysql
backend).
"""

import logging
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .routers import experiment_setup as experiment_setup_router
from .routers import experiments as experiments_router
from .routers import search as search_router
from .routers import lifespan as lifespan_router
from .routers import viewer as viewer_router
from .routers import summary as summary_router

from yeast_lifespan_machine.database.sqlalchemy import (
    dispose_engine,
    get_session,
    init_engine,
)
from yeast_lifespan_machine.database.sqlalchemy.models import Scope

logger = logging.getLogger(__name__)

app = FastAPI(
    title="YLM API",
    description=(
        "Unified API for the Yeast Lifespan Machine: "
        "experiment configuration, lifespan analysis, and image viewing."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Register all routers ────────────────────────────────────────
app.include_router(experiment_setup_router.router)
app.include_router(experiments_router.router)
app.include_router(search_router.router)
app.include_router(lifespan_router.router)
app.include_router(viewer_router.router)
app.include_router(summary_router.router)


# Serve static HTML pages from frontend/ (index.html, viewer.html, etc.)
# at /api/static/* — same-origin with the API so the pages can use
# relative URLs and the GCE Ingress already routes /api/* here.
_FRONTEND_DIR = Path(__file__).resolve().parents[2] / "frontend"
if _FRONTEND_DIR.is_dir():
    app.mount(
        "/api/static",
        StaticFiles(directory=str(_FRONTEND_DIR), html=True),
        name="static",
    )


# ── Async SQLAlchemy engine ─────────────────────────────────────

@app.on_event("startup")
async def _sa_startup():
    await init_engine()


@app.on_event("shutdown")
async def _sa_shutdown():
    await dispose_engine()


@app.get("/api/_sa_health")
async def sa_health(session: AsyncSession = Depends(get_session)):
    """Smoke test for the async SQLAlchemy connection layer.

    Proves cloud-sql-proxy + aiomysql + SQLAlchemy async engine wiring is
    intact end-to-end. Returns the id of the first row in ylm_scope.
    """
    row = (await session.scalars(select(Scope.id).limit(1))).first()
    return {"status": "ok", "first_scope_id": row}


# ── Root & health ───────────────────────────────────────────────

@app.get("/")
async def root():
    """API root — lists all available endpoint groups."""
    return {
        "message": "YLM API",
        "version": "1.0.0",
        "endpoint_groups": {
            "experiment_setup": "/api/experiment_setup/",
            "analysis_experiments": "/api/experiments",
            "analysis_search": "/api/search?q=<terms>",
            "analysis_curves": "/api/lifespan/curves",
            "analysis_data": "/api/lifespan/data",
            "viewer_catcher": "/api/viewer/catcher/{id}/info",
            "viewer_summary": "/api/summary/experiments",
            "sqlalchemy_smoke": "/api/_sa_health",
        },
    }


@app.get("/health")
async def health_check():
    return {"status": "healthy"}


@app.get("/api/health")
async def api_health_check():
    return {"status": "healthy"}
