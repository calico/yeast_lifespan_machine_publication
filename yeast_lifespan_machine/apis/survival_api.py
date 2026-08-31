"""Standalone FastAPI app exposing the survival-analysis Cox PH models.

Run with::

    uvicorn yeast_lifespan_machine.apis.survival_api:app --reload --port 8011

The same router is designed to drop into the combined YLM API (PR580)
with a single ``app.include_router(survival_router.router)`` call.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import survival as survival_router

app = FastAPI(
    title="YLM Survival Analysis API",
    description=(
        "Fit Cox Proportional Hazards models on uploaded lifespan data "
        "and query summaries, comparisons, and survival curves."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(survival_router.router)


@app.get("/health")
async def health_check():
    return {"status": "healthy"}
