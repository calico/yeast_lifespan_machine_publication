"""FastAPI service to launch and monitor the local processing pipelines.

Three pipeline steps are exposed:

- ``POST /process`` — the catcher-patch pipeline
  (``yeast_lifespan_machine.process.run_process_experiment``): reads raw TIFs
  from ``data/raw_tifs`` and writes assembled stacks to ``data/processed_tifs``
  and per-catcher JPGs to ``data/processed_jpgs``.
- ``POST /cv`` — the CV inference pipeline
  (``yeast_lifespan_machine.processor_cv.script.run_cv_pipeline``): reads the
  catcher JPGs (resolved from the DB) and writes predictions/segmentations to
  ``data/cv_results/{experiment}``.
- ``POST /image_statistics`` — the per-catcher time-lapse image-statistics
  pipeline (``yeast_lifespan_machine.analysis.processor_pipeline.timelapse_img_statistics``):
  reads each catcher's processed stack + CV segmentation mask and writes a
  parquet of per-timepoint intensity/size/foci statistics to
  ``data/image_statistics/{experiment}.parquet``.

Each launch returns a ``run_id``; runs are tracked on disk under ``data/runs``
(see ``run_registry``) so their status survives API restarts. Runs execute as
detached subprocesses in this container, so this service must be built from the
heavier processor image (torch + scipy + ...), see
``dockerfiles/processor.Dockerfile``.

Usage:
    python -m yeast_lifespan_machine.apis.main --app pipeline
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from yeast_lifespan_machine.utils import config
from .services import run_registry
from .services.run_registry import DATA_DIR

logger = logging.getLogger(__name__)

app = FastAPI(
    title="YLM Pipeline API",
    description="Launch and monitor the catcher-patch (process) and CV pipelines.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Data locations ──────────────────────────────────────────────────
# Read the directory layout from config.json. The config values are repo-root
# relative (e.g. "./data/processed_tifs"); resolve them to absolute paths
# anchored at the repo root (DATA_DIR.parent) so the launched subprocesses —
# which run with their own per-run cwd — get unambiguous paths.
_REPO_ROOT = DATA_DIR.parent


def _cfg_dir(key: str, default_subdir: str) -> Path:
    """Absolute path for a config directory, anchored at the repo root."""
    val = config.CONFIG.get(key) or f"./data/{default_subdir}"
    p = Path(val)
    return p if p.is_absolute() else (_REPO_ROOT / p)


RAW_TIFS_DIR = str(_cfg_dir("RAW_IMAGES_DIR", "raw_tifs"))
PROCESSED_TIFS_DIR = str(_cfg_dir("PROCESSED_TIFS_DIR", "processed_tifs"))
PROCESSED_JPGS_DIR = str(_cfg_dir("PROCESSED_JPGS_DIR", "processed_jpgs"))
CV_RESULTS_DIR = _cfg_dir("CV_RESULTS_DIR", "cv_results")
IMAGE_STATISTICS_DIR = _cfg_dir("IMAGE_STATISTICS_DIR", "image_statistics")

PROCESS_MODULE = "yeast_lifespan_machine.process.run_process_experiment"
CV_MODULE = "yeast_lifespan_machine.processor_cv.script.run_cv_pipeline"
STATS_MODULE = "yeast_lifespan_machine.analysis.processor_pipeline.timelapse_img_statistics"


def _experiment_has_channel_layout(experiment_name: str) -> bool:
    """True if channel-layout metadata exists for the experiment.

    Processing registers every assembled stack against a ``ChannelLayout`` row
    (media/strain loaded into each microfluidic channel). Those rows are created
    when the experiment's layout is entered on the setup page. Without them the
    pipeline runs to completion and only fails at the final DB registration
    (``ChannelLayout.DoesNotExist``), so we check up front and refuse to launch.
    """
    import yeast_lifespan_machine as ylm
    from django.db import close_old_connections

    ylm.db.connect()
    close_old_connections()  # drop any connection left stale between requests
    return ylm.db.models.ChannelLayout.objects.filter(
        device_layout__experiment__name=experiment_name
    ).exists()


def _all_catcher_ids(experiment_name: str) -> list[int]:
    """ProcessedCatcher ids for the experiment's most recent processing version.

    CV runs against catchers produced by ``process``. An experiment can have
    several processing versions; we take the newest one so re-running CV after a
    re-process picks up the current catchers (and we skip catchers flagged
    ``failed``). Returns an empty list if the experiment has not been processed.
    """
    import yeast_lifespan_machine as ylm
    from django.db import close_old_connections

    ylm.db.connect()
    close_old_connections()
    latest = (
        ylm.db.models.CatcherProcessingVersion.objects
        .filter(experiment__name=experiment_name)
        .order_by("-id")
        .first()
    )
    qs = ylm.db.models.ProcessedCatcher.objects.filter(
        experiment__name=experiment_name, failed=False
    )
    if latest is not None:
        qs = qs.filter(processor_version=latest)
    return list(qs.values_list("id", flat=True))


# ── Request models ──────────────────────────────────────────────────

class ProcessRequest(BaseModel):
    experiment_name: str
    # All ranges optional: omit to process the whole experiment (the pipeline's
    # slices default to "all" when an end is not given).
    t_start: Optional[int] = None
    t_end: Optional[int] = None
    p_start: Optional[int] = None
    p_end: Optional[int] = None
    z_start: Optional[int] = None
    z_end: Optional[int] = None
    im_start: Optional[int] = None
    im_end: Optional[int] = None
    num_workers: int = 4
    version_description: str = Field(
        "local_run", description="Unique description for this processing version."
    )


class CVRequest(BaseModel):
    experiment_name: str
    # Omit (or pass empty) to run every catcher from the experiment's latest
    # processing version — resolved server-side from the database.
    test_list: Optional[list[int]] = Field(
        None, description="ProcessedCatcher ids to run; None = all (latest version)."
    )
    cv_model_version: str = "1.5"
    mode_of_death_model_version: str = "1.0"
    segmentation_model_version: str = "0.1"
    # Optional explicit weight paths; default to processor_cv/resources/*.pth.
    cnt_weight: Optional[str] = None
    dw0_weight: Optional[str] = None
    dw1_weight: Optional[str] = None
    mod_weight: Optional[str] = None
    seg_weight: Optional[str] = None
    # Demo mode: process only the first few catchers so the CPU-bound CV step
    # finishes quickly for a demonstration (not for real analysis).
    demo: bool = False


class ImageStatsRequest(BaseModel):
    experiment_name: str
    # Optional processing-version label: filters catchers by processor_version
    # and labels the output parquet (<exp>.<version>.parquet). None -> latest /
    # <exp>.parquet.
    version: Optional[str] = None
    num_workers: int = 4
    block_size: int = 16
    # Number of coarse checkpoint chunks; 1 is fine for the small local runs the
    # demo produces (avoids extra .npy checkpoint files).
    n_chunks: int = 1
    # Demo mode: cap the number of catchers processed so this step finishes
    # quickly for a demonstration (not for real analysis).
    demo: bool = False
    demo_limit: int = 10


class RunResponse(BaseModel):
    run_id: str
    kind: str
    status: str
    experiment_name: Optional[str] = None


# ── Endpoints ───────────────────────────────────────────────────────

@app.get("/health")
def health() -> dict:
    return {"status": "healthy", "data_dir": str(DATA_DIR)}


@app.post("/process", response_model=RunResponse)
def start_process(req: ProcessRequest) -> RunResponse:
    """Launch the catcher-patch processing pipeline for one experiment."""
    if not _experiment_has_channel_layout(req.experiment_name):
        raise HTTPException(
            status_code=409,
            detail=(
                f"Cannot process {req.experiment_name!r}: no channel-layout "
                "metadata has been entered. Add the media/strain layout for "
                "this experiment on the setup page, then trigger processing."
            ),
        )
    argv = [
        sys.executable,
        "-m",
        PROCESS_MODULE,
        req.experiment_name,
        "--raw_dir", RAW_TIFS_DIR,
        "--tif_dir", PROCESSED_TIFS_DIR,
        "--jpg_dir", PROCESSED_JPGS_DIR,
        "--num_workers", str(req.num_workers),
        "--version_description", req.version_description,
    ]
    # Only pass range flags that were provided; omitting them processes the
    # whole experiment (run_process_experiment's slices default to "all").
    for name, val in (
        ("--t_start", req.t_start), ("--t_end", req.t_end),
        ("--p_start", req.p_start), ("--p_end", req.p_end),
        ("--z_start", req.z_start), ("--z_end", req.z_end),
        ("--im_start", req.im_start), ("--im_end", req.im_end),
    ):
        if val is not None:
            argv += [name, str(val)]

    rec = run_registry.launch(
        "process",
        argv,
        meta={"experiment_name": req.experiment_name, "params": req.model_dump()},
    )
    return RunResponse(
        run_id=rec["run_id"], kind=rec["kind"], status=rec["status"],
        experiment_name=req.experiment_name,
    )


@app.post("/cv", response_model=RunResponse)
def start_cv(req: CVRequest) -> RunResponse:
    """Launch the CV inference pipeline for a set of catcher ids."""
    # Resolve catcher ids server-side when the caller didn't specify them: run
    # every catcher from the experiment's latest processing version.
    test_list = req.test_list
    if not test_list:
        test_list = _all_catcher_ids(req.experiment_name)
        if not test_list:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"No processed catchers found for {req.experiment_name!r}. "
                    "Run processing for this experiment before CV."
                ),
            )
    exp_out = CV_RESULTS_DIR / req.experiment_name
    argv = [
        sys.executable,
        "-m",
        CV_MODULE,
        "--experiment_name", req.experiment_name,
        "--test_list", json.dumps(test_list),
        "--img_dir", str(exp_out / "_jpgs"),
        "--out_dir", str(exp_out),
        "--mod_dir", str(exp_out / "death_mode"),
        "--seg_dir", str(exp_out / "segmentations"),
        "--resfile", str(exp_out / "result.csv"),
        "--cv_model_version", str(req.cv_model_version),
        "--mode_of_death_model_version", str(req.mode_of_death_model_version),
        "--segmentation_model_version", str(req.segmentation_model_version),
    ]
    for name, val in (
        ("--cnt_weight", req.cnt_weight), ("--dw0_weight", req.dw0_weight),
        ("--dw1_weight", req.dw1_weight), ("--mod_weight", req.mod_weight),
        ("--seg_weight", req.seg_weight),
    ):
        if val:
            argv += [name, val]
    if req.demo:
        argv.append("--demo")

    rec = run_registry.launch(
        "cv",
        argv,
        meta={"experiment_name": req.experiment_name, "params": req.model_dump()},
    )
    return RunResponse(
        run_id=rec["run_id"], kind=rec["kind"], status=rec["status"],
        experiment_name=req.experiment_name,
    )


@app.post("/image_statistics", response_model=RunResponse)
def start_image_statistics(req: ImageStatsRequest) -> RunResponse:
    """Launch the per-catcher time-lapse image-statistics pipeline.

    Runs after CV: it reads each catcher's processed stack + CV segmentation mask
    and computes per-timepoint intensity/size/foci statistics, writing a single
    parquet to the image-statistics directory (``data/image_statistics`` by
    default). Runs locally with dask's threaded scheduler (``--no_cluster``).
    """
    # Needs catchers produced by processing; segmentations come from CV. Give a
    # clear error up front if the experiment hasn't been processed at all.
    if not _all_catcher_ids(req.experiment_name):
        raise HTTPException(
            status_code=409,
            detail=(
                f"No processed catchers found for {req.experiment_name!r}. "
                "Run processing (and CV, for segmentations) before image statistics."
            ),
        )
    filename = (
        f"{req.experiment_name}.{req.version}.parquet"
        if req.version else f"{req.experiment_name}.parquet"
    )
    parquet_path = str(IMAGE_STATISTICS_DIR / filename)
    checkpoint_dir = str(IMAGE_STATISTICS_DIR / f"{req.experiment_name}_checkpoints")
    argv = [
        sys.executable,
        "-m",
        STATS_MODULE,
        "--experiment_name", req.experiment_name,
        "--no_cluster",
        "--parquet_path", parquet_path,
        "--checkpoint_dir", checkpoint_dir,
        # Only catchers that have a CV segmentation mask can be measured.
        "--filters", json.dumps({"segmentation__path__isnull": False}),
        "--n_workers", str(req.num_workers),
        "--block_size", str(req.block_size),
        "--n_chunks", str(req.n_chunks),
    ]
    if req.version:
        argv += ["--version", req.version]
    if req.demo:
        argv += ["--limit", str(req.demo_limit)]

    rec = run_registry.launch(
        "image_statistics",
        argv,
        meta={"experiment_name": req.experiment_name, "params": req.model_dump()},
    )
    return RunResponse(
        run_id=rec["run_id"], kind=rec["kind"], status=rec["status"],
        experiment_name=req.experiment_name,
    )


@app.get("/runs")
def list_runs() -> list[dict[str, Any]]:
    """List all runs (newest first)."""
    return run_registry.list_runs()


@app.get("/runs/{run_id}")
def get_run(run_id: str, log_tail: int = Query(40, ge=0)) -> dict:
    """Status of a single run, including a tail of its log."""
    rec = run_registry.status(run_id, log_tail=log_tail)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return rec


@app.get("/runs/{run_id}/log")
def get_run_log(run_id: str, tail: Optional[int] = Query(None, ge=1)) -> dict:
    """Full log (or the last ``tail`` lines) for a run."""
    log = run_registry.read_log(run_id, tail=tail)
    if log is None:
        raise HTTPException(status_code=404, detail=f"Run {run_id!r} not found")
    return {"run_id": run_id, "log": log}
