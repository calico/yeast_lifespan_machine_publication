# Yeast Lifespan Machine

This repository contains the software associated with the Yeast Lifespan Machine
project: tools for running experiments, and for processing, storing, and
analyzing *S. cerevisiae* lifespan data.

This is the public release accompanying our publication. It has been stripped of
Calico-internal infrastructure (private packages, cloud project configuration,
and credentials).

## Quick start (Docker)

The fastest way to explore the data and services is the self-contained Docker
stack. It brings up:

| Service        | URL                                      | Description                              |
| -------------- | ---------------------------------------- | ---------------------------------------- |
| Frontend       | http://localhost:8010                    | Static web pages (entry point)           |
| Main API       | http://localhost:8006                    | Experiment config, analysis, viewer      |
| Pipeline API   | http://localhost:8012                    | Launch & monitor process / CV pipelines  |
| Survival API   | http://localhost:8011                    | R-backed survival statistics             |
| Dashboard      | http://localhost:8501                    | Streamlit experiment dashboard           |
| MySQL          | localhost:3306                           | `experiments` database                   |

### Prerequisites

* [Docker](https://docs.docker.com/get-docker/) (a modern version with the Compose plugin)
* The database dump `db.sql.gz` in the repository root (the trimmed version of our experiment
  database)

### Run

```bash
./run_publication.sh
```

The script builds the images, starts MySQL, waits for it to become healthy,
streams `db.sql.gz` into the `experiments` database (this is a large import and
can take a while on first run), then starts the APIs and frontend. When it
finishes it prints the URLs above. Re-running the script is safe: the database
is only imported once (it is skipped if the `experiments` schema already has
tables).

To stop everything:

```bash
docker compose -f docker-compose.publication.yml down
```

To also delete the imported database volume (forces a fresh import next run):

```bash
docker compose -f docker-compose.publication.yml down -v
```

## Run the end-to-end demo

With the Docker stack running (previous section), a single script walks through
the entire workflow — **configuring, acquiring, and processing** a small
experiment — against the mocked `DEMO_YLM` microscope:

```bash
./bin/run_demo_pipeline.sh
```

On first run this creates a local virtual environment at `.venv` (using
[`uv`](https://github.com/astral-sh/uv) if it is installed, otherwise
`python -m venv`) and installs the acquisition dependencies, including a pinned
`napari` for the live image display. Subsequent runs reuse it.

The script performs each step of a real experiment in order:

1. **Configure** — creates an experiment named `YYYYMMDD_DEMO_EXPERIMENT` (owner
   `DEMO_USER`) on the mocked `DEMO_YLM` scope via the experiment-setup API.
2. **Metadata** — enters per-channel strain / genotype / media metadata (Strain
   A / WT / SC). This also records the channel layout that processing requires.
3. **Acquire** — drives the acquisition engine with mocked hardware: sets the
   device origin and second reference, explores the device, then runs the
   timelapse to completion. A live **napari** window opens if a display is
   available (use `--headless` to force the off-screen mocked display).
4. **Process** — triggers the processing pipeline (pipeline API) and waits,
   streaming its logs.
5. **CV process** — triggers the computer-vision pipeline and waits. This step
   runs deep-learning models and is **slow on CPU**.
6. **Results** — prints links to view the processed data:
   * Summary — `http://localhost:8010/summary.html?experiment_name=...`
     (toggle the **Catcher IDs** button to see and click the detected catchers)
   * Catcher viewer — `http://localhost:8010/viewer.html?...&catcher_id=...`
   * Survival — `http://localhost:8010/survival.html`

Because the mocked camera renders synthetic images that contain no yeast, the
pipeline completes but no lifespans are detected — so the experiment will **not**
appear on the survival page. That is expected: the demo exercises the full
software pipeline, not the biology.

### Options

| Flag / env var           | Effect                                                                       |
| ------------------------ | ---------------------------------------------------------------------------- |
| `--headless`             | Force the off-screen mocked display (no napari window).                      |
| `--num-timepoints N`     | Number of timepoints to acquire (default 3, minimum 2).                      |
| `--experiment-name NAME` | Use a specific name instead of `YYYYMMDD_DEMO_EXPERIMENT`.                   |
| `YLM_LOG_LEVEL=LEVEL`    | Acquisition verbosity: `MESSAGES` (headlines), `INFO` (default), `DEBUG`.    |

For example, to watch just the operator headline messages alongside the live
display:

```bash
YLM_LOG_LEVEL=MESSAGES ./bin/run_demo_pipeline.sh
```

Re-running the script reuses the experiment if it already exists (creation and
metadata are skipped); pass a new `--experiment-name` for a fresh run.

## Installing the Python package

Parts of these tools can be installed as a Python package:

```bash
pip install -r requirements/base.txt
pip install -e .
```

This makes the `yeast_lifespan_machine` package (database access, analysis
utilities) importable in your environment.

### Annotation tools

To install the purpose-built annotation tool, see
[the annotation tools README](yeast_lifespan_machine/annotation_tools/README.md).

## Database and access

Experiment results and metadata are stored in a MySQL database (schema managed
by Django; see [database documentation](yeast_lifespan_machine/database/README.md)).

In this public release the services connect to the local MySQL container started
by `run_publication.sh` using a username/password (see
`docker-compose.publication.yml`). The original Calico deployment authenticated
to Cloud SQL via Google IAM; that code has been removed — the local MySQL
connection driven by the `YLM_DB_*` environment variables is the only supported
path.

## Model weights & archived data

The code and its supporting data are archived on Zenodo
(DOI **[10.5281/zenodo.22035419](https://doi.org/10.5281/zenodo.22035419)**),
which holds the source repository, the bundled experiment database
(`db.sql.gz`), and the five computer-vision model-weight files
(`cnt.pth`, `dw0.pth`, `dw1.pth`, `mod.pth`, `seg.pth`).

The model weights are **not** stored in git or baked into the Docker image (they
are hundreds of MB). They live under `data/cv_weights/`, which is bind-mounted
into the pipeline-api container, so they can be updated without rebuilding the
image. `run_publication.sh` and `bin/run_demo_pipeline.sh` fetch them
automatically via:

```bash
python bin/fetch_artifacts.py
```

which downloads any missing file from the Zenodo record and verifies its SHA-256
(see [`processor_cv/resources/weights_manifest.json`](yeast_lifespan_machine/processor_cv/resources/weights_manifest.json)).
The fetch step is **non-blocking** — if the weights are unavailable the rest of
the stack still starts; only the CV processing step needs them.

**Reproducing during peer review:** while the Zenodo record is private, automatic
download is disabled. Obtain the five `.pth` files from the anonymous Zenodo
preview link provided with the submission and place them in `data/cv_weights/`
(and `db.sql.gz` in the repository root) before running the stack. See the
[CV model weights README](yeast_lifespan_machine/processor_cv/resources/README.md)
for details.

## Architecture

* **APIs** (`yeast_lifespan_machine/apis/`) — FastAPI services. The main API
  connects to the database through async SQLAlchemy
  (`database/sqlalchemy/session.py`); the Streamlit dashboard and other
  consumers use the Django ORM (`database/ylm/settings.py`).
* **Frontend** (`frontend/`) — static HTML/JS pages that call the APIs (see
  the table below).
* **Analysis** (`yeast_lifespan_machine/analysis/`) — image processing and
  survival analysis pipelines.
* **Acquisition / hardware control** — microscope and instrument control code.

### Frontend pages

All pages are served by the frontend container at `http://localhost:8010` and
are linked from the landing page (`index.html`). The Monitoring Dashboard is a
separate Streamlit service (`http://localhost:8501`).

| Page                       | Name                     | Description                                                                                                   |
| -------------------------- | ------------------------ | ----------------------------------------------------------------------------------------------------------- |
| `index.html`               | Home                     | Landing page with tiles linking to every tool and a list of API endpoints.                                   |
| `experiment.html`          | Experiment Configuration | Create and manage experiment configurations: imaging schedules, microfluidics interventions, metadata entry. |
| (Streamlit, :8501)         | Monitoring Dashboard     | Real-time monitoring of instrument status, experiment progress, and system health across all YLM scopes.     |
| `acquisition.html`         | Acquisition (Demo)       | Drive a microscope acquisition from the browser (live view, snap, z-stack, autofocus, stage, microfluidics, device exploration, timelapse) on fully-mocked hardware. |
| `experiments.html`         | Experiments              | Browse all experiments with instrument, owner, and acquisition status; trigger processing and monitor jobs.  |
| `summary.html`             | Experiment Summary       | View acquisition grids and channel status, and preview raw images with prediction overlays.                  |
| `viewer.html`              | Catcher Viewer           | Browse catcher images with frame-by-frame navigation, lifespan predictions, and segmentation overlays.       |
| `survival.html`            | Survival Analysis        | Interactive survival curves, lifespan statistics, and comparison tools for aging phenotypes.                 |
| `survival_statistics.html` | Survival Statistics      | Lifespan comparison in a Cox proportional-hazards model.                                                      |

## License

This project is released under the MIT License — see [LICENSE](LICENSE).

