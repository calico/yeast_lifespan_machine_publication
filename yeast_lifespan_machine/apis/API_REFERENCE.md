# YLM API Reference

Four FastAPI backends, launched via `python -m yeast_lifespan_machine.apis.main --app <name>`.
Ports are configured in `config.json` under `API_PORTS`.

## Authentication

The public/local release runs without authentication — all endpoints are
unauthenticated. All APIs allow any CORS origin.

---

## Experiment API (port 8009)

Experiment creation, configuration, metadata entry, and microfluidic interventions.

| Method | Path | Auth | Description |
|--------|------|:----:|-------------|
| GET | `/` | | API root |
| GET | `/health` | | Health check |
| GET | `/scopes` | | List microscope scopes |
| GET | `/scopes/{scope}/channels` | | Imaging channels for a scope |
| POST | `/experiments/standard` |  | Create a standard lifespan experiment |
| GET | `/experiments` | | List experiments (filter: scope, search, limit, offset) |
| GET | `/experiments/{name}` | | Experiment details |
| DELETE | `/experiments/{name}?confirm=true` |  | Delete an experiment |
| GET | `/experiments/{name}/schedule` | | Imaging schedule heatmaps |
| GET | `/experiments/{name}/microfluidics` | | Valve states and regulator config |
| GET | `/experiments/{name}/interventions` | | Scheduled interventions |
| POST | `/experiments/{name}/interventions/valve` |  | Schedule a valve change |
| POST | `/experiments/{name}/interventions/pressure` |  | Schedule a pressure change |
| DELETE | `/experiments/{name}/interventions/{id}` |  | Delete an intervention |
| GET | `/experiments/{name}/metadata` | | Channel metadata (strain, media, culture) |
| POST | `/experiments/{name}/metadata` |  | Enter metadata (auto-detects switching vs standard) |
| GET | `/experiments/{name}/chip-design` | | Chip design from device notes |
| PUT | `/experiments/{name}/chip-design` |  | Set chip design |
| GET | `/recipes` | | List all media recipes |

---

## Pipeline API (port 8012)

Launch and monitor the local processing pipelines (catcher-patch `process` and
CV inference). Runs execute as tracked subprocesses; see `pipeline_api.py`.

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/process` | Launch the catcher-patch pipeline (body: `experiment_name`, `t_start/t_end/p_start/p_end`, ...) |
| POST | `/cv` | Launch the CV inference pipeline (body: `experiment_name`, `test_list` catcher ids, model versions) |
| GET | `/runs` | List all runs (newest first) |
| GET | `/runs/{run_id}` | Status of a run (+ log tail) |
| GET | `/runs/{run_id}/log` | Full run log (optional `?tail=N`) |

Each `POST` returns a `run_id`; run status transitions `running` →
`succeeded`/`failed` and is persisted under `data/runs/`.

The experiment creation endpoint accepts `fluorescence_mf_channels` as a dict mapping fluorescence channel names to lists of MF channels, e.g. `{"GFP": [1,2,3], "mCherry": [1,2]}`. Omit a channel or leave it out to image all MF channels for that fluorescence channel.

---

## Analysis API (port 8006)

Lifespan data queries and survival curve computation.

| Method | Path | Auth | Description |
|--------|------|:----:|-------------|
| GET | `/` | | API root |
| GET | `/health` | | Health check |
| GET | `/api/experiments` | | List experiments (filter: processed, qc_performed) |
| GET | `/api/experiments/samples` | | Channels/versions for multiple experiments |
| GET | `/api/experiments/{name}/samples` | | Channels/versions for one experiment |
| GET | `/api/search` | | Search strains, genotypes, genes, media recipes |
| POST | `/api/lifespan/data` | | Raw lifespan observations for selected channels |
| POST | `/api/lifespan/curves` | | KM or hazard curves for selected channels |
| GET | `/api/lifespan/cache` | | Cache stats |
| DELETE | `/api/lifespan/cache` | | Clear caches |

---

## Viewer API (port 8007)

Image serving for catcher viewer and experiment summary dashboards.

### Viewer (`/api/viewer`)

| Method | Path | Auth | Description |
|--------|------|:----:|-------------|
| GET | `/api/viewer/catcher/{id}/metadata` | | Catcher descriptive metadata |
| GET | `/api/viewer/catcher/{id}/info` | | Image stack shape and channel names |
| GET | `/api/viewer/catcher/{id}/frame?t=&z=&c=` | | Single frame as JPEG (optional: brightness, segmentation) |
| GET | `/api/viewer/catcher/{id}/predictions` | | Lifespan predictions for a catcher |
| GET | `/api/viewer/cache` | | Image cache stats |
| DELETE | `/api/viewer/cache` | | Clear image caches |

### Summary (`/api/summary`)

| Method | Path | Auth | Description |
|--------|------|:----:|-------------|
| GET | `/api/summary/experiments` | | List experiments with status flags |
| GET | `/api/summary/{name}/channels` | | Channel names and grid dimensions |
| GET | `/api/summary/{name}/grid?c=&z=` | | Acquisition grid as PNG |
| GET | `/api/summary/{name}/frame?p=&t=&z=&c=` | | Raw image frame as JPEG |
| GET | `/api/summary/{name}/messages` | | Status messages |
| GET | `/api/summary/{name}/predictions?p=&t=&z=&version=` | | Predicted ages for overlay |
| GET | `/api/summary/{name}/catchers?p=&t=&version=` | | Catcher IDs and coordinates |
| GET | `/api/summary/{name}/versions` | | Processor version IDs |
| GET | `/api/summary/{name}/metadata` | | Channel metadata (strain, media, culture) |
| POST | `/api/summary/{name}/stop` | | Stop monitoring |

---

## Running

```bash
# Single app
python -m yeast_lifespan_machine.apis.main --app main --port 8006

# Full stack (database + all APIs + dashboard + frontend), via Docker
./run_publication.sh
```

Environment variables:
- `YLM_ENVIRONMENT` — database environment (default: `dev`)
