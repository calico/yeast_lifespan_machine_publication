# Scripts for running various Yeast Lifespan Machine apps

Launchers and utilities for the YLM tools. Run the shell scripts from the
repository root (e.g. `./bin/run_demo_pipeline.sh ...`).

## Processing & analysis (Linux/macOS)

- **`run_demo_pipeline.sh`** — end-to-end demonstration of the full workflow
  (configure → acquire → process → CV) against the local publication stack.
  This is the easiest way to see the processing and CV pipelines run.
  Usage: `./bin/run_demo_pipeline.sh [--help]`
- **`fetch_artifacts.py`** — download the large binary artifacts (CV model
  weights, and the seed database) from the project's Zenodo record into the
  local `data/` tree. Run once before processing/CV.
  Usage: `python bin/fetch_artifacts.py`

  The catcher-patch processing pipeline (`yeast_lifespan_machine.process`) and
  the CV inference pipeline (`yeast_lifespan_machine.processor_cv`) are launched
  through the **Pipeline API** (`POST /process`, `POST /cv`; see
  `yeast_lifespan_machine/apis/pipeline_api.py`), which resolves catchers and
  I/O directories from the database. You can also invoke either module directly,
  e.g. `python -m yeast_lifespan_machine.process.run_process_experiment --help`.

- **`run_experiment_monitor_launcher.sh`** — intended to run periodically (e.g.
  via cron) on a machine with database access; (re)launches experiment-monitor
  processes as needed.
- **`setup_zarr_watcher_cron.sh`** — installs a cron job that launches a
  `zarr_watcher` process for each new experiment.
  Usage: `./bin/setup_zarr_watcher_cron.sh [BUCKET] [GCP_CREDS_PATH]`

## Acquisition GUI (Linux/macOS)

- **`run.sh`** — Linux/macOS counterpart to the Windows `run.cmd`. It relies on
  the local database (`YLM_DB_PASSWORD`)/`config.json` and can also drive the
  **mocked instrument** via two flags:

  | command | hardware | experiment | database | display |
  |---|---|---|---|---|
  | `./bin/run.sh` | real | chosen from DB | yes | real |
  | `./bin/run.sh --mock_hardware` | mocked | chosen from DB (scope `MOCKED_HARDWARE`) | yes | mocked |
  | `./bin/run.sh --mock_experiment` | real | mocked | yes | real |
  | `./bin/run.sh --mock_hardware --mock_experiment` | mocked | mocked | none | mocked |
  | `./bin/run.sh --mock_hardware --real_display` | mocked | chosen from DB | yes | **real napari** |

  The real-hardware paths (no `--mock_hardware`) only work on the Windows
  instrument, where the hardware drivers are available — use `run.cmd` there.
  For local/off-instrument use, pass `--mock_hardware` (optionally with
  `--mock_experiment` for a fully offline, database-free run).

  The display is mocked independently of the hardware. By default
  `--mock_hardware` also mocks the display (so it runs headless); add
  `--real_display` to keep the real napari viewer while everything else is
  mocked. `--real_display` combines with `--mock_experiment` too (e.g.
  `--mock_hardware --mock_experiment --real_display` for an offline run with the
  real viewer). It needs a windowing session.

## Annotation (macOS)

- **`run_napari_annotator.command`** — installs and runs the napari-based
  annotator used to annotate movies produced by the yeast lifespan machine.


## Acquisition instrument (Windows)

These batch scripts run on the acquisition instrument after installing a copy of
the repository there.

- **`run.cmd`** — launches the acquisition GUI. This is the Windows counterpart
  to `run.sh` and accepts the same flags (`--mock_hardware`, `--mock_experiment`,
  `--real_display`) with the same behavior, so it can also drive the mocked
  instrument off a real instrument. It activates the local `ylm_new` virtualenv
  if present. See the `run.sh` table above for what each flag does.
