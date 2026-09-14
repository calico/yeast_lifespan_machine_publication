# `data/` — local pipeline inputs & outputs

This directory holds the raw images and processing/analysis artifacts for the
local stack. Only the **folder structure** is tracked in git (via `.gitkeep`);
the **contents are git-ignored** (see `.gitignore`) because they are large,
machine-specific, and regenerated.

The whole directory is bind-mounted into the containers at `/usr/src/data`
(see `docker-compose.publication.yml`), and the paths below are the defaults
used by `config.json` and the pipeline entry points / launcher scripts.

| Folder | What goes here | Produced / consumed by |
| --- | --- | --- |
| `raw_tifs/` | **Input** raw per-image TIFFs, in the acquisition layout `{experiment}/data/Pos<NN>/Pos<NN>_Channel-…_c<CHAN>_t<TTT>_z<Z>.tif`. | Read by the process step (`--raw_dir`, config `RAW_IMAGES_DIR`). |
| `processed_tifs/` | Assembled per-catcher **stack TIFs**, under `{experiment}/`. | Written by the process step (`--tif_dir`). |
| `processed_jpgs/` | Per-catcher **JPGs**, under `{experiment}/`. These are the CV step's input. | Written by the process step (`--jpg_dir`); read by the CV step (`--img_dir`). |
| `cv_results/` | CV pipeline outputs: predictions, `result.csv`, `death_mode/`, `segmentations/`, under `{experiment}/`. | Written by the CV step (`--out_dir`/`--mod_dir`/`--seg_dir`/`--resfile`). |
| `runs/` | One subdir per pipeline-API run: `meta.json`, `run.log`, `exit_code`. | Written/read by the Pipeline API run registry (`apis/services/run_registry.py`). |
| `processed_data/` | Results root (`PROCESSOR_PIPELINE_RESULTS_DIR`): experiment-monitor logs (`{experiment}/monitor.log`), the default CV `result.csv` location, fluorescence parquet, and the `metadata_reports/` + `lifespan_records/` report dirs. | Experiment monitor, CV register step (fallback path), fluorescence loader, and the `utils/{metadata,lifespan}_records` CLIs. |
| `fluorescent_data/` | Per-experiment processed fluorescent-measurement parquet files (`FLUORESCENT_DATA_DIR`), laid out as `{experiment}/{experiment}.parquet`. This is the **default** location the fluorescent-dataset loader and heatmap tools read from; the legacy `processed_data/` path is checked as a fallback. | Written/consumed by the fluorescence loader (`analysis/analysis_utils/load_fluorescent_dataset.py`) and the `plot_heatmaps` module. |

## Notes
- You normally don't create these by hand — `run_publication.sh` runs
  `mkdir -p` for all of them on startup.
- To supply your own raw data, drop it under `raw_tifs/{experiment}/data/…`
  matching the layout above (or point `--raw_dir` elsewhere).
- Nothing here is required to be present for the repo to build; the folders are
  populated at run time.
