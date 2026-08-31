# CV model weights

The CV inference pipeline loads its model weights (`*.pth`) at runtime. They are
**not** stored in git or baked into the Docker image (they are hundreds of MB).
Instead they live under **`data/cv_weights/`** — part of the host-mounted
`./data:/usr/src/data` volume — so the pipeline-api container reads them through
the mount with no image rebuild.

## Getting the weights

Download them from the Zenodo archival record into `data/cv_weights/`:

```bash
python bin/fetch_artifacts.py
```

This reads `weights_manifest.json` (in this directory), downloads any missing or
checksum-mismatched file, and verifies each SHA-256. `run_publication.sh` and
`bin/run_demo_pipeline.sh` call it automatically. The Zenodo record id is read
from the manifest (`zenodo_record`) or the `YLM_ZENODO_RECORD` env var.

## Filenames and overrides

`run_cv_pipeline.py` looks for these filenames in `data/cv_weights/` by default.
Override the directory with `YLM_CV_WEIGHTS_DIR`, or an individual file with the
corresponding `--<key>_weight` CLI argument.

| Model (`--*_weight`)   | Default filename |
| ---------------------- | ---------------- |
| count (`--cnt_weight`) | `cnt.pth`        |
| dw0   (`--dw0_weight`) | `dw0.pth`        |
| dw1   (`--dw1_weight`) | `dw1.pth`        |
| seg   (`--seg_weight`) | `seg.pth`        |
| mod   (`--mod_weight`) | `mod.pth`        |

If a weight file is missing, `run_cv_pipeline.py` raises a clear error naming the
file and the fetch command.
