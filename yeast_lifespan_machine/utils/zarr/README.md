# `utils/zarr` — OME-Zarr subsystem

Tools for converting yeast-lifespan-machine experiments into
[OME-Zarr](https://ngff.openmicroscopy.org/) HCS plates, writing them live during
acquisition, deriving ROI plates, and reading them back — from local disk or GCS.

## Modules

| Module | What it does | CLI |
|---|---|---|
| `conversion.py` | TIFF → OME-Zarr HCS plate: `create_hcs_plate`, `convert_tiffs_to_zarr`, store/level helpers. | `python -m yeast_lifespan_machine.utils.zarr.conversion` |
| `watcher.py` | Live-acquisition watcher: incrementally writes completed T-chunks into a pre-created plate. | `python -m yeast_lifespan_machine.utils.zarr.watcher` |
| `watcher_manager.py` | Detects newly started experiments and launches/monitors one `watcher` each (cron-friendly). | `python -m yeast_lifespan_machine.utils.zarr.watcher_manager` |
| `rois.py` | Builds an **ROI-only** plate from `ProcessedCatcher` rows. | `python -m yeast_lifespan_machine.utils.zarr.rois` |
| `describe_rois.py` | Summarizes a plate (rows/cols/wells, fields, array shapes/levels). Text or `--json`. | `python -m yeast_lifespan_machine.utils.zarr.describe_rois` |
| `access.py` | Store opener + the uniform 7-D image reader. | — |

`utils/image_store.py` (outside this package) is the unified TIFF+zarr reader; its
`ZarrImageStore` and the API's `/api/summary/{name}/frame` endpoint build on
`access.open_image_reader`.

## On-disk formats

**OME-Zarr HCS plate** (current) — a group hierarchy `<row>/<col>/<field>/<level>`,
where each field/level array is 5-D `(t, c, z, y, x)`:
- **Full-frame plates** (`conversion`, `watcher`): one field `"0"` = the full FOV.
  Row = µfluidic channel (`A`–`X`), column = position within channel (`1`–`9`).
- **ROI-only plates** (`rois`): fields `0..n-1`, one 256×256 ROI each; no full-frame field.

**Legacy format** (pre-HCS, still readable) — a single multiscale array at
`root[str(level)]` with shape `(M, P_per_M, T, Z, C, Y, X)`.

## Pyramid levels

Each field has two levels:
- **level `0`** = full resolution (2048²). The live watcher **creates it but leaves
  it blank** (all zeros) to save storage.
- **level `1`** = 8× downsample (256²), the **populated** one.

⇒ Readers should use **level 1** for pixels. (The API's zarr fast-path defaults to
level 1 for this reason; level 0 would return blanks on watcher-written plates.)

## Reading

```python
from yeast_lifespan_machine.utils.zarr.access import open_zarr_group, open_image_reader

root = open_zarr_group("gs://bucket/EXP.ome.zarr")          # raw zarr.Group
r = open_image_reader("gs://bucket/EXP.ome.zarr", level=1)  # uniform 7-D reader
frame = r[m, p, t, z, c, :, :]                              # (Y, X)
```

`open_image_reader` presents the same `[m, p, t, z, c, y, x]` interface and
`.shape`/`.dtype` for **both** the legacy and HCS layouts, so callers don't need to
know which is on disk.

## GCS

`gs://` paths use `gcsfs`. Stores are opened with `FsspecStore.from_url` (so
`store.path` is scheme-less — required for correct member listing) and
`use_listings_cache=False` (avoids stale directory listings after writes).

## Typical commands

```bash
# Convert a finished experiment to a full-frame plate
python -m yeast_lifespan_machine.utils.zarr.conversion --experiment EXP --output gs://bucket/EXP.ome.zarr

# Live: manager launches a watcher per new experiment (cron: bin/setup_zarr_watcher_cron.sh)
python -m yeast_lifespan_machine.utils.zarr.watcher_manager --bucket bucket

# Build an ROI-only plate for one processor version (quick test: one ROI/well)
python -m yeast_lifespan_machine.utils.zarr.rois \
    --experiment EXP --processor-version 1276 --first-roi-only \
    --zarr-path gs://bucket/processed_zarrs/EXP.v1276.processed_catchers.zarr

# Inspect any plate
python -m yeast_lifespan_machine.utils.zarr.describe_rois gs://bucket/EXP.ome.zarr --json
```
