# Unified Data Access for Yeast Lifespan Machine

## Why Zarr?

- **Chunked & cloud-native** — only the slices you need are read, whether from local disk or GCS, making it fast to access a single timepoint from a multi-TB experiment
- **Multi-resolution pyramids** — store full-resolution and downsampled views side by side, enabling both detailed analysis and whole-experiment browsing
- **Shared standard across Calico** — other Calico projects already use OME-Zarr, so adopting it aligns our imaging data with the broader infrastructure

## 7D Zarr Array Structure

Each experiment is stored as a 7-dimensional OME-Zarr array:

```
(M, P, T, Z, C, Y, X)
 |  |  |  |  |  |  └─ X pixels (2048)
 |  |  |  |  |  └──── Y pixels (2048)
 |  |  |  |  └─────── Channel (BF, GFP, ...)
 |  |  |  └────────── Z-slice
 |  |  └───────────── Timepoint
 |  └──────────────── Position within channel (1-9)
 └─────────────────── Microfluidics channel
```

## Multi-Resolution Pyramid

| Level | Factor | Chunk Shape | Optimised For |
|-------|--------|-------------|---------------|
| 0 | 1x | (1, 9, 16, Z, 1, 2048, 2048) | Time-series of single traps |
| 1 | 8x | (24, 1, 1, Z, 1, 256, 256) | Whole-experiment overview |

## One API, Any Location

`open_zarr_group` automatically detects where the data lives and opens it:

```python
from yeast_lifespan_machine.utils.zarr.access import open_zarr_group

# Same function call, same return type — regardless of storage
group = open_zarr_group("/data/experiments/experiment.ome.zarr")
group = open_zarr_group("gs://example-ylm-zarr-bucket/experiment.ome.zarr")
```

```
open_zarr_group(path)
        │
        ├── gs://...  ──▶  GCS (gcsfs)
        │
        ├── exists locally  ──▶  Local disk
        │
        └── not found locally  ──▶  SSH (sshfs)
```

Once opened, the data is accessed the same way no matter where it came from:

```python
arr = group["0"]                        # level 0 (full resolution)
img = arr[0, 3, 42, 0, 0, :, :]        # channel 0, position 3, timepoint 42
timeseries = arr[0, 3, :, :, :, :, :]  # all timepoints for one position
```

## Writing: Same Flexibility

The conversion and watcher pipelines also read TIFFs from any backend via `--raw-dir`:

```bash
# From local disk (default)
python -m yeast_lifespan_machine.utils.zarr.conversion \
    --experiment 20260130_ATP \
    --output experiment.ome.zarr

# From GCS
python -m yeast_lifespan_machine.utils.zarr.conversion \
    --experiment 20260130_ATP \
    --output experiment.ome.zarr \
    --raw-dir gs://example-ylm-zarr-bucket
```

## GCS Bucket Mapping

Configure per-environment buckets to suit your own deployment (the names below
are examples; set your own in `config.json` / the storage config):

| Environment | Bucket |
|-------------|--------|
| Production | `gs://example-ylm-zarr-bucket` |
| Staging | `gs://example-ylm-zarr-bucket-staging` |
| Development | `gs://example-ylm-zarr-bucket-dev` |
