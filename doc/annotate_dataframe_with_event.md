# Custom Event Detectors with `annotate_dataframe_with_event`

`annotate_dataframe_with_event` is a general-purpose helper for annotating a
per-cell DataFrame with the timing of any discrete event. It handles all the
grouping, index-to-age mapping, and column creation — you only need to write a
function that accepts a 1-D array of per-row values and returns the **index**
at which the event occurs (or `None` if it isn't detected).

> **SEP detection:** For the Senescence Entry Point, use `annotate_sep_event()`
> instead. It automatically deduplicates the per-row `minutes_per_division`
> column to one value per integer division before running the detector, so
> parameters like `exclude_first`, `exclude_last`, and `min_consecutive`
> operate in units of **divisions**, not rows.

## Function signature

```python
annotate_dataframe_with_event(
    dataset,
    event_index_fn,              # callable: arr -> int | None
    value_col,                   # column fed to event_index_fn
    groupby_col="id",
    age_minutes_col="age_minutes",
    age_divisions_col="age_divisions",
    fallback_minutes_col="tls_minutes",   # used when event not detected
    fallback_divisions_col="rls",         # used when event not detected
    event_prefix="event",
)
```

Three new columns are added to a copy of `dataset` (all constant within each
cell's rows):

| column | meaning |
|---|---|
| `{event_prefix}_detected` | `True` if the event was detected for that cell, `False` otherwise |
| `{event_prefix}_age_minutes` | cell age in minutes at event onset; equals `tls_minutes` when not detected |
| `{event_prefix}_age_divisions` | cell age in divisions at event onset; equals `rls` when not detected |

Using the cell's natural endpoint (`tls_minutes` / `rls`) as the fallback for
undetected events means you can use these columns directly in survival or
regression analyses without special-casing `NaN`.
## Required columns

The following columns must be present in `dataset` before calling
`annotate_dataframe_with_event` (using default parameter names).  All of them
are produced automatically by `add_age_at_frames()`.

| column | parameter | description |
|---|---|---|
| `id` | `groupby_col` | unique cell / lifespan identifier |
| `age_minutes` | `age_minutes_col` | cell age in minutes per row |
| `age_divisions` | `age_divisions_col` | cell age in divisions per row |
| `tls_minutes` | `fallback_minutes_col` | total lifespan in minutes |
| `rls` | `fallback_divisions_col` | replicative lifespan in divisions |
| _(your value col)_ | `value_col` | the signal you are detecting events in |

If any of these are missing, a descriptive `ValueError` is raised:

```
ValueError: annotate_dataframe_with_event() is missing required column(s): ['rls'].
Available columns: ['id', 'age_minutes', 'age_divisions', 'tls_minutes', ...]
Hint: make sure you have called add_age_at_frames() before calling annotate_dataframe_with_event().
```

For `annotate_sep_event` the same columns are required, plus
`minutes_per_division` and `age_divisions` (both produced by
`add_age_at_frames()`).  `annotate_sep_event` uses `age_divisions` to
deduplicate the per-row mpd values to one value per integer division before
running the detector.

The typical setup pipeline is:

```python
from yeast_lifespan_machine.analysis.analysis_utils import load_fluorescent_dataset

# This calls add_age_at_frames() internally and produces all required columns,
# including sep_detected / sep_age_minutes / sep_age_divisions.
ds = load_fluorescent_dataset.load_dask_processed_fluorescent_dataset(
    experiment_name,
    data_path=...,
    catcher_path=...,
)
```

If you are working with a DataFrame that was not produced by `load_dask_processed_fluorescent_dataset`,
call `add_age_at_frames()` explicitly first:

```python
from yeast_lifespan_machine.analysis.analysis_utils.load_fluorescent_dataset import add_age_at_frames

dataset = add_age_at_frames(experiment_name, raw_lifespans_df)
```
---

## Writing a custom detector

A detector is just a plain Python function:

```python
def my_detector(arr: np.ndarray) -> int | None:
    ...
    return idx   # or None if not found
```

`arr` is a 1-D NumPy array of `value_col` values for **one cell**, already
sorted by `age_minutes`.  Return the **integer position** within `arr` at which
the event occurs.

### Example: fluorescence elevation

Detect the first timepoint where a fluorescent signal rises to ≥ 120 % of the
baseline established by the **first 5 measurements**, and **stays elevated for
at least 2 consecutive frames**.

```python
import numpy as np
from yeast_lifespan_machine.analysis.analysis_utils.calculations import (
    annotate_dataframe_with_event,
)


def detect_fluorescence_elevation(
    arr,
    n_baseline=5,
    multiplier=1.2,
    min_consecutive=2,
):
    """
    Return the index of the first frame where fluorescence is >= multiplier *
    mean(first n_baseline frames) for at least min_consecutive frames in a row.

    Parameters
    ----------
    arr : np.ndarray
        Fluorescence values for one cell, sorted by age_minutes.
    n_baseline : int
        Number of initial measurements used to compute the baseline mean.
    multiplier : float
        Fraction of the baseline mean that defines "elevated".  1.2 = 120 %.
    min_consecutive : int
        Minimum number of consecutive elevated frames required.

    Returns
    -------
    int or None
    """
    arr = np.asarray(arr, dtype=float)
    if len(arr) < n_baseline + min_consecutive:
        return None

    baseline = np.nanmean(arr[:n_baseline])
    threshold = multiplier * baseline
    elevated = arr >= threshold

    # Slide a window of width min_consecutive looking for all-True runs
    for i in range(len(elevated) - min_consecutive + 1):
        if elevated[i : i + min_consecutive].all():
            return i

    return None


# Apply to a loaded dataset
# For cells where the event is not detected:
#   fluo_elevation_detected       = False
#   fluo_elevation_age_minutes    = tls_minutes  (end of lifespan)
#   fluo_elevation_age_divisions  = rls          (end of lifespan)
ds = annotate_dataframe_with_event(
    ds,
    event_index_fn=detect_fluorescence_elevation,
    value_col="GFP_mean",          # column passed to the detector
    event_prefix="fluo_elevation", # new columns: fluo_elevation_detected,
                                   #              fluo_elevation_age_minutes,
                                   #              fluo_elevation_age_divisions
)
```

Filter to only cells where the event was detected:

```python
detected = ds[ds["fluo_elevation_detected"]]
```

---

## Combining multiple events

You can call `annotate_dataframe_with_event` multiple times on the same
DataFrame to annotate several events at once:

```python
from yeast_lifespan_machine.analysis.analysis_utils.calculations import (
    annotate_dataframe_with_event,
    annotate_sep_event,
)

# SEP (division-rate slowdown)
ds = annotate_sep_event(ds)

# Fluorescence elevation
ds = annotate_dataframe_with_event(
    ds,
    event_index_fn=detect_fluorescence_elevation,
    value_col="GFP_mean",
    event_prefix="fluo_elevation",
)
```

Compute the lag between the two events (works for all cells — non-detected
events are pinned to the end of the lifespan, so the lag is interpretable even
when censored):

```python
ds["sep_to_fluo_minutes"] = ds["fluo_elevation_age_minutes"] - ds["sep_age_minutes"]
```

Filter to cells where **both** events were detected:

```python
both = ds[ds["sep_detected"] & ds["fluo_elevation_detected"]]
```

---

## Example: frame-based event

Sometimes you want to know the cell age at a specific experimental frame — for
example, "how old (in minutes and divisions) was each cell when frame 60 was
acquired?"  The `value_col` doesn't have to be a derived quantity; you can use
`frame` directly.

```python
TARGET_FRAME = 60

ds = annotate_dataframe_with_event(
    ds,
    event_index_fn=lambda arr: int(np.where(arr >= TARGET_FRAME)[0][0])
        if (arr >= TARGET_FRAME).any() else None,
    value_col="frame",
    event_prefix=f"frame_{TARGET_FRAME}",
)

# Each cell now has:
#   frame_60_detected        - True if the cell was alive at frame 60
#   frame_60_age_minutes     - age in minutes at frame 60 (or tls_minutes if not reached)
#   frame_60_age_divisions   - age in divisions at frame 60 (or rls if not reached)
ds[
    ["id", f"frame_{TARGET_FRAME}_detected",
     f"frame_{TARGET_FRAME}_age_minutes",
     f"frame_{TARGET_FRAME}_age_divisions"]
].drop_duplicates("id")
```

This pattern is useful for normalising fluorescence measurements or comparing
cell state across a cohort at a fixed experimental timepoint.
