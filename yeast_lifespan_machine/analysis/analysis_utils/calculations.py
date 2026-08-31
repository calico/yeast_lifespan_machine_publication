
import numpy as np


def minutes_per_division(arr_division, arr_minutes, smoothing_window_divisions=1, per_row=False):
    """
    Given a vector of ages in minutes and ages in divisions, calculate the time in
    minutes it takes to complete each integer division. Optionally apply a rolling
    mean smoothing window.

    The division vector may be non-integer and does not need to advance by exactly
    one per step, but must be monotonically increasing. Divisions that are
    skipped entirely (jumps > 1) are handled via linear interpolation.

    Parameters
    ----------
    arr_division : array-like
        Age expressed in divisions (monotonically increasing, may be non-integer).
    arr_minutes : array-like
        Corresponding age expressed in minutes (monotonically increasing,
        same length as arr_division).
    smoothing_window_divisions : int, optional
        Width of the rolling-mean smoothing window in divisions.  1 (default)
        means no smoothing.
    per_row : bool, optional
        If False (default), return one mpd value per integer division spanned.
        If True, return an array the same length as the input where each element
        is the mpd of the integer division interval that row falls in.  Useful
        for adding mpd as a new column on the original DataFrame.

    Returns
    -------
    If per_row is False (default):
        divisions : np.ndarray
            Integer division index for each element of mpd (starting at
            floor(arr_division[0])).
        mpd : np.ndarray
            Minutes required to complete each division.
    If per_row is True:
        mpd_per_row : np.ndarray
            Same length as input arrays.  Each element is the mpd of the integer
            division interval containing that observation.

    Examples
    --------
    Per-division result (compact) using ``groupby.apply``:

    >>> import pandas as pd
    >>> def _mpd(group):
    ...     group = group.sort_values("age_minutes")
    ...     divisions, mpd = minutes_per_division(
    ...         group["age_divisions"].values,
    ...         group["age_minutes"].values,
    ...         smoothing_window_divisions=3,
    ...     )
    ...     return pd.DataFrame({"division": divisions, "minutes_per_division": mpd})
    >>> result_df = (
    ...     df.groupby("lifespan_id")
    ...     .apply(_mpd)
    ...     .reset_index(level=1, drop=True)
    ...     .reset_index()
    ... )

    Per-row result — add mpd directly as a new column on the original DataFrame:

    >>> df = df.sort_values(["lifespan_id", "age_minutes"])
    >>> df["mpd"] = (
    ...     df.groupby("lifespan_id")
    ...     .apply(lambda g: pd.Series(
    ...         minutes_per_division(
    ...             g["age_divisions"].values,
    ...             g["age_minutes"].values,
    ...             smoothing_window_divisions=3,
    ...             per_row=True,
    ...         ),
    ...         index=g.index,
    ...     ))
    ...     .reset_index(level=0, drop=True)
    ... )
    """
    arr_division = np.asarray(arr_division, dtype=float)
    arr_minutes = np.asarray(arr_minutes, dtype=float)

    if arr_division.shape != arr_minutes.shape:
        raise ValueError("arr_division and arr_minutes must have the same length.")

    # Integer division boundaries present in the data range
    d_min = int(np.floor(arr_division[0]))
    d_max = int(np.floor(arr_division[-1]))
    boundaries = np.arange(d_min, d_max + 2, dtype=float)  # inclusive of final boundary
    boundaries = boundaries[
        (boundaries >= arr_division[0]) & (boundaries <= arr_division[-1])
    ]

    # Guard: need at least 2 boundary crossings to compute any division duration
    if len(boundaries) < 2:
        if per_row:
            return np.full(len(arr_division), np.nan)
        return np.empty(0, dtype=int), np.empty(0)

    # Interpolate the minute at which each integer boundary was crossed
    times_at_boundaries = np.interp(boundaries, arr_division, arr_minutes)

    # Each element = time to complete one integer division
    mpd = np.diff(times_at_boundaries)
    divisions = boundaries[:-1].astype(int)

    # Optional rolling-mean smoothing
    if smoothing_window_divisions > 1:
        window = int(smoothing_window_divisions)
        kernel = np.ones(window) / window
        mpd = np.convolve(mpd, kernel, mode="same")

    if per_row:
        # Map each input row to the mpd of its containing integer division interval
        row_div = np.floor(arr_division).astype(int)
        row_div = np.clip(row_div, divisions[0], divisions[-1])
        indices = np.searchsorted(divisions, row_div, side="right") - 1
        indices = np.clip(indices, 0, len(mpd) - 1)
        return mpd[indices]

    return divisions, mpd


def find_first_threshold_crossing(arr, threshold, direction="above"):
    """
    Return the index of the first element in `arr` that crosses `threshold`.

    Parameters
    ----------
    arr : array-like
        1-D array of values.
    threshold : float
        The threshold value.
    direction : {'above', 'below'}
        'above' (default): return the first index where arr >= threshold.
        'below': return the first index where arr <= threshold.

    Returns
    -------
    int or None
        Index of the first crossing, or None if no crossing is found.
    """
    arr = np.asarray(arr)
    if direction == "above":
        indices = np.where(arr >= threshold)[0]
    elif direction == "below":
        indices = np.where(arr <= threshold)[0]
    else:
        raise ValueError("direction must be 'above' or 'below'")
    return int(indices[0]) if len(indices) > 0 else None


def compute_sep_threshold(arr_mpd, multiplier=1.5, exclude_first=3, exclude_last=3):
    """
    Compute a dynamic SEP threshold for a single cell as a multiple of the
    cell's "baseline" median minutes-per-division.

    The baseline is estimated by excluding the first few divisions (which are
    often artificially slow) and the last few divisions (which slow down as the
    cell approaches senescence).  The **median** is used rather than the mean
    so that occasional outlier divisions do not inflate the threshold.

    ``arr_mpd`` should contain **one value per division** (not one per
    DataFrame row).  The caller is responsible for deduplicating the per-row
    mpd column to per-division values before calling this function.

    Parameters
    ----------
    arr_mpd : array-like
        Minutes-per-division values for one cell, one element per integer
        division, ordered by time.
    multiplier : float, optional
        Factor applied to the baseline median.  Default 1.5 (150%).
    exclude_first : int, optional
        Number of divisions to drop from the start.  Default 3.
    exclude_last : int, optional
        Number of divisions to drop from the end.  Default 3.

    Returns
    -------
    float or None
        The threshold value, or None if there are not enough divisions to
        estimate a baseline (i.e. the trimmed window is empty).
    """
    arr_mpd = np.asarray(arr_mpd, dtype=float)
    trimmed = arr_mpd[exclude_first : len(arr_mpd) - exclude_last if exclude_last > 0 else None]
    if len(trimmed) == 0:
        return None
    return multiplier * np.nanmedian(trimmed)


def detect_sep_onset_index(
    arr_mpd,
    threshold=None,
    multiplier=1.5,
    exclude_first=3,
    exclude_last=3,
    min_consecutive=3,
):
    """
    Detect the Senescence Entry Point (SEP) onset — the first division where
    ``minutes_per_division`` exceeds a threshold for at least ``min_consecutive``
    consecutive divisions, indicating an irreversible slowdown rather than a
    transient blip.

    ``arr_mpd`` should contain **one value per integer division** (not one per
    DataFrame row).  The caller is responsible for deduplicating the per-row
    mpd column to per-division values before calling this function.  See
    :func:`annotate_sep_event` for the recommended entry point.

    The threshold is dynamic by default: ``multiplier * median(arr_mpd)``
    computed over the central divisions of the cell's life (trimming
    ``exclude_first`` divisions from the start and ``exclude_last`` from the
    end).  Using the **median** makes the baseline robust to occasional outlier
    divisions.  The search for the SEP onset also starts only after
    ``exclude_first`` divisions, so early slow divisions cannot trigger a
    false positive.

    Parameters
    ----------
    arr_mpd : array-like
        Minutes-per-division values for one cell, one element per integer
        division, ordered by time.
    threshold : float or None, optional
        If provided, use this fixed threshold instead of computing a dynamic one.
    multiplier : float, optional
        Multiplier applied to the baseline median for the dynamic threshold.
        Default 1.5 (i.e. 150% of the baseline median).
    exclude_first : int, optional
        Number of divisions to exclude from the baseline calculation *and*
        from the search window (the SEP cannot be called before this
        division).  Default 3.
    exclude_last : int, optional
        Number of divisions to exclude from the end when computing the
        baseline.  Default 3.
    min_consecutive : int, optional
        Number of consecutive divisions that must exceed the threshold before
        the onset is declared.  Default 3 (requires a sustained slowdown,
        not a single outlier division).

    Returns
    -------
    int or None
        Index into ``arr_mpd`` of the SEP onset (first division of the
        consecutive run), or None if not detected.
    """
    arr_mpd = np.asarray(arr_mpd, dtype=float)
    if threshold is None:
        threshold = compute_sep_threshold(
            arr_mpd,
            multiplier=multiplier,
            exclude_first=exclude_first,
            exclude_last=exclude_last,
        )
    if threshold is None:
        return None

    # Only search after the excluded early divisions
    search_arr = arr_mpd[exclude_first:]
    elevated = search_arr >= threshold
    for i in range(len(elevated) - min_consecutive + 1):
        if elevated[i : i + min_consecutive].all():
            return exclude_first + i  # translate back to original index
    return None


def _check_required_columns(dataset, required_cols, fn_name):
    """
    Raise a descriptive ValueError if any columns in `required_cols` are absent
    from `dataset`.
    """
    missing = [c for c in required_cols if c not in dataset.columns]
    if missing:
        raise ValueError(
            f"{fn_name}() is missing required column(s): {missing}.\n"
            f"Available columns: {sorted(dataset.columns.tolist())}\n"
            f"Hint: make sure you have called add_age_at_frames() before "
            f"calling {fn_name}()."
        )


def annotate_dataframe_with_event(
    dataset,
    event_index_fn,
    value_col,
    groupby_col="id",
    age_minutes_col="age_minutes",
    age_divisions_col="age_divisions",
    fallback_minutes_col="tls_minutes",
    fallback_divisions_col="rls",
    event_prefix="event",
):
    """
    Annotate a DataFrame with the timing of a per-cell event.

    For each group identified by `groupby_col`, `event_index_fn` is called with
    the values of `value_col` (sorted by `age_minutes_col`) and should return
    the integer position within that sorted group at which the event occurs, or
    None if the event is not detected.

    Three new columns are added (all constant within each cell's rows):

    * ``{event_prefix}_detected`` — ``True`` if the event was found, ``False`` otherwise.
    * ``{event_prefix}_age_minutes`` — age in minutes when the event occurred.  If not
      detected, falls back to the value in `fallback_minutes_col` (default ``tls_minutes``).
    * ``{event_prefix}_age_divisions`` — age in divisions when the event occurred.  If not
      detected, falls back to the value in `fallback_divisions_col` (default ``rls``).

    Parameters
    ----------
    dataset : pd.DataFrame
    event_index_fn : callable
        ``fn(arr) -> int | None``  Takes a 1-D numpy array of `value_col` values
        and returns the index of the event, or None.
    value_col : str
        Column passed to `event_index_fn`.
    groupby_col : str
        Column used to identify individual cells / lifespans.  Default ``'id'``.
    age_minutes_col : str
        Column holding age in minutes.  Default ``'age_minutes'``.
    age_divisions_col : str
        Column holding age in divisions.  Default ``'age_divisions'``.
    fallback_minutes_col : str, optional
        Column used as the ``{event_prefix}_age_minutes`` value when the event is
        not detected.  Default ``'tls_minutes'``.
    fallback_divisions_col : str, optional
        Column used as the ``{event_prefix}_age_divisions`` value when the event is
        not detected.  Default ``'rls'``.
    event_prefix : str
        Prefix for the three new columns.  Default ``'event'``.

    Returns
    -------
    pd.DataFrame
        Copy of `dataset` with three new columns added.

    Examples
    --------
    Detect the first frame where a fluorescent signal rises above 200:

    >>> from yeast_lifespan_machine.analysis.analysis_utils.calculations import (
    ...     annotate_dataframe_with_event, find_first_threshold_crossing,
    ... )
    >>> ds = annotate_dataframe_with_event(
    ...     ds,
    ...     event_index_fn=lambda arr: find_first_threshold_crossing(arr, 200),
    ...     value_col="GFP_mean",
    ...     event_prefix="gfp_spike",
    ... )

    For SEP detection, use :func:`annotate_sep_event` instead — it handles
    deduplication from per-row to per-division values automatically.
    """
    import pandas as pd

    required = [groupby_col, age_minutes_col, age_divisions_col,
                fallback_minutes_col, fallback_divisions_col, value_col]
    _check_required_columns(dataset, required, "annotate_dataframe_with_event")

    dataset = dataset.copy()
    event_detected = {}
    event_minutes = {}
    event_divisions = {}

    # Build a per-cell lookup for the fallback values (take the max, which is
    # the same for every row in a group for tls_minutes / rls)
    fallback_minutes = dataset.groupby(groupby_col)[fallback_minutes_col].max().to_dict()
    fallback_divisions = dataset.groupby(groupby_col)[fallback_divisions_col].max().to_dict()

    for group_id, group in dataset.sort_values([groupby_col, age_minutes_col]).groupby(groupby_col):
        arr = group[value_col].values
        idx = event_index_fn(arr)
        if idx is not None:
            event_detected[group_id] = True
            event_minutes[group_id] = group[age_minutes_col].iloc[idx]
            event_divisions[group_id] = group[age_divisions_col].iloc[idx]
        else:
            event_detected[group_id] = False
            event_minutes[group_id] = fallback_minutes[group_id]
            event_divisions[group_id] = fallback_divisions[group_id]

    dataset[f"{event_prefix}_detected"] = dataset[groupby_col].map(event_detected)
    dataset[f"{event_prefix}_age_minutes"] = dataset[groupby_col].map(event_minutes)
    dataset[f"{event_prefix}_age_divisions"] = dataset[groupby_col].map(event_divisions)
    return dataset


def annotate_sep_event(
    dataset,
    threshold=None,
    multiplier=1.5,
    exclude_first=3,
    exclude_last=3,
    min_consecutive=3,
    groupby_col="id",
    age_minutes_col="age_minutes",
    age_divisions_col="age_divisions",
    fallback_minutes_col="tls_minutes",
    fallback_divisions_col="rls",
):
    """
    Annotate a DataFrame with SEP (Senescence Entry Point) event timing.

    Adds three columns — ``sep_detected``, ``sep_age_minutes``, and
    ``sep_age_divisions`` — all constant within each cell's rows.

    * ``sep_detected`` — ``True`` if the SEP was detected for that cell.
    * ``sep_age_minutes`` — minutes at SEP onset.  If not detected, equals
      ``tls_minutes`` (the cell's total lifespan in minutes).
    * ``sep_age_divisions`` — divisions at SEP onset.  If not detected, equals
      ``rls`` (the cell's replicative lifespan in divisions).

    The input DataFrame typically has many rows per division (one per frame,
    roughly every 15 minutes, while a division takes 100-130 minutes).  This
    function **deduplicates** the ``minutes_per_division`` column to one value
    per integer division before running the detector, so ``exclude_first``,
    ``exclude_last``, and ``min_consecutive`` all operate in units of
    **divisions**, not rows.

    By default the threshold is computed dynamically per cell as
    ``multiplier * median(mpd)`` where the median is taken over the central
    divisions of each cell's lifespan (trimming ``exclude_first`` from the
    start and ``exclude_last`` from the end).

    Required columns
    ----------------
    The following columns must be present in `dataset`:

    * ``id`` — unique cell / lifespan identifier
    * ``age_minutes`` — cell age in minutes per row
    * ``age_divisions`` — cell age in divisions per row
    * ``minutes_per_division`` — produced by calling ``add_age_at_frames()``
    * ``tls_minutes`` — total lifespan in minutes (produced by ``add_age_at_frames()``)
    * ``rls`` — replicative lifespan in divisions (produced by ``add_age_at_frames()``)

    If any of these are missing a descriptive error is raised telling you which
    columns are absent and suggesting ``add_age_at_frames()`` as the fix.

    Parameters
    ----------
    dataset : pd.DataFrame
        Must contain columns ``id``, ``age_minutes``, ``age_divisions``,
        ``minutes_per_division``, ``tls_minutes``, and ``rls``.
    threshold : float or None, optional
        Fixed threshold to use for all cells.  If None (default), uses a
        dynamic per-cell threshold.
    multiplier : float, optional
        Fraction above baseline median that defines the SEP.  Default 1.5.
    exclude_first : int, optional
        Number of divisions excluded from the baseline and from the search
        window at the start (SEP cannot be called before this division).
        Default 3.
    exclude_last : int, optional
        Number of divisions excluded from the baseline median at the end.
        Default 3.
    min_consecutive : int, optional
        Number of consecutive *divisions* that must exceed the threshold
        before the SEP is declared.  Default 3.
    groupby_col : str
        Column used to identify individual cells / lifespans.  Default ``'id'``.
    age_minutes_col : str
        Column holding age in minutes.  Default ``'age_minutes'``.
    age_divisions_col : str
        Column holding age in divisions.  Default ``'age_divisions'``.
    fallback_minutes_col : str
        Column used as ``sep_age_minutes`` when the SEP is not detected.
        Default ``'tls_minutes'``.
    fallback_divisions_col : str
        Column used as ``sep_age_divisions`` when the SEP is not detected.
        Default ``'rls'``.

    Returns
    -------
    pd.DataFrame
        Copy of ``dataset`` with ``sep_detected``, ``sep_age_minutes``, and
        ``sep_age_divisions`` columns added.
    """
    import pandas as pd

    required = [
        groupby_col, age_minutes_col, age_divisions_col,
        fallback_minutes_col, fallback_divisions_col, "minutes_per_division",
    ]
    _check_required_columns(dataset, required, "annotate_sep_event")

    dataset = dataset.copy()
    event_detected = {}
    event_minutes = {}
    event_divisions = {}

    fallback_minutes = dataset.groupby(groupby_col)[fallback_minutes_col].max().to_dict()
    fallback_divisions = dataset.groupby(groupby_col)[fallback_divisions_col].max().to_dict()

    for cell_id, group in dataset.sort_values(
        [groupby_col, age_minutes_col]
    ).groupby(groupby_col):
        # Deduplicate to one mpd value per integer division so that
        # exclude_first / exclude_last / min_consecutive operate in
        # division-space rather than row-space.
        div_floor = np.floor(group[age_divisions_col].values).astype(int)
        _, unique_idx = np.unique(div_floor, return_index=True)
        unique_idx = np.sort(unique_idx)  # preserve temporal order
        per_div_mpd = group["minutes_per_division"].values[unique_idx]

        onset_div_idx = detect_sep_onset_index(
            per_div_mpd,
            threshold=threshold,
            multiplier=multiplier,
            exclude_first=exclude_first,
            exclude_last=exclude_last,
            min_consecutive=min_consecutive,
        )

        if onset_div_idx is not None:
            # Map division-space index back to the corresponding row
            row_idx = unique_idx[onset_div_idx]
            event_detected[cell_id] = True
            event_minutes[cell_id] = group[age_minutes_col].iloc[row_idx]
            event_divisions[cell_id] = group[age_divisions_col].iloc[row_idx]
        else:
            event_detected[cell_id] = False
            event_minutes[cell_id] = fallback_minutes[cell_id]
            event_divisions[cell_id] = fallback_divisions[cell_id]

    dataset["sep_detected"] = dataset[groupby_col].map(event_detected)
    dataset["sep_age_minutes"] = dataset[groupby_col].map(event_minutes)
    dataset["sep_age_divisions"] = dataset[groupby_col].map(event_divisions)
    return dataset



