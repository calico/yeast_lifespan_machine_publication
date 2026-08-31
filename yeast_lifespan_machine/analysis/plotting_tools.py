import json
import re
import time
import traceback
import warnings

import lifelines

# DON'T IMPORT MATPLOTLIB UNLESS YOU ARE GOING TO USE IT
# import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from django.db.models import F
from lifelines.plotting import add_at_risk_counts
from lifelines.utils import median_survival_times

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.acquisition.position_constants import POSITION_OFFSETS

from . import media_utils

POSITION_OFFSETS_40X = POSITION_OFFSETS[40]


def get_results_as_df(*args, **kwargs):
    """
    Function to get predictions from the database.

    Args and kwargs are used to query the LifespanPrediction table. See [django
    documentation](https://docs.djangoproject.com/en/3.0/ref/models/querysets/)
    and model definitions [yeast_lifespan_machine.database.ylm.models.py](
    https://github.com/calico/yeast_lifespan_machine_publication/blob/main/database/ylm/models.py)
    for syntax help and database schema.

    Briefly, all attributes of the LifespanPrediction class/table are available
    to query. If these attributes are references to another table, its
    attributes are also queryable by using using a double underscore (`__`).
    e.g. `catcher__channel__channel_number=13` will match predictions that have
    an attribute `catcher` with an attribute `channel` with an attribute
    `channel_number`that is set to 13. There are also field lookups provided by
    django that allow queries besides exact matches:
        `__in` allows any match to a value in a python iterable.
        `__gte` allows matches for values greater or equal to a specified value.
    See django documentation for more examples.

    Any kwarg that does not start with `not__` will be passed the django
        `LifespanPrediction.objects.filter` function. These are assumed to be a
        'AND', so only predictions that match all filters will be returned.

        Using kwargs that end in `__in` are useful for allowing 'OR' matches.
        see example query below.

    `django.db.models.Q` objects can be used (provided as a positional argument)
        to build more complicated queries. `Q(score__gte=.50)|Q(score__lt=0)`
        would filter objects for having a score greater than 0.5 or less than 0.

        See django documentation for more details.

    Any kwarg that starts with `not__` will be used to exclude results.
        These will be sequentially passed to the query objects `.exclude` method
        and assumed to be 'OR' - meaning predictions that match any `not__`
        condition will be excluded.

    Example:
        get_results_as_df(
            # Filter on scores greater than .5 (high quality) or -1 (no event)
            Q(score__gte=.50)|Q(score__lt=0),
            # Excluded channel and/or specific catchers that have been marked
            # as "failed":
            catcher__failed=False,
            catcher__channel__failed=False,
            # Get all predictions from catcher from experiment with name:
            catcher__experiment__name='20200311_MmpLifespans',
            # Include catchers with strains with 'MATa' (case insensitive)
            # in their genotype:
            catcher__channel__strain__genotype_string__icontains='MATa',
            # Catchers from channels 8-15
            catcher__channel__channel_number__in=range(8, 15),
            # Exclude catchers from channel 13
            not__catcher__channel__channel_number=13,
            # Exlude catchers with strain name:
            not__catcher__channel__strain__name='SMY8000',

        )

    Expected results:
        All predictions from the `20200311_MmpLifespans` with:
            -a score >5 or <0
            -strains with MATa in their genotype
            -from channels with a channel number  8, 9, 10, 11, 12, 14, or 15.
                13 was excluded.
            -not from strains named 'SMY8000'

    Returns a pandas dataframe with the results.

    TODO: enumerate/describe the columns in this dataframe

    """
    kwargs, to_exclude = parse_kwargs_for_excludes(kwargs)

    ## Filtering on the the cv_model_used__version
    ## is much slower than the cv_model_used__id.
    ## We will swap out these out before running the query.
    v2id = {  # lifespan_model_version to id mapping
        o["version"]: o["id"]
        for o in ylm.db.models.ComputerVisionModel.objects.filter(
            name="lifespan_prediction_model"
        ).values("id", "version")
    }
    for f in (kwargs, to_exclude):
        if "cv_model_used__version" in f:
            version = f.pop("cv_model_used__version")
            f.update(cv_model_used=v2id.get(version, version))
        if "cv_model_used__version__in" in f:
            versions = f.pop("cv_model_used__version__in")
            f.update(cv_model_used__in=[v2id.get(v, v) for v in versions])

    db_results = ylm.db.models.LifespanPrediction.objects.filter(*args, **kwargs)
    for k, v in to_exclude.items():
        db_results = db_results.exclude(**{k: v})
    db_results = db_results.annotate(channel=F("catcher__channel__channel_number"))
    db_results = db_results.annotate(channel_failed=F("catcher__channel__failed"))
    db_results = db_results.annotate(catcher_failed=F("catcher__failed"))
    db_results = db_results.annotate(strain=F("catcher__channel__strain__name"))
    db_results = db_results.annotate(processor_version=F("catcher__processor_version"))
    db_results = db_results.annotate(catcher_name=F("catcher__name"))
    db_results = db_results.annotate(experiment=F("catcher__experiment__name"))
    db_results = db_results.annotate(tls=F("frame_stop") - F("frame_start"))
    db_results = db_results.annotate(culture_id=F("catcher__channel__culture_id"))
    db_results = db_results.annotate(tif_path=F("catcher__processed_tif"))
    db_results = db_results.annotate(position_number=F("catcher__position_number"))
    db_results = db_results.annotate(cv_model_used_version=F("cv_model_used__version"))
    db_results = db_results.annotate(
        mode_of_death_prediction=F("modeofdeathprediction__predicted_class")
    )
    db_results = db_results.annotate(
        mode_of_death_elongated_prob=F("modeofdeathprediction__mode2_probability")
    )
    db_results = db_results.annotate(
        mode_of_death_model_version=F("modeofdeathprediction__cv_model_used__version")
    )
    db_results = db_results.distinct()
    results = pd.DataFrame(list(db_results.values()))
    if results.empty:
        return _create_empty_df()
    results_list = []
    for exp_name, exp_df in results.groupby("experiment"):
        exp_df = exp_df.copy()
        exp = ylm.db.models.ExperimentConfig.objects.get(name=exp_name)
        media_table = media_utils.parse_media_for_experiment(exp_name)
        exp_df = exp_df.merge(
            right=media_table, left_on="channel", right_index=True, how="left"
        )
        # Calculated TLS
        try:
            t_array = exp.get_img_to_time_offset_actual()
            t_offsets = t_array[0, 0, 0, :]
            exp_df["tls"] = (
                t_offsets[[int(i) for i in exp_df.frame_stop]]
                - t_offsets[[int(i) for i in exp_df.frame_start]]
            ) / 60
        except (OSError, ValueError):
            exp_df["tls"] = exp_df["frame_stop"] - exp_df["frame_start"]
        # Calculate catcher coordinates in microns
        try:
            pixel_size = exp.scope.pixel_size
            img_shape_px = [int(d) for d in exp.scope.idp_buffer_shape.split(",")[1:]]
            coords = np.stack(
                exp_df["catcher_name"]
                .apply(
                    lambda catcher_name: get_catcher_position_um(
                        catcher_name, pixel_size, img_shape_px
                    )
                )
                .values
            )
            exp_df["channel_location_x_um"] = coords[:, 0]
            exp_df["channel_location_y_um"] = coords[:, 1]
        except AttributeError:
            exp_df["channel_location_x_um"] = 0
            exp_df["channel_location_y_um"] = 0
        results_list.append(exp_df)
    return pd.concat(results_list)


def _create_empty_df():
    """Create an empty DataFrame with the expected columns"""
    cols = [
        "id",
        "catcher_id",
        "image_used_id",
        "frame_start",
        "frame_stop",
        "bud_cnt",
        "score",
        "event_type",
        "age_at_frame",
        "cv_model_used_id",
        "z",
        "c",
        "channel",
        "channel_failed",
        "catcher_failed",
        "strain",
        "processor_version",
        "catcher_name",
        "experiment",
        "tls",
        "culture_id",
        "tif_path",
        "position_number",
        "cv_model_used_version",
        "mode_of_death_prediction",
        "mode_of_death_elongated_prob",
        "mode_of_death_model_version",
        "media",
        "channel_location_x_um",
        "channel_location_y_um",
    ]
    return pd.DataFrame(columns=cols)


def calculate_median_lifespans(
    df, metric="bud_cnt", groupby=("experiment", "strain", "channel"), min_n=50
):
    """
    Take a dataframe containing lifespan predictions and calculate the median lifespan.

    args:

    -df <DataFrame> -- Table of results to summarize
    -metric <str> -- Column name to use for lifespan
    -groupby <tuple> -- Tuple containing column headers on how to group the dataframe.
    -min_n <int> -- Mininum number of predictions required to calculate a median.
    """

    rls = []
    groupby = list(groupby)
    assert metric in df.columns, f"{metric} is not a column in `df`!"
    for groupby_vals, sdf in df.groupby(groupby, sort=False):
        if sdf.shape[0] < min_n:
            print(f"Not sufficient data for {groupby_vals}")
            continue
        kmf = lifelines.KaplanMeierFitter()
        kmf.fit(sdf[metric], sdf.event_type.str.contains("x"))
        median = kmf.median_ if hasattr(kmf, "median_") else kmf._median
        low95, high95 = median_survival_times(kmf.confidence_interval_).values[0]
        if len(groupby) == 1:
            groupby_vals = [groupby_vals]
        rls.append(
            dict(
                **dict(zip(groupby, groupby_vals)),
                **{"median": median, "lower_ci": low95, "upper_ci": high95},
            )
        )
    rls = pd.DataFrame(rls)[list(groupby) + ["median", "lower_ci", "upper_ci"]]
    return rls


def add_medians(fits, ax):
    for i, fit in enumerate(fits):
        high95, low95 = median_survival_times(fit.confidence_interval_).values[0]
        label = fit._label
        ax.text(3, i * 0.04 + 0.02, f"{label:>8} - {low95:.0f} / {high95:.0f}")


def _plot_truncated_hazard(fitter_instance, min_at_risk, ax, **kwargs):
    """Compute smoothed hazard from full data, then truncate for display.

    Unlike ``_truncate_naf`` (which truncates internal state before
    computation), this computes the kernel-smoothed hazard on the complete
    dataset first, avoiding edge effects at the cutoff boundary.
    """
    bandwidth = kwargs.pop("bandwidth")
    hazard = fitter_instance.smoothed_hazard_(bandwidth)
    ci = fitter_instance.smoothed_hazard_confidence_intervals_(
        bandwidth, hazard.values[:, 0]
    )
    at_risk = fitter_instance.event_table.at_risk
    if np.any(at_risk < min_at_risk):
        cutoff = at_risk.index[int(np.argmax(at_risk < min_at_risk))]
        hazard = hazard.loc[:cutoff]
        ci = ci.loc[:cutoff]
    ax.plot(hazard.index, hazard.values, label=fitter_instance._label, **kwargs)
    ax.fill_between(
        ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.3,
    )
    return ax


def _truncate_naf(fitter_instance, min_at_risk):
    """Truncate a fitted NelsonAalenFitter's results at the first timepoint
    where the at-risk count drops below ``min_at_risk``.

    Modifies the fitter instance in place so that subsequent plot calls
    only render the region with sufficient data.
    """
    at_risk = fitter_instance.event_table.at_risk
    if not np.any(at_risk < min_at_risk):
        return
    cutoff = at_risk.index[int(np.argmax(at_risk < min_at_risk))]
    mask = fitter_instance.timeline <= cutoff
    fitter_instance.timeline = fitter_instance.timeline[mask]
    fitter_instance.event_table = fitter_instance.event_table.loc[:cutoff]
    fitter_instance.cumulative_hazard_ = (
        fitter_instance.cumulative_hazard_.loc[:cutoff]
    )
    fitter_instance.confidence_interval_cumulative_hazard_ = (
        fitter_instance.confidence_interval_cumulative_hazard_.loc[:cutoff]
    )
    fitter_instance._cumulative_sq = (
        fitter_instance._cumulative_sq.loc[:cutoff]
    )


def plot_lifespans(
    results_df,
    ax=None,
    title="",
    label_prefix="",
    metric="bud_cnt",
    cmap="tab20",
    groupby=None,
    fitter=None,
    plot_method=None,
    event_col="is_death",
    min_at_risk=10,
    **kwargs,
):
    """
    Plots lifespans using the provided data and options.

    Parameters:
    - results_df (pandas.DataFrame): The DataFrame containing the lifespan data.
    - ax (matplotlib.axes.Axes, optional): The axes to plot on. If not provided, a new figure and axes will be created.
    - title (str, optional): The title of the plot.
    - label_prefix (str, optional): The prefix to be added to the labels of the lifespans.
    - metric (str, optional): The metric to be used for the x-axis of the plot -- bud_cnt or TLS
    - cmap (str, optional): The colormap to be used for the plot.
    - groupby (str, optional): The column name to group the data by.
    - fitter (lifelines.Fitter, optional): The lifelines fitter-like class for fitting the model.
    - plot_method (str, optional): The method to be used for plotting the lifespans.
        Usually this is 'plot' for KaplanMeierFitter and 'plot_cumulative_hazard' for NelsonAalenFitter.
    - event_col (str, optional): Column name containing boolean event-observed values.
        Defaults to 'is_death'. If set to 'is_death' and the column is not present in
        results_df, it will be created using ``event_type.str.contains('x')``.
    - min_at_risk (int, optional): For NelsonAalenFitter, truncate the plotted
        hazard at the timepoint where the at-risk count drops below this value.
        Prevents noisy tail estimates from dominating the plot. Defaults to 10.
        Set to 0 or None to disable truncation.
    - **kwargs: Additional keyword arguments to be passed to the lifelines fitter's plot methods.

    Returns:
    - fits (list): A list of fitted lifelines fitter instances.

    Note:
    - If `ax` is not provided, a new figure and axes will be created.
    - If `fitter` is not provided, the default fitter used is `lifelines.KaplanMeierFitter`.
    - If `fitter` is set to `lifelines.NelsonAalenFitter` and `plot_method` is not provided, the default plot method used is 'plot_cumulative_hazard'.
    - If `groupby` is not provided, the lifespans will be plotted for the entire dataset.
    - If `groupby` is provided, the lifespans will be plotted for each group separately.
    - The `metric` parameter determines the x-axis of the plot. If set to 'bud_cnt', the x-axis will range from 0 to 50. If set to 'tls', the x-axis will range from 0 to 96.
    - The `cmap` parameter determines the colormap used for the plot.
    - The `title` parameter sets the title of the plot.
    - The `label_prefix` parameter adds a prefix to the labels of the lifespans.

    Example usage:
    ```python
    import lifelines

    # Create a KaplanMeierFitter instance
    fitter = lifelines.KaplanMeierFitter()

    # Plot lifespans using the fitter
    plot_lifespans(results_df, fitter=fitter, title='Lifespans', label_prefix='Group ', metric='bud_cnt')

    # Create a KaplanMeierFitter instance
    fitter = lifelines.NelsonAalenFitter()

    # Plot lifespans using the fitter
    plot_lifespans(results_df, fitter=fitter, title='Lifespans', label_prefix='Group ', metric='bud_cnt')
    ```
    """
    import matplotlib.pyplot as plt

    if event_col == "is_death" and event_col not in results_df.columns:
        results_df = results_df.copy()
        results_df["is_death"] = results_df.event_type.str.contains("x")

    if results_df[event_col].dtype != bool:
        raise TypeError(
            f"Column '{event_col}' must be boolean, got {results_df[event_col].dtype}"
        )
    if groupby is not None and not isinstance(groupby, list):
        groupby = [groupby]

    if ax is None:
        f, ax = plt.subplots()

    if isinstance(cmap, str):
        colors = plt.get_cmap(cmap).colors
    elif isinstance(cmap, (np.ndarray, list)):
        colors = cmap
    ax.set_prop_cycle("color", colors)
    if fitter is None:
        fitter = lifelines.KaplanMeierFitter
        plot_method = "plot"
    elif fitter == lifelines.NelsonAalenFitter and plot_method is None:
        plot_method = "plot_cumulative_hazard"
    elif plot_method is None:
        plot_method = "plot"
    truncate = (
        min_at_risk
        and fitter == lifelines.NelsonAalenFitter
    )
    use_manual_hazard = truncate and plot_method == "plot_hazard"
    fits = []
    if groupby is None:
        fitter_instance = fitter()
        fitter_instance.fit(
            durations=results_df[metric],
            event_observed=results_df[event_col],
            label=label_prefix,
        )
        if use_manual_hazard:
            ax = _plot_truncated_hazard(
                fitter_instance, min_at_risk, ax=ax, **kwargs
            )
        else:
            if truncate:
                _truncate_naf(fitter_instance, min_at_risk)
            ax = getattr(fitter_instance, plot_method)(ax=ax, **kwargs)
        fits.append(fitter_instance)
    else:
        cn = 0
        linestyle_specified = kwargs.get("linestyle", None) is not None
        for c, channel_data in results_df.groupby(groupby, sort=False, observed=True):
            c = [str(x) for x in c]
            label = ", ".join(c)
            if not linestyle_specified:
                linestyle = "-"
                kwargs.update(linestyle=linestyle)
            fitter_instance = fitter()
            fitter_instance.fit(
                durations=channel_data[metric],
                event_observed=channel_data[event_col],
                label=f"{label_prefix}{label}",
            )
            if use_manual_hazard:
                ax = _plot_truncated_hazard(
                    fitter_instance, min_at_risk, ax=ax, **kwargs
                )
            else:
                if truncate:
                    _truncate_naf(fitter_instance, min_at_risk)
                ax = getattr(fitter_instance, plot_method)(ax=ax, **kwargs)
            fits.append(fitter_instance)
            cn += 1
    ax.set_xlabel(metric)
    if fitter == lifelines.KaplanMeierFitter:
        ax.set_ylabel("KM Estimate")
    elif (
        fitter == lifelines.NelsonAalenFitter
        and plot_method == "plot_cumulative_hazard"
    ):
        ax.set_ylabel("Cumulative Hazard (Nelson-Aalen Estimate)")
    elif (
        fitter == lifelines.NelsonAalenFitter
        and plot_method == "plot_hazard"
    ):
        ax.set_ylabel("Hazard Estimate")
    if plot_method == "plot_hazard":
        ax.set_ylim((0, 0.3))
    else:
        ax.set_ylim((0, 1))
    if metric == "bud_cnt":
        ax.set_xlim((0, 60))
    elif metric == "tls":
        ax.set_xlim((0, 96))
    if title:
        ax.set_title(title, fontsize=10)
    return fits


def parse_kwargs_for_excludes(kwarg_dict):
    to_exclude = {}
    keys = list(kwarg_dict.keys())
    for k in keys:
        if k.startswith("not__"):
            v = kwarg_dict.pop(k)  ## mutates kwargs dictionary in place
            to_exclude[k[5:]] = v
    return kwarg_dict, to_exclude


def get_catcher_position_um(catcher_name, pixel_size, img_shape_px):
    """Calculates the location of a catcher in um relative to the location
    of the marker used to identify the channel.

    Args:
        catcher_name (str): Format is 'Pos0_x200_y1000'.
        pixel_size (float): pixel size in um.
        img_shape_px (tuple of int): shape of the image buffer in (row, col) order.
    """

    img_height_um, img_width_um = [int(x) * pixel_size for x in img_shape_px]

    m = re.match(r"Pos(\d+)_?x(\d+)_?y(\d+)", catcher_name)
    pos, catcher_x_px, catcher_y_px = [int(g) for g in m.groups()]
    (catcher_x_um, catcher_y_um) = catcher_x_px * pixel_size, catcher_y_px * pixel_size

    field_of_view_offsets = (
        POSITION_OFFSETS_40X  ## 40x are only ones being used right now
    )
    relative_channel_position = pos % len(field_of_view_offsets)
    img_origin_x_um = (
        field_of_view_offsets[relative_channel_position][0] - img_width_um / 2
    )
    img_origin_y_um = (
        field_of_view_offsets[relative_channel_position][1] + img_height_um / 2
    )

    catcher_location_x_um = img_origin_x_um + catcher_x_um
    catcher_location_y_um = img_origin_y_um - catcher_y_um

    return (catcher_location_x_um, catcher_location_y_um)


def get_strain_results_from_experiment(
    experiment_name,
    strain,
    score_threshold=0.5,
    additional_filters=None,
    seperate_channels=True,
):
    if additional_filters is None:
        additional_filters = {}
    additional_filters.update(
        catcher__experiment__name=experiment_name,
        catcher__channel__strain__name=strain,
        score__gt=score_threshold,
    )
    df = get_results_as_df(**additional_filters)
    return df


def get_condition_results_from_experiment(
    experiment_name, condition, channels, score_threshold=0.5, additional_filters=None
):
    if additional_filters is None:
        additional_filters = {}
    additional_filters.update(
        catcher__experiment__name=experiment_name,
        catcher__channel__channel_number__in=channels,
        score__gt=score_threshold,
    )
    df = get_results_as_df(**additional_filters)
    return df


def filter_by_best(df, metric="score", groupby=None):
    if groupby is None:
        groupby = ["catcher_id", "cv_model_used_id"]

    # Shuffle the rows so that the z-positions are not in order
    df = df.sample(frac=1, random_state=12345).reset_index(drop=True)

    # idxmax takes the first max value if there are ties.
    df = df.loc[df.reset_index().groupby(groupby, sort=False)[metric].idxmax()]

    df = df.reset_index(drop=True)

    assert not df.duplicated(subset=groupby).any()

    return df


def add_genotype(df):
    """
    Adds genotype as a column to the results table.
    """
    if df.empty:
        df["strain"] = None
        df["genotype"] = None
        return df
    strain_df = (
        pd.DataFrame(
            list(
                ylm.db.models.Strain.objects.filter(name__in=df.strain).values(
                    "name", "genotype_string"
                )
            )
        )
        .rename(columns={"name": "strain", "genotype_string": "genotype"})
        .set_index("strain")
    )
    return df.merge(strain_df, how="left", left_on="strain", right_index=True)


def reverse_map(dict_to_reverse):
    dict_to_return = {}
    for k, v in dict_to_reverse.items():
        if v not in dict_to_return:
            dict_to_return[v] = []
        dict_to_return[v].append(k)
    return dict_to_return


def plot_experiment_km_summary(
    experiment_name,
    verbose=True,
    metric="bud_cnt",
    wt_conditions=(),
    wt_channels_to_filter=None,
    score_threshold=0.5,
    add_at_risk=True,
    **kwargs,
):
    import matplotlib.pyplot as plt

    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    condition_map = {
        c.channel_number: (
            c.strain.name,
            (c.mediaport_set.get(port_letter="a").media_connected.name),
        )
        for c in exp.devicelayout.channellayout_set.all()
    }
    condition_map = reverse_map(condition_map)
    ncols = min(4, len(condition_map))
    nrows = len(condition_map) // ncols
    if len(condition_map) % ncols != 0:
        nrows += 1
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(5 * ncols, 5 * nrows))
    if wt_conditions:
        wt_df = get_condition_results_from_experiment(
            experiment_name,
            wt_conditions,
            condition_map[wt_conditions],
            score_threshold=score_threshold,
        )
        wt_df = filter_by_best(wt_df, metric="score", groupby="catcher_id")
        if wt_channels_to_filter is not None:
            wt_df = wt_df[wt_df.channel != wt_channels_to_filter]
    if verbose:
        print("Generating Plot...")
    for i, (condition, channels) in enumerate(condition_map.items()):
        if verbose:
            print(f"  {condition} ({i + 1} of {len(condition_map)})")
        r, c = i // ncols, i % ncols
        if verbose:
            print("    Will get data...", end="")
        t0 = time.perf_counter()
        df = get_condition_results_from_experiment(
            experiment_name, condition, channels, score_threshold=score_threshold
        )
        df = filter_by_best(df, metric="score", groupby="catcher_id")
        if df.shape[0] < 10:
            continue
        if verbose:
            print(f"Done! {time.perf_counter() - t0:.2f} seconds")
        if verbose:
            print("    Generating plot...", end="")
        if nrows == 1 and ncols == 1:
            a = ax
        elif nrows == 1 or ncols == 1:
            a = ax[i]
        else:
            a = ax[r, c]
        fits = plot_lifespans(
            df,
            a,
            title=f"{condition[0]}-<{condition[1]}>",
            metric=metric,
            groupby="channel",
            **kwargs,
        )
        ## plot _wt
        if wt_conditions:
            fits += plot_lifespans(
                wt_df,
                a,
                title=None,
                metric=metric,
                label="WT",
                color="k",
                alpha=0.3,
                linestyle=":",
                **kwargs,
            )
        if verbose:
            print("Done!")
        if add_at_risk:
            add_at_risk_counts(*fits, ax=a)
            a.set_xlabel("")
        if add_medians:
            add_medians(fits, a)
    plt.show()


def plot_experiment_overlay(experiment_name, verbose=True, metric="bud_cnt"):
    import matplotlib.pyplot as plt

    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    condition_map = {
        c.channel_number: (
            c.strain.name,
            (c.mediaport_set.get(port_letter="a").media_connected.name),
        )
        for c in exp.devicelayout.channellayout_set.all()
    }
    condition_map = reverse_map(condition_map)
    ncols = 1
    nrows = 1
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols, figsize=(10 * ncols, 10 * nrows))
    if verbose:
        print("Generating Plot...")
    for i, (condition, channels) in enumerate(condition_map.items()):
        if verbose:
            print(f"  {condition} ({i + 1} of {len(condition_map)})")
        r, c = i // ncols, i % ncols
        if verbose:
            print("    Will get data...", end="")
        t0 = time.perf_counter()
        df = get_condition_results_from_experiment(experiment_name, condition, channels)
        df = filter_by_best(df, metric="score", groupby="catcher_id")
        if verbose:
            print(f"Done! {time.perf_counter() - t0:.2f} seconds")
        if verbose:
            print("    Generating plot...", end="")
        if nrows == 1 and ncols == 1:
            a = ax
        elif nrows == 1 or ncols == 1:
            a = ax[i]
        else:
            a = ax[r, c]
        plot_lifespans(df, a, label=f"{condition[0]}-<{condition[1]}>", metric=metric)
        if verbose:
            print("Done!")
    plt.show()


def get_experiment_table(experiment_name, additional_filters=None):
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    condition_map = {
        c.channel_number: (
            c.strain.name,
            (c.mediaport_set.get(port_letter="a").media_connected.name),
        )
        for c in exp.devicelayout.channellayout_set.all()
    }
    condition_map = reverse_map(condition_map)
    data = []
    for i, (condition, channels) in enumerate(condition_map.items()):
        df = get_condition_results_from_experiment(
            experiment_name, condition, channels, additional_filters=additional_filters
        )
        data.append(df)
    return pd.concat(data)


def get_catcher_ids_and_corrected_coords(
    experiment_name, position_number, t=20, **kwargs
):
    """Get a dataframe with the catcher ids, names, and xy coordinates for a given
    position in a given experiment.

    Optionally, you can provide the timepoint (`t`) and the coordinates will be
    corrected for any YX drifts that were calculated between this timepoint and
    the reference timepoint.

    Additional filters to query ProcessedCatcher table can be provides as kwargs.

    This is likely to fail on older (pre mid-2020) experiments because of
    deprecated catcher naming conventions and database schema changes. Sorry.
    """
    kwargs, to_exclude = parse_kwargs_for_excludes(kwargs)
    q = ylm.db.models.ProcessedCatcher.objects.filter(
        experiment__name=experiment_name, position_number=position_number, **kwargs
    )
    for k, v in to_exclude.items():
        q = q.exclude(**{k: v})
    df = pd.DataFrame(q.values("id", "name"))
    if df.empty:
        return pd.DataFrame(columns=["id", "name", "x", "y"], dtype="object")
    df["x"] = df.name.str.extract("Pos[0-9]+_?x([0-9]+)_?y[0-9]+").astype(float)
    df["y"] = df.name.str.extract("Pos[0-9]+_?x[0-9]+_?y([0-9]+)").astype(float)
    try:
        yx_drifts = np.asarray(
            json.loads(
                ylm.db.models.CatcherProcessingData.objects.get(
                    version__experiment__name=experiment_name, position=position_number
                ).data
            )["drifts_yx"]
        )[t]

        df["y"] += yx_drifts[0]
        df["x"] += yx_drifts[1]
    except Exception:
        msg = "Unable to correct catcher coordinates for drifts!\nException:\n"
        msg += traceback.format_exc()
        msg += "\n Becareful using these uncorrected coordinates!"
        warnings.warn(msg)
    return df
