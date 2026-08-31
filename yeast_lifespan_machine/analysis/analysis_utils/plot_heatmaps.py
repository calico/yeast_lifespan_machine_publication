from IPython.core.display_functions import display
import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.analysis import plotting_tools

from IPython.display import HTML
from django.db.models import Q
import warnings
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl



def load_processed_lifespans(experiment_name):
    exp = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    expected_images = exp.get_img_to_bool()
    expected_images = expected_images[:, :, :, :]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lifespans = plotting_tools.filter_by_best(
            plotting_tools.get_results_as_df(
                Q(score__gte=.50)|Q(score__lt=0),
                catcher__experiment__name=experiment_name
            )
        )
    lifespans['age_at_frame'] = lifespans['age_at_frame'].apply(json.loads)

    processed_lifespans = []
    cols = [
        'id', 'catcher_id', 'tls', 'bud_cnt', 'frame_start', 
        'frame_stop', 'event_type', 'mode_of_death_prediction',
        'strain', 'position_number', 'channel', 'age_at_frame'
    ]
    for r, row in lifespans[cols].iterrows():
        fluo = expected_images[row.position_number][0, 1:, :].max(axis=0)
        fluo = np.where(fluo)[0]
        vals = dict(row)
        age_at_frame = vals.pop('age_at_frame')
        for frame in range(row.frame_start, row.frame_stop):
            if frame in fluo:
                age = age_at_frame[frame-row.frame_start]
                vals.update(
                    frame=frame,
                    age=age_at_frame[frame-row.frame_start]
                )
                processed_lifespans.append(dict(vals))
    processed_lifespans = pd.DataFrame(processed_lifespans)
    return processed_lifespans

def add_on_color_bar(cax, val_lim=None, c_lim=None, cmap="viridis"):
    data = np.tile(np.linspace(*val_lim, 1000), [1, 1]).transpose()
    cax.pcolormesh(data, cmap=cmap, vmin=c_lim[0], vmax=c_lim[1])
    cax.axis("off")
    ax2 = cax.twinx()
    ax2.set_label('colorbar_ax_labels')
    ax2.set_ylim()
    ax2.set_ylim(*val_lim)
    ax2.yaxis.tick_left()
    return ax2

def df_to_array(df, metric, value, **kwargs):
    allowed_metrics = [
        'bud_cnt', 'tls', 'rls', 'fraction_rls', 
        'fraction_tls', 'age_divisions', 'age_minutes'
    ]
    assert value in df.columns, f"Value {value} not in DataFrame columns"
    assert metric in df.columns, f"Metric {metric} not in DataFrame columns"
    if metric == 'bud_cnt' or metric == 'rls' or metric == 'age_divisions':
        column_col = 'age_divisions'
        lifespan_col = 'rls'
        step=.1
    elif 'fraction' in metric:
        column_col = metric
        lifespan_col = 'lifespan_col'
        step=.01
        df = df.copy()
        df[lifespan_col] = 1
    else:
        column_col = 'age_minutes'
        if 'tls_minutes' in df.columns:
            lifespan_col = 'tls_minutes'
        else:
            lifespan_col = None
        step=15
    return obs_records_to_heatmap(
        df,
        value,
        column_col=column_col,
        lifespan_col=lifespan_col,
        step=step,
        **kwargs
    )

def df_to_array_mirrored(df, metric, value, **kwargs):
    return df_to_array(df, metric, value, **kwargs).iloc[:, ::-1]

def df_to_array_before_death(df, metric, value, **kwargs):
    assert metric in ['bud_cnt', 'tls', 'rls'], f"Metric {metric} not supported!"
    assert value in df.columns, f"Value {value} not in DataFrame columns"
    assert metric in df.columns, f"Metric {metric} not in DataFrame columns"
    print(kwargs)
    if metric == 'bud_cnt' or metric == 'rls':
        column_col = 'age_divisions'
        lifespan_col = metric
        step=.1
    else:
        column_col = 'age_minutes'
        if 'tls_minutes' in df.columns:
            lifespan_col = 'tls_minutes'
        else:
            lifespan_col = None
        step=15
        metric = 'tls_minutes'
        df = df.copy()
        df['tls_minutes'] = df['tls'] * 60
    df = obs_records_to_heatmap(
        df,
        value,
        column_col=column_col,
        lifespan_col=lifespan_col,
        step=step,
        event_col=metric,
        **kwargs
    )
    return df

def df_to_array_sep(df, metric, value, **kwargs):
    assert metric in ['bud_cnt', 'tls', 'rls'], f"Metric {metric} not supported!"
    assert value in df.columns, f"Value {value} not in DataFrame columns"
    assert metric in df.columns, f"Metric {metric} not in DataFrame columns"
    if metric == 'bud_cnt' or metric == 'rls':
        assert 'sep_divisions' in df.columns, '`sep_divisions` not in df columns'
        event_col = 'sep_divisions'
        column_col = 'age_divisions'
        lifespan_col = metric
    else:
        assert 'sep_minutes' in df.columns, '`sep_minutes` not in df columns'
        event_col = 'sep_minutes'
        column_col = 'age_minutes'
        if 'tls_minutes' in df.columns:
            lifespan_col = 'tls_minutes'
        else:
            lifespan_col = None
        
    return obs_records_to_heatmap(
        df, 
        value, 
        column_col=column_col,
        lifespan_col=lifespan_col,
        event_col=event_col,
        **kwargs,
    )

def plot_lifespan_heatmap(
        df, cmap='viridis', resort=True, value='age', ax=None, sorted_by=None, metric='rls', 
        data_fill_method='ffill', ffill_to_lifespan=False, fill_missing_data=None, event_col=None,
        bfill_to_age_0=False, colorbar=True,
        *args, **kwargs):
    """
    Plot a heatmap of lifespans.
    Parameters:
    - df: DataFrame containing lifespan data.
        Format:
            A "long" format DataFrame where each row is a single timepoint/frame.
        Expected columns:
            - id: Unique identifier for each lifespan.
            - age_minutes: Age at each frame in minutes.
            - age_divisions: Age at each frame in divisions.
            - tls_minutes: Total lifespan in minutes.
            - rls: Replicative lifespan in divisions.
    - cmap: Colormap to use for the heatmap.
    - resort: If True, sort the DataFrame by sorted_by before plotting.
    - value: Column in df to use for the heatmap values.
    - ax: Matplotlib axis to plot on. If None, a new figure and axis
        will be created.
    - sorted_by: List of columns to sort the DataFrame by or was sorted by
        before plotting
    - metric: Metric to use for the x-axis. One of 'rls', 'tls'.
    - data_fill_method: Method to fill missing data in the heatmap. Options are 'ffill', 'bfill', or None.
    - ffill_to_lifespan: If True, forward fill values to the right up
        to the lifespan. Must use data_fill_method='ffill'.
    - fill_missing_data: If a number, fill missing data within a lifespan
        with this value. If a colormap, use this colormap to fill missing
        data within a lifespan.
    - event_col: Optional column that contains and event time to align rows to.
    - *args, **kwargs: Additional arguments to pass to ax.pcolorfast.
    Returns:
    - ax: Matplotlib axis with the heatmap.
        ax will have an attribute `formatting_data` containing the columns and 
        rows of the heatmap data as numpy arrays. These are useful for adding 
        additional formatting later on. (eg. tick labels, annotations, etc.):
            ax.axvline(
                ax.formatting_data['columns'].tolist().index(0)
            )
            ax.axhline(
                ax.formatting_data['rows'].tolist().index(some_specific_id)
            )
    """
    if sorted_by is None:
        sorted_by = [metric]
    if resort:
        df = df.sort_values(sorted_by, ascending=False).copy()
    else:
        df = df.copy()
    

    data = df_to_array(
        df, 
        metric, 
        value=value,
        data_fill_method=data_fill_method,
        ffill_to_lifespan=ffill_to_lifespan,
        fill_missing_data=fill_missing_data if isinstance(fill_missing_data, (int, float, complex)) else None,
        bfill_to_age_0=bfill_to_age_0,
        event_col=event_col
    ).loc[df.drop_duplicates(subset='id', keep='first')['id']] 
    if not isinstance(fill_missing_data, (int, float, complex)):
        within_lifespans = df_to_array(
            df.assign(**{value:1}), metric, value, data_fill_method=None,
            ffill_to_lifespan=False, fill_missing_data=1, event_col=event_col
        ).loc[df.drop_duplicates(subset='id', keep='first')['id']]
    if ax is None:
        fig, ax = plt.subplots(dpi=300, figsize=(5, 5))
    
    if not isinstance(fill_missing_data, (int, float, complex)) and fill_missing_data is not None:
        ax.pcolorfast(within_lifespans, cmap=fill_missing_data, vmin=0, vmax=2)

    ax.pcolorfast(data.values.astype(float), *args, cmap=cmap, **kwargs)
    ax = _format_heatmap(df, ax, data, sorted_by, metric, cmap, kwargs, colorbar=colorbar)
    return ax

def _format_heatmap(df, ax, data, sorted_by, metric, cmap, kwargs, colorbar=True):
    ax.formatting_data = {
        "columns": data.columns.values,
        "rows": data.index.values,
    }
    labels = data.columns
    span = labels.max() - labels.min()
    if span > 5e3:
        r = -3
    elif span > 5e2:
        r = -2
    elif span > 5e1:
        r = -1
    elif span > .1:
        r = 1
    else:
        r = 0
    labels = np.linspace(labels.min(), labels.max(), 10).round(r)
    if r <= 0:
        labels = labels.astype(int)
    if 0 not in labels:
        labels = np.insert(labels, 0, 0)
    labels = [l for l in labels if (l >= data.columns.min()) and (l <= data.columns.max())]
    label_positions = [np.argmax(data.columns.values >= l) for l in labels]
    ax.set_xticks(label_positions, labels)
    ## Add some annotations
    if sorted_by != [metric] and len(sorted_by) > 1:
        counts = pd.DataFrame(df.drop_duplicates(subset='id', keep='last').groupby(sorted_by[:-1]).count().max(axis=1)).reset_index().rename(columns={0:'n'})
        if len(counts) > 10:
            ax.set_yticks([data.shape[0]])
            ax.set_yticklabels([data.shape[0]])
            warnings.warn(f"Too many annotations to plot ({len(counts)}). Skipping.")
        else:
            counts['tick_coords'] = counts['n'].sum() - counts['n'].cumsum()
            counts['tick_labels'] = counts.tick_coords.astype(int).astype(str)
            counts.loc[-1, :] = {c: 0 for c in counts.columns}
            counts.loc[-1, 'tick_coords'] = float(counts['n'].sum())
            counts = counts.sort_index()
            counts['label_y_pos'] = counts.tick_coords.rolling(2).mean()
            counts.drop(-1, axis=0, inplace=True)
            counts['text_labels'] = [
                "-".join([
                    str(row[c])
                    for c in sorted_by[:-1]
                ])
                for r, row in counts.iterrows()
            ]
            total = int(counts['n'].sum())
            counts = counts[counts['n'] > 25]
            ax2 = ax.twinx()
            ax.set_yticks([total] + list(counts['tick_coords'].values))
            ax.set_yticklabels([total] + counts['tick_labels'].values.tolist())
            ax2.set_ylim(ax.get_ylim())
            ax2.set_yticks(list(counts['label_y_pos'].values))
            ax2.set_yticklabels(counts['text_labels'].values.tolist(), fontsize=mpl.rcParams['axes.labelsize'])

    if colorbar:
        fig = plt.gcf()
        left, bottom, width, height = ax.get_position().bounds
        colorbar_ax = fig.add_axes(
            (
                left + width + width * 0.11,
                bottom + height * 0.75,
                width * 0.05,
                height * 0.2,
            ),
            label='colorbar_ax'
        )
        colorbar_plotted_ax = add_on_color_bar(
            cax=colorbar_ax,
            val_lim=(kwargs.get('vmin', np.nanmin(data)), kwargs.get('vmax', np.nanmax(data))),
            c_lim=(kwargs.get('vmin', np.nanmin(data)), kwargs.get('vmax', np.nanmax(data))),
            cmap=cmap,
        )
    ax.set_xlabel(f'Age ({ "Division" if metric in ["bud_cnt", "rls"] else "Minutes"})')
    return ax

def plot_lifespan_heatmap_aligned_to_event(
        df, cmap='viridis', resort=True, value='age', event_col='event', ax=None, sorted_by=None, metric='rls', 
        data_fill_method='ffill', ffill_to_lifespan=False, fill_missing_data=None, bfill_to_age_0=False,
        *args, **kwargs):
    """ This is the same as plot_lifespan_heatmap but with the x-axis labeled relative to an event_col. 
    See that function for details.
    """
    ax = plot_lifespan_heatmap(
        df, cmap=cmap, resort=resort, value=value, ax=ax, sorted_by=sorted_by, metric=metric,
        data_fill_method=data_fill_method, ffill_to_lifespan=ffill_to_lifespan, fill_missing_data=fill_missing_data,
        bfill_to_age_0=bfill_to_age_0,
        event_col=event_col, *args, **kwargs
    )
    ax.set_xlabel(f'Age ({ "Division" if metric in ["bud_cnt", "rls"] else "Minutes"}) relative to {event_col.replace("_", " ").title()}')
    return ax


def plot_lifespan_heatmap_before_death(
        df, cmap='viridis', resort=True, value='age', event_col=None, ax=None, sorted_by=None, metric='rls', 
        data_fill_method='ffill', ffill_to_lifespan=False, fill_missing_data=None, bfill_to_age_0=False,
        *args, **kwargs):
    """ This is the same as plot_lifespan_heatmap but with the x-axis labeled relative to death (i.e. the end of the lifespan).
    And event_col is set to the lifespan metric by default.
    See that function for details.
    """
    if event_col is None:
        if metric in ['bud_cnt', 'rls']:
            event_col = 'rls'
        elif metric == 'tls':
            event_col = 'tls_minutes'
    assert event_col in df.columns, f"{event_col} not in df columns"
    ax = plot_lifespan_heatmap(
        df, cmap=cmap, resort=resort, value=value, ax=ax, sorted_by=sorted_by, metric=metric,
        data_fill_method=data_fill_method, ffill_to_lifespan=ffill_to_lifespan, fill_missing_data=fill_missing_data,
        bfill_to_age_0=bfill_to_age_0,
        event_col=event_col, *args, **kwargs
    )
    ax.set_xlabel(f'Age ({ "Division" if metric in ["bud_cnt", "rls"] else "Minutes"}) relative to death')


def plot_lifespan_heatmap_overlay(
        df, cmap='viridis', resort=True, values=('age', 'age'), ax=None, sorted_by=None, metric='rls', 
        data_fill_method='ffill', ffill_to_lifespan=False, bfill_to_age_0=False, fill_missing_data=None, event_col=None,
        *args, **kwargs
    ):
    """ Similar to plot_lifespan_heatmap but overlays two different values on the same heatmap.
    Parameters (same as plot_lifespan_heatmap except):
    - values: Tuple of two columns in df to use for the heatmap values. 
        The first value will be plotted in green, the second in magenta.
        It's assumed that the values are already scaled from 0 to 1. 
    
    Returns:
    - ax: Matplotlib axis with the heatmap.
        ax will have an attribute `formatting_data` containing the columns and 
        rows of the heatmap data as numpy arrays. These are useful for adding 
        additional formatting later on. (eg. tick labels, annotations, etc.):
            ax.axvline(
                ax.formatting_data['columns'].tolist().index(0)
            )
            ax.axhline(
                ax.formatting_data['rows'].tolist().index(some_specific_id)
            )
    """
    if sorted_by is None:
        sorted_by = [metric]
    if resort:
        df = df.sort_values(sorted_by, ascending=False).copy()
    else:
        df = df.copy()      
        
    cs = []
    green_data  = df_to_array(
        df, 
        metric, 
        value=values[0],
        data_fill_method=data_fill_method,
        ffill_to_lifespan=ffill_to_lifespan,
        bfill_to_age_0=bfill_to_age_0,
        fill_missing_data=fill_missing_data if isinstance(fill_missing_data, (int, float, complex)) else None,
        event_col=event_col
    ).loc[df.drop_duplicates(subset='id', keep='first')['id']]
    red_data = df_to_array(
        df, 
        metric, 
        value=values[1],
        data_fill_method=data_fill_method,
        ffill_to_lifespan=ffill_to_lifespan,
        bfill_to_age_0=bfill_to_age_0,
        fill_missing_data=fill_missing_data if isinstance(fill_missing_data, (int, float, complex)) else None,
        event_col=event_col
    ).loc[df.drop_duplicates(subset='id', keep='first')['id']]
    alpha_data = red_data.copy()
    alpha_data[:] = 1
    alpha_data[pd.isnull(red_data) | pd.isnull(green_data)] = 0
    if not isinstance(fill_missing_data, (int, float, complex)):
        within_lifespans = df_to_array(
            df.assign(**{'value':1}), metric, 'value', data_fill_method=None,
            ffill_to_lifespan=False, fill_missing_data=1, event_col=event_col
        ).loc[df.drop_duplicates(subset='id', keep='first')['id']]
    cs = np.concatenate(
        (
            red_data.values.astype(float)[:, :, None],   # R
            green_data.values.astype(float)[:, :, None], # G
            red_data.values.astype(float)[:, :, None],   # B
            alpha_data.values.astype(float)[:, :, None] # A
        ), 
        axis=-1
    )
    if ax is None:
        fig, ax = plt.subplots(dpi=300, figsize=(5, 5))
    ## plot the lifespans in gray first
    if not isinstance(fill_missing_data, (int, float, complex)) and fill_missing_data is not None:
        ax.pcolorfast(within_lifespans, cmap=fill_missing_data, vmin=0, vmax=2)
    ax.imshow(cs, aspect='auto', )
    ax.invert_yaxis()
    _format_heatmap(df, ax, red_data, sorted_by, metric, cmap, kwargs, colorbar=False)

    
def filter_low_fluo_strains(df, val, min_pctile=5, max_pctile=95, range_limit=80):
    '''
    takes a df of strains and fluorescence data and 
    returns a filtered df where low fluorescence strains
    have been excluded
    
    df <pandas.DataFrame> -- dataframe to filter
    val <str> -- value that you want to filter on; df column name (i.e. 'seg_mean_gfp')
    min_pctile <int> -- minimum percentile of value; used to set vmin
    max_pctile <int> -- maximum percentile of value; used to set vmax
    range_limit <int> -- vmin to vmax range
    '''
    exclude_these_strains = []
    
    df = df[df.event_type == 'x']
    
    for strain, sdf in df.groupby('strain'):
        vmin=np.nanpercentile(sdf[val].values, min_pctile)
        vmax=np.nanpercentile(sdf[val].values, max_pctile)
        range_vmin_vmax = abs(vmax-vmin)
        if range_vmin_vmax < range_limit:
            exclude_these_strains.append(strain)
            
    filtered_df = df[~df.strain.isin(exclude_these_strains)]
    
    return filtered_df


def limit_age_in_minutes(df, percent):
    '''
    takes a df of lifespan data and returns a df
    with truncated lifespan data
    
    percent <int> -- specify what percent of lifespan is desired
    '''
    
    catchers = []
    limits_age_mins = []
    
    for c, cdf in df.groupby('catcher_id'):
        assert cdf.catcher_id.unique().shape == (1,)
        catcher_id = cdf.catcher_id.unique()[0]
        limit_age_in_min = np.nanpercentile(cdf.age_minutes, percent)
        
        catchers.append(catcher_id)
        limits_age_mins.append(limit_age_in_min)
        
    catcher_limit_age_in_min_df = pd.DataFrame(
        {
            'catcher_id': catchers,
            f'limit_age_mins': limits_age_mins
        }
    )
    
    df2 = pd.DataFrame.merge(df, catcher_limit_age_in_min_df, how='left', on='catcher_id')
    
    r_idxs_to_drop = []

    for r, row in df2.iterrows():
        frame_age = row.age_minutes
        limit_age = row.limit_age_mins
        if frame_age > limit_age:
            r_idxs_to_drop.append(r)
    
    age_limited_dataset = df2[~df2.index.isin(r_idxs_to_drop)]

    return age_limited_dataset

def obs_records_to_heatmap(
        df, value_col, index_col='id', column_col='frame', step=None, lifespan_col=None, event_col=None,
        data_fill_method='ffill', ffill_to_lifespan=True, bfill_to_age_0=False, fill_missing_data=None
    ):
    """
    Takes a dataframe with columns index_col, column_col, and value_col,
    and returns a pivoted dataframe suitable for heatmap plotting.
    
    Parameters:
    - df: DataFrame containing the data to pivot.
    - value_col: The column containing the values to fill the heatmap.
    - index_col: The column to use as the index in the pivoted DataFrame.
    - column_col: The column to use as the columns in the pivoted DataFrame.
    - step: The step size for rounding the column_col values. If None, it will
      determine the step size based on the data type of value_col. 0.1 for floats, 1 for integers.
      Usually we would round age_at_frame_minutes to the nearest 15 minutes, but this can be adjusted.
    - lifespan_col: Optional column to use for determining the maximum age in the heatmap. 
      Values are forward filled to the right up to the lifespan. If None, then the values
      will be filled up to the last measurement in column_col.
    - event_col: Optional column that contains and event time to align rows to.
    - data_fill_method: Method to fill missing data in the heatmap. Options are 'ffill', 'bfill', or None.
    - ffill_to_lifespan: If True, forward fill values to the right up to the lifespan. Must provide lifespan_col and use data_fill_method='ffill'.
    - fill_missing_data: Fill missing data within a lifespan with this value. Can be any contant value (e.g. 0, 'No Data', np.nan, np.inf, etc.)
    Returns:
    - A pivoted DataFrame with index_col as the index, column_col as the columns,
      and the values from value_col filled in.
    """
    ## Create a copy of the dataframe
    df = df.copy()
    ## Check the required columns exist
    assert index_col in df.columns, f"Index column {index_col} not found in DataFrame."
    assert column_col in df.columns, f"Column column {column_col} not found in DataFrame."
    assert value_col in df.columns, f"Value column {value_col} not found in DataFrame."
    if lifespan_col is not None:
        assert lifespan_col in df.columns, f"Lifespan column {lifespan_col} not found in DataFrame."
    assert data_fill_method in ['ffill', 'bfill', None], f"data_fill_method must be one of 'ffill', 'bfill', or None. Got {data_fill_method}."
    assert ffill_to_lifespan in [True, False], f"ffill_to_lifespan must be True or False. Got {ffill_to_lifespan}."
    if ffill_to_lifespan:
        assert lifespan_col is not None, "lifespan_col must be provided if lifespan_rfill is True."
        assert data_fill_method == 'ffill', "data_fill_method must be 'ffill' if lifespan_rfill is True."
    if bfill_to_age_0:
        assert data_fill_method in ['ffill', 'bfill'], "data_fill_method must be 'ffill' or 'bfill' if bfill_to_age_0 is True."
    if event_col is None:
        event_col = 'event_col'
        df[event_col] = 0  # Add a dummy event_col if not provided

    # Throw out rows where the value_col is NaN
    df = df[~pd.isnull(df[value_col])]

    ##
    ## Mark where lifespans start/end
    ## 
    ## Mark the beginning of the lifspan with a value of -inf if we don't have a measurement.
    df2 = df.sort_values(column_col).drop_duplicates(subset=[index_col], keep='first')
    ## Filter to rows where the column_col is not 0
    df2 = df2[df2[column_col] != 0]
    df = pd.concat((
        df, 
        pd.DataFrame(
            {
                index_col: df2[index_col], 
                column_col: 0, 
                value_col: np.inf*-1,
                event_col: df2[event_col],
                lifespan_col: df2[lifespan_col] if lifespan_col is not None else 0
            })
    ))
    ## Mark the end of the lifespan if we dont have a measurement.
    if lifespan_col is not None:
        df2 = df.sort_values(column_col).drop_duplicates(subset=[index_col], keep='last')
        ## Filter to rows where the column_col is not the lifespan_col
        df2 = df2[df2[column_col] != df2[lifespan_col]]
        df = pd.concat((
            df, 
            pd.DataFrame(
                {
                    index_col: df2[index_col], 
                    column_col: df2[lifespan_col], 
                    value_col: np.inf,
                    event_col: df2[event_col],
                    lifespan_col: df2[lifespan_col]
                })
        ))
    
    ##
    ## Shift the column_col and lifespan_col values by the event_col if provided
    ## 
    df[column_col]  = df[column_col] - df[event_col]
    if lifespan_col is not None:
        df[lifespan_col] = df[lifespan_col] - df[event_col]

    ##
    ## Round the data
    ## 
    if step is None:
        if pd.api.types.is_integer_dtype(df[column_col]):
            step = 1
        else:
            step = 0.1
    if pd.api.types.is_float_dtype(df[column_col]):
        df[column_col] = ((df[column_col] / step).round() * step)

    elif pd.api.types.is_integer_dtype(df[column_col]):
        df[column_col] = (df[column_col] / step).round().astype(int) * step
    ## Round to an appropriate number of decimal places for the step size
    if pd.api.types.is_float_dtype(df[column_col]):
        if step < 1:
            r = abs(int(np.floor(np.log10(step))))
        else:
            r = 0
        df[column_col] = df[column_col].round(r)
    ##
    ## What do we do with duplicates after rounding??
    ## 

    ##
    ## Create the pivot table
    ## 
    df_pivoted = pd.pivot_table(df, index=index_col, columns=column_col, values=value_col)

    ##
    ## Add any missing columns
    ## 
    if lifespan_col is None:
        age_cols = np.arange(min(0, df_pivoted.columns.min()), df_pivoted.columns.max() + step, step)
    else:
        lifespans = df[[index_col, lifespan_col]].sort_values(lifespan_col).drop_duplicates(index_col, keep='last')
        ## Round the lifespan_col to the nearest step
        if pd.api.types.is_float_dtype(lifespans[lifespan_col]):
            lifespans[lifespan_col] = (lifespans[lifespan_col] / step).round() * step
        elif pd.api.types.is_integer_dtype(lifespans[lifespan_col]):
            lifespans[lifespan_col] = (lifespans[lifespan_col] / step).round().astype(int) * step
        age_cols = np.arange(min(0, df_pivoted.columns.min()), lifespans[lifespan_col].max() + step, step)
    if pd.api.types.is_float_dtype(df[column_col]):
        if step < 1:
            r = abs(int(np.floor(np.log10(step))))
        else:
            r = 0
        age_cols = age_cols.round(r)
    for col in age_cols:
        if col not in df_pivoted.columns:
            df_pivoted[col] = np.nan
            df_pivoted = df_pivoted.copy()
    ## Sort the new columns
    df_pivoted = df_pivoted.reindex(sorted(df_pivoted.columns), axis=1)
    df_start = df_pivoted == -np.inf
    df_end = df_pivoted == np.inf
    df_span = ~df_pivoted.ffill(axis=1, limit_area='inside').isna()
    df_pivoted = df_pivoted.replace(np.inf, np.nan).replace(-np.inf, np.nan)
    if data_fill_method == 'ffill':
        df_pivoted = df_pivoted.ffill(axis=1, limit_area='inside')
    elif data_fill_method == 'bfill':
        df_pivoted = df_pivoted.bfill(axis=1, limit_area='inside')

    ##
    ## Fill to lifespan if desired
    ##    
    if ffill_to_lifespan:
        df_pivoted[df_end] = np.inf
        df_pivoted = df_pivoted.ffill(axis=1, limit_area='inside')
        nan_mask = df_pivoted.isna()
        df_pivoted[df_end] = np.nan
        df_pivoted = df_pivoted.ffill(axis=1, limit=1)
        df_pivoted[nan_mask] = np.nan
    if bfill_to_age_0:
        df_pivoted[df_start] = -np.inf
        df_pivoted = df_pivoted.bfill(axis=1, limit_area='inside')
        nan_mask = df_pivoted.isna()
        df_pivoted[df_end] = np.nan
        df_pivoted = df_pivoted.bfill(axis=1, limit=1)
        df_pivoted[nan_mask] = np.nan
    ##
    ## Fill missing data within a lifespan with a specified value
    ## 
    if fill_missing_data is not None:
        df_pivoted[(df_pivoted.isna() & df_span)] = fill_missing_data

    return df_pivoted