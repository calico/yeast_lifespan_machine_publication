import os
import glob

from django.db.models import F
import pandas as pd

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.analysis import plotting_tools
from yeast_lifespan_machine.analysis import media_utils
from yeast_lifespan_machine.utils import config
config_defaults = config.CONFIG

def classify_death_mode(mode2_prob):
    if 0 <= mode2_prob <= .2:
        return 'r'
    elif mode2_prob >= .8:
        return 'e'
    else:
        return 'u'

def query_to_df(query):
    return pd.DataFrame(list(query.values()))


def load_predictions_from_file(experiment_name=None, results_path=None, predictions_dir='predictions'):
    if results_path is None:
        results_path_glob = os.path.join(
            config_defaults.get('PROCESSOR_PIPELINE_RESULTS_DIR'),
            experiment_name,
            predictions_dir,
            'prediction',
            'death_mode',
            'death_mode_prediction*.csv'
        )
        results_paths = glob.glob(results_path_glob)
        results_paths = [p for p in results_paths if not p.endswith('full.csv')]
        mode_of_death_predictions = pd.concat([pd.read_csv(p) for p in results_paths])
    else:
        mode_of_death_predictions = pd.read_csv(results_path)
    mode_of_death_predictions = mode_of_death_predictions.rename(
        columns={'start': 'frame_start',
         'end': 'frame_stop',
        },
    )
    return mode_of_death_predictions


def get_lifespan_predictions(experiment_name, filtered=False, exclude_on=None, filter_on=None):
    if exclude_on is None:
        exclude_on = {}
    if filter_on is None:
        filter_on = {}

    query = ylm.db.models.LifespanPrediction.objects.filter(
        catcher__experiment__name=experiment_name, **filter_on,
    ).exclude(**exclude_on)
    query = query.annotate(
        sample_id=F('catcher__processed_jpg'),
        strain=F('catcher__channel__strain__name'),
        channel=F('catcher__channel__channel_number'),
        mode_of_death_id=F('modeofdeathprediction__id'),
        mode_of_death_cv_model_id=F('modeofdeathprediction__cv_model_used__id'),
    )
    registered_results = query_to_df(query)
    registered_results['sample_id'] = registered_results.sample_id.str.replace(
        config_defaults.get('PROCESSOR_PIPELINE_RESULTS_DIR'), ''
    )
    media_table = media_utils.parse_media_for_experiment(experiment_name)
    registered_results = registered_results.merge(
        right=media_table,
        left_on='channel',
        right_index=True,
        how='left'
    )
    if filtered:
        registered_results = plotting_tools.filter_by_best(registered_results)
    return registered_results

def merge_predictions_and_death_modes(registered_results, mode_of_death_predictions):
    df = pd.merge(
        registered_results,
        mode_of_death_predictions[
            ['sample_id', 'c', 'z', 'mode1_prob', 'mode2_prob',
             'predicted_mode', 'frame_start', 'frame_stop']
        ],
        on=['sample_id', 'c', 'z', 'frame_start', 'frame_stop'],
        how='left'
    )

    df = df[~(df.event_type=='w')]
    df['class'] = df['mode2_prob'].apply(classify_death_mode)
    return df

def prep_count_table(df, order, groupby):
    try:
        count_table = pd.DataFrame(
            [{
                **dict(sdf['mode_of_death_prediction'].value_counts()),
                **{'condition':s}
            } for s, sdf in df.groupby(groupby)]).set_index('condition')
    except:
        for s, sdf in df.groupby(groupby):
            print(s)
        raise
    try:
        count_table = count_table[order]
    except KeyError:
        raise ValueError("Have mode-of-death predictions been registered?")
    return count_table

def prep_freq_table(count_table, order, groupby=None):
    freq_table = pd.DataFrame(
        [dict(row/row.sum(), condition=r)
         for r, row in count_table.iterrows()]
    ).set_index('condition')
    freq_table = freq_table[order]
    return freq_table

def prepare_tables(df, sort_by_frequency=False, **kwargs):
    '''
    Prepare a results dataframe (returned by plotting_tool.get_results_df) for
    mode of death frequency plotting.

     -groupyby <iterable>: an iterable of fields to group the data by. These can
                be any of the fields returned by plotting_tools.get_results_as_df. Common ones:
                    *strain, media, channel
    '''
    if 'order' not in kwargs:
        kwargs.update(order=['r', 'u', 'e'])
    count_table = prep_count_table(df, **kwargs)
    freq_table = prep_freq_table(count_table, **kwargs)
    freq_table_sum = freq_table.cumsum(axis=1)

    if sort_by_frequency:
        idx = freq_table.sort_values('e').index.values
        count_table = count_table.loc[idx]
        freq_table = freq_table.loc[idx]
        freq_table_sum = freq_table_sum.loc[idx]

    count_table = count_table.T.fillna(0)
    freq_table = freq_table.T.fillna(0)
    freq_table_sum = freq_table_sum.T.fillna(0)
    return (count_table, freq_table, freq_table_sum)

def plot(tables, ax=None, **kwargs):
    '''
    Take table prepared by mode_of_death.prepare_tables and plot them.
    '''
    import matplotlib.pyplot as plt
    count_table, freq_table, freq_table_sum = tables
    colors = {
        'r':'#05004e',
        'e':'#364e68',
        'u':'#ebf0f6',
    }
    mode_of_death_labels = {
        'r':'Round',
        'e':'Elongated',
        'u':'Unknown',
    }
    if ax is None:
        fig, ax = plt.subplots(figsize=(16, count_table.columns.size//2))
        axis_created = True
    else:
        axis_created = False
#     ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax2 = ax.twiny() ## twin the axis for scale at the top
    ax2.set_xlim(-1, 0)
    labels = count_table.columns.values
    labels = [f'{i}' for i in labels]
    for i, mode in enumerate(count_table.index.values):
        widths = freq_table.loc[mode].values
        counts = count_table.loc[mode].values
        starts = freq_table_sum.loc[mode].values - widths
        ax.barh(
            labels, widths, left=starts, height=.7,
            label=mode_of_death_labels[mode], color=colors[mode]
        )
        xcenters = starts + widths / 2
        text_color = 'white'
        for y, (x, c) in enumerate(zip(xcenters, counts)):
            ax.text(
                x, y, str(int(c)), ha='center', va='center',
                color=colors['u'], size=14, weight='bold')
    ax2.set_xlabel('Frequency of observed deaths', size=20, weight='bold')
    plt.setp(ax.get_xticklabels(), fontsize=20, weight='bold')
    plt.setp(ax.get_yticklabels(), fontsize=20, weight='bold')
    plt.setp(ax2.get_xticklabels(), fontsize=20, weight='bold')
    fig = plt.gcf()
    fig.canvas.draw() ## needed to force matplotlib to draw the ticks
    new_labels = [t.get_text().replace(chr(8722), '') for t in ax2.get_xticklabels()]
    ax2.set_xticklabels(new_labels) ## matplotlib uses 'unicode-minus' as their minus sign in the labels
    if axis_created:
        box = ax.get_position()
        ax.legend(
            ncol=len(count_table.index.values),
            bbox_to_anchor=(0.9,-0.05),
            fontsize=24,
            fancybox=True, shadow=True)
    return fig, ax

def view_mode_death_results(experiment_name, groupby=('strain',), ax=None, sort_by_frequency=False, **kwargs):
    '''
    Method for plotting experiment summary of mode of death predictions.

    args:
        -experiment_name <str>: must match the experiment name in the database
        -groupyby <iterable>: an iterable of fields to group the data by. These can
            be any of the fields returned by plotting_tools.get_results_as_df. Common ones:
                *strain, media, channel
        -sort_by_frequency <bool>: sort the tables/plot by frequency of elongated deaths.

    '''
    import matplotlib.pyplot as plt
    from django.db.models import Q
    df = plotting_tools.get_results_as_df(catcher__experiment__name=experiment_name, **kwargs)
    df = plotting_tools.get_results_as_df(
        # Filter on scores greater than .5 (high quality) or -1 (no event)
        Q(score__gte=.50)|Q(score__lt=0),
        # Excluded channel and/or specific catchers that have been marked
        # as "failed":
        catcher__failed=False,
        catcher__channel__failed=False,
        # Get all predictions from catcher from experiment with name:
        catcher__experiment__name=experiment_name
    )
    df = plotting_tools.filter_by_best(df)
    df = df[~(df.event_type=='w')]
    groupby = list(groupby)
    order = ['r', 'u', 'e']
    tables = prepare_tables(df, order=order, groupby=groupby, sort_by_frequency=sort_by_frequency)
    fig, ax = plot(tables)
    plt.title(experiment_name, fontsize=22, weight='bold')
