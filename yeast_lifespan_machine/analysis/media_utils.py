import json
import sys
import warnings
import traceback

from django.db.models import F
import pandas as pd

import yeast_lifespan_machine as ylm
from . import plotting_tools

def get_channel_information(experiment_name=None):
    '''Get channel information including media ports and culture media for an experiment.

    Args:
        experiment_name: Name of the experiment

    Returns:
        DataFrame with channel info including media_port_media and culture_media columns
    '''
    channel_query = ylm.db.models.ChannelLayout.objects.filter(
        device_layout__experiment__name=experiment_name)
    if channel_query.count() == 0:
        raise ValueError(f'No channel information for experiment: {experiment_name}')
    channel_query = channel_query.annotate(
        media_port_letter=F('mediaport__port_letter'),
        media_port_media=F('mediaport__media__recipe__name'),
        media_port_alias=F('mediaport__media__alias'),
        culture_media=F('culture__media__recipe__name')
    )
    channel_df = pd.DataFrame(
        list(
            channel_query.values()
        )
    )
    channel_df = channel_df.assign(
    	media_port_media = channel_df.media_port_media.replace(
    		{'Undefined Recipe': None})
    	)
    channel_df = channel_df.assign(
    	media_port_media=channel_df['media_port_media'].fillna(
    		channel_df['media_port_alias']))
    return channel_df

def get_media_from_channel(channel):
    '''Get a media string from a channel database object.

    Includes culture media if it differs from the channel media,
    displayed as: "culture_media >@0min> channel_media"
    '''
    channel_query = ylm.db.models.ChannelLayout.objects.filter(id=channel.id)
    channel_query = channel_query.annotate(
        media_port_letter=F('mediaport__port_letter'),
        media_port_media=F('mediaport__media__recipe__name'),
        media_port_alias=F('mediaport__media__alias'),
        culture_media=F('culture__media__recipe__name')
    )
    channel_df = pd.DataFrame(
        list(
            channel_query.values()
        )
    )
    channel_df = channel_df.assign(
        media_port_media = channel_df.media_port_media.replace(
            {'Undefined Recipe': None})
        )
    channel_df = channel_df.assign(
        media_port_media=channel_df['media_port_media'].fillna(
            channel_df['media_port_alias']))
    intervention_df = get_intervention_schedule(
        channel.device_layout.experiment.name)
    n_channels = channel.device_layout.experiment.microfluidic_chip.n_channels
    state_df = prepare_valve_state_df(intervention_df, nchannels=n_channels)
    media_from_state = prepare_media_from_state_lookup_table(channel_df)
    state_df = value_lookup(state_df, media_from_state)

    # Extract culture media information
    culture_media_df = channel_df[['channel_number', 'culture_media']].drop_duplicates('channel_number').set_index('channel_number')

    return generate_state_strings(state_df, culture_media_df=culture_media_df).loc[channel.channel_number].media


def get_intervention_schedule(experiment_name):
    intervention_query = ylm.db.models.Intervention.objects.filter(
        experiment__name=experiment_name,
        update_type__name='change_valve'
    )
    intervention_df = pd.DataFrame(
        list(
            intervention_query.values()
        )
    )
    if intervention_df.empty:
        return pd.DataFrame([], columns=['id', 'experiment_id', 'update_type_id', 'minutes', 'data'])
    intervention_df['data'] = intervention_df['data'].apply(lambda x: json.loads(x))
    def parse_data_column(data):
        return [data[0], data[1].lower().replace('-', '_')]
        return pd.Series({
            'channel_layout_id': data['channel_layout_id'],
            'media_port_id': data['media_port_id'],
        })
    intervention_df['data'] = intervention_df['data'].apply(parse_data_column)
    intervention_df['data'] = intervention_df['data'].apply(json.dumps)
    return intervention_df

def prepare_valve_state_df(intervention_df, nchannels=12):
    if intervention_df.empty:
        state_df = pd.DataFrame(
            [dict(
                **{f'{i}':'a' for i in range(1, nchannels+1)},
                minutes=0)]
        ).set_index(
            'minutes'
        )
    else:
        length_of_code = len(json.loads(intervention_df.iloc[0]['data'])[1].replace('run_', ''))
        channels_per_char = nchannels // length_of_code
        assert (nchannels%length_of_code) == 0, 'Code length does not make sense for number of channels'
        state_df = pd.DataFrame(
            intervention_df.data.apply(json.loads).tolist(),
            columns=['minutes', 'state']
        )
        state_df = state_df.assign(
            **{
                f'{i}': (lambda df: df.state.str.replace('run_', ''))
                for i in range(1, nchannels+1)
            }
        ).drop(
            'state',
            axis=1
        ).set_index(
            'minutes'
        )
    return state_df

def prepare_media_from_state_lookup_table(channel_df):
    media_from_state = channel_df[
        ['channel_number', 'media_port_letter', 'media_port_media']
    ].pivot(
        index='channel_number',
        columns='media_port_letter',
        values='media_port_media'
    )
    return media_from_state

def value_lookup(df, lookup_df):
    lookup_df = pd.DataFrame(lookup_df) ## Don't alter real df
    ## Cleanup array (not mem efficient at all...)
    vals = list(set(df.to_numpy().flatten().tolist()))
    for v in vals:
        if v not in lookup_df.columns:
            lookup_df = lookup_df.assign(**{v: ''})
    lookup_df = lookup_df.T
    for c in df.columns:
        if int(c) not in lookup_df.columns:
            lookup_df[int(c)] = ''
    lookup_df = lookup_df.T
    df = df.apply(
        lambda i: [
            lookup_df.loc[int(i.name), val] for val in i
        ],
        axis=0
    )
    return df

def generate_state_strings(state_df, culture_media_df=None):
    '''Generate media state strings for each channel showing media switches over time.

    Args:
        state_df: DataFrame with channel states over time
        culture_media_df: Optional DataFrame with culture media info by channel.
            If provided and culture media differs from first channel media,
            prepends culture media (e.g., "YNB >@0min> YNB+PHE")

    Returns:
        DataFrame with channel_number index and media column containing state strings
    '''
    channel_df = []
    for c, s in state_df.items():
        channel_number = int(c)
        state_string = ''
        current_state = None
        index = getattr(s, 'index', getattr(s, '_index', None))
        if index is None:
            raise AttributeError('Series has no attribute `index` or `_index`!')

        # Build the channel media state string
        for state, t in zip(s, index):
            if state_string == '':
                state_string += state
                current_state = state
            elif current_state != state:
                state_string += f' >@{t}min> {state}'
                current_state = state
            else:
                continue

        # Check if culture media is different from first channel media state
        if culture_media_df is not None and channel_number in culture_media_df.index:
            culture_media = culture_media_df.loc[channel_number, 'culture_media']
            first_channel_media = state_string.split(' ')[0] if state_string else ''

            # Only prepend if culture media exists and differs from first channel media
            if pd.notna(culture_media) and culture_media != '' and culture_media != first_channel_media:
                state_string = f'{culture_media} >@0min> {state_string}'

        channel_df.append({
            'channel_number': int(c),
            'media': state_string.strip()
            })

    channel_df = pd.DataFrame(channel_df).set_index('channel_number').sort_index()
    return channel_df

def parse_media_for_experiment(experiment_name, verbose=False):
    '''Parse and generate media state strings for all channels in an experiment.

    Generates media strings showing switches over time. If culture media differs
    from channel media, displays as "culture_media >@0min> channel_media".

    Args:
        experiment_name: Name of the experiment
        verbose: If True, displays intermediate DataFrames

    Returns:
        DataFrame with channel_number index and media column containing state strings
    '''
    try:
        channel_df = get_channel_information(experiment_name)
        if verbose:
            print('Channel Information:')
            display(channel_df)
        intervention_df = get_intervention_schedule(experiment_name)
        if verbose:
            print('Intervention Schedule:')
            display(intervention_df)
        n_channels = ylm.db.models.ExperimentConfig.objects.get(
            name=experiment_name
        ).microfluidic_chip.n_channels
        state_df = prepare_valve_state_df(intervention_df, nchannels=n_channels).sort_index()
        if verbose:
            print('States:')
            display(state_df)
        media_from_state = prepare_media_from_state_lookup_table(channel_df)
        if verbose:
            print('Media From State:')
            display(media_from_state)
        state_df = value_lookup(state_df, media_from_state)
        if verbose:
            print('State DataFrame:')
            display(state_df)

        # Extract culture media information
        culture_media_df = channel_df[['channel_number', 'culture_media']].drop_duplicates('channel_number').set_index('channel_number')

        return generate_state_strings(state_df.fillna(''), culture_media_df=culture_media_df)
    except Exception as e:
        warnings.warn(f'Unable to parse media for experiment {experiment_name}')
        warnings.warn(traceback.format_exc())
        return pd.DataFrame([], columns=['channel_number', 'media'])
