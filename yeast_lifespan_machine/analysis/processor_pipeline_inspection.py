import json

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import yeast_lifespan_machine as ylm

'''
Some useful functions for looking at the results of the processing pipeline. 
'''

def flag_registration_issues(
    df,
    drift_threshold_pix=10,
    num_drift_spikes_tollerated=5,
    t_cutoff=300,
):
    '''
    Add a column `flagged_registration` to the dataframe return by `get_experiment_processing_data` that
    will identify imaging positions that did not appear to register_xy drifts correctly. 
    
    These can usually be identified by sudden large changes in pixel shifts required. 
    '''
    assert 'xy_drifts' in df.columns
    df['flagged_registration'] = df['xy_drifts'].apply(
        lambda a: (
            a.max(axis=-1)[:t_cutoff] > drift_threshold_pix
        ).astype(bool).sum() > num_drift_spikes_tollerated
    )
    return df

def get_experiment_processing_data(experiment_name, version_id=None):
    """
    Get the data that generated and registered with the database during processing of this experiment. 
    """
    filters = dict(version__experiment__name=experiment_name)
    if version_id is None:
        versions = ylm.db.models.CatcherProcessingVersion.objects.filter(
            experiment__name=experiment_name
        )
        if versions.count() > 1:
            msg = f'''
            There are multiple versions of processed images for this experiment!
            What version do you mean? Available {versions}
            '''
            raise ValueError(msg)
    else:
        filters.update(version__id=version_id)
    
    processing_data = pd.DataFrame(
        ylm.db.models.CatcherProcessingData.objects.filter(
            **filters
        ).values()
    )
    if processing_data.empty:
        raise ValueError('No data that matches these filters!')
    processing_data.data = processing_data.data.apply(json.loads)
    processing_data['xy_drifts'] = processing_data.data.apply(lambda x: np.asarray(x.get('drifts_yx')))
    return processing_data

def plot_experiment_xy_drifts(processing_data_df, axes=None):
    """ Plot the xy drifts calculated while processing an experiment. 
    
    Use:
        ```
        df = flag_registration_issues(get_experiment_processing_data(experiment_name))
        plot_experiment_xy_drifts(df)
        ```
    """
    assert 'xy_drifts' in processing_data_df.columns
    assert 'flagged_registration' in processing_data_df.columns
    if axes is not None:
        assert len(axes.ravel()) == 2
    else:
        fig, axes = plt.subplots(ncols=2, figsize=(10, 10), dpi=300, facecolor='w')

    for r, row in processing_data_df.iterrows():
        plot_y = row.position * 100
        y_drift = row.xy_drifts[:, 0]
        x_drift = row.xy_drifts[:, 1]
        axes[0].plot(
            y_drift+plot_y,
            c='r' if row.flagged_registration else 'k'
        )
        axes[1].plot(
            x_drift+plot_y,
            c='r' if row.flagged_registration else 'k'
        )

    axes[0].set_title('Y - drift')
    axes[1].set_title('X - drift')
    axes[0].set_ylabel('Channel / Position')
    axes[0].set_xlabel('Frame')
    axes[1].set_xlabel('Frame')

    num_positions = processing_data_df.position.max()
    num_channels = (num_positions//9) + 1
    axes[0].set_yticks(
        np.linspace(0, (num_positions+1)*100, 25), np.linspace(1, num_channels+1, num_channels+1).astype(int))
    axes[1].set_yticks([])
    axes[0].set_ylim(0, (num_positions+1)*100)
    axes[1].set_ylim(0, (num_positions+1)*100)
    return axes