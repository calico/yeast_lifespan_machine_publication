"""
Module for tracking and reporting the progress of experiments.

Functions:
- get_experiment_progress_table: Retrieve a summary table of experiment progress.

"""
import pandas as pd
from django.db.models import Q
from django.db.models import Exists, OuterRef

import yeast_lifespan_machine as ylm

def get_experiment_progress_table(**kwargs):
    """
    Retrieve a table summarizing the progress of experiments.

    Parameters:
    kwargs: Optional filters to apply when querying experiments.
        Defaults to all experiments. 

    Returns:
    pd.DataFrame: A DataFrame summarizing experiment progress.
        Columns include:
            - id
            - name
            - owner_email
            - acquisition_started
            - acquisition_completed
            - metadata_entered
            - processed
            - interrupted_but_process_anyway
            - force_process
    """
    if not kwargs:
        kwargs = {
            ## Should always have a name -- so will return all experiments
            "name__isnull": False, 
        }

    acquisition_started_sq = ylm.db.models.ExperimentStatusUpdate.objects.filter(
        experiment=OuterRef('pk'),
        message="Experiment Started"
    )
    acquisition_completed_sq = ylm.db.models.ExperimentStatusUpdate.objects.filter(
        experiment=OuterRef('pk'),
        message="Experiment Completed"
    )
    valid_metadata_subquery = ylm.db.models.ChannelLayout.objects.filter(
        # Link the channel to the current experiment in the main query
        device_layout__experiment=OuterRef('pk'),
        
        # Check that a strain has been assigned
        strain__isnull=False,
        
        # Check that there is at least one connected MediaPort with a Media object
        mediaport__media__isnull=False
    )

    eq = ylm.db.models.ExperimentConfig.objects.filter(**kwargs)
    eq = eq.annotate(
        acquisition_started=Exists(acquisition_started_sq),
        acquisition_completed=Exists(acquisition_completed_sq),
        metadata_entered=Exists(valid_metadata_subquery),
    )
    cols = [
            'id',
            'name',
            'owner_email',
            'acquisition_started',
            'acquisition_completed',
            'metadata_entered',
            'processed',
            'interrupted_but_process_anyway',
            'force_process',
        ]
    if eq.count() == 0:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(
        eq.values(*cols)
    )


def test():
    ## Test the experiment progress table function
    # test getting a single experiment
    import time
    t0 = time.time()
    df = get_experiment_progress_table(name="20250731_Regulation6")
    t1 = time.time()
    print(f"Time to get experiment progress table for single experiment: {t1 - t0:.3f} seconds")
    assert isinstance(df, pd.DataFrame)
    # Print the columns to verify they are correct
    assert len(df) == 1
    assert 'owner_email' in df.columns
    assert 'acquisition_started' in df.columns
    assert 'acquisition_completed' in df.columns
    assert 'metadata_entered' in df.columns
    assert 'processed' in df.columns
    assert 'interrupted_but_process_anyway' in df.columns
    assert 'force_process' in df.columns
    # Verify new columns default to False
    assert df['interrupted_but_process_anyway'].iloc[0] == False
    assert df['force_process'].iloc[0] == False
    print(df[['name', 'processed', 'interrupted_but_process_anyway', 'force_process']].to_string())
    t0 = time.time()
    df = get_experiment_progress_table()
    t1 = time.time()
    print(f"Time to get experiment progress table for all experiments: {t1 - t0:.3f} seconds")
    assert isinstance(df, pd.DataFrame)
    assert df.shape[0] > 0
    t0 = time.time()
    df = get_experiment_progress_table(name__startswith="2025")
    t1 = time.time()
    print(f"Time to get experiment progress table for experiments starting with '2025': {t1 - t0:.3f} seconds")
    assert isinstance(df, pd.DataFrame)



if __name__ == '__main__':
    ylm.db.connect()
    test()
