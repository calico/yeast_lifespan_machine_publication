import datetime
import glob
import os
import re

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.analysis.processor_pipeline import data_access


def get_latest_timepoint_file_age(eperiment_name):
    """ Return the age (in minutes) of the latest timepoint image on the network storage system. 
    
    This can be older than the most recent file if the experiment was restarted at an earlier timepoint. 
    """
    ylm.db.models.db.close_old_connections()
    img_loader = data_access.ImagePaths(eperiment_name)
    experiment_dir = os.path.join(img_loader.root_dir, img_loader.experiment_name)
    list_of_files = glob.glob(f'{experiment_dir}/*/*/*.tif') # * means all if need specific format then *.csv
    list_of_files = [f for f in list_of_files if 'barrier' not in f]
    if not list_of_files:
        raise FileNotFoundError('No files from this experiment exist where we expect them to...')
    lastest_t_file = max(list_of_files, key=lambda p: int(re.search('_t([0-9]+)_', p).group(1)))
    lastest_t_file_age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromtimestamp(os.path.getmtime(lastest_t_file), tz=datetime.timezone.utc)
    latest_t_file_age_minutes = lastest_t_file_age.days * 24 * 60 + lastest_t_file_age.seconds//60
    return latest_t_file_age_minutes

def get_latest_position_file_age(experiment_name, position_idx=None):
    """ Return the age (in minutes) of the most recently modified file for a given position.
    
    If position_idx is not provided, then it will use the first position that was imaged at
    any point during the acquisition.
    """
    ylm.db.models.db.close_old_connections()
    img_loader = data_access.ImagePaths(experiment_name)
    if position_idx is None:
        # default to the most 
        position_idx = img_loader.img_to_bool.max(axis=1).max(axis=1).argmax(axis=0).min()
    list_of_files = img_loader.get_paths(position_idx, slice(None,None), 0, 0) # default to z0c0
    list_of_files = [f for f in list_of_files if os.path.exists(f)]
    if not list_of_files:
        raise FileNotFoundError('No files from this experiment exist where we expect them to...')
    lastest_p_file = max(list_of_files, key=os.path.getmtime)
    lastest_p_file_age = datetime.datetime.now(datetime.timezone.utc) - datetime.datetime.fromtimestamp(os.path.getmtime(lastest_p_file), tz=datetime.timezone.utc)
    latest_p_file_age_minutes = lastest_p_file_age.days * 24 * 60 + lastest_p_file_age.seconds//60
    return latest_p_file_age_minutes