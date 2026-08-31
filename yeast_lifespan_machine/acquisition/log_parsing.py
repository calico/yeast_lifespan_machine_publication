import glob
from io import StringIO
import pandas as pd


def load_resource_logs(log_prefix):
    """ Load logs related to system resources. 

    The results dataframe will be the last recorded value for each resource
    (rounded to the second).

    log_prefix <str> : the path to the log files (e.g. /data/yeast_lifespan_machine/raw/misc/YYYYMMDD_TestExperiment_logs*)

    This can be easily plotted like:
    ```
        log.interpolate(method='linear').plot(
            sharey=False, 
            subplots=True, 
            figsize=(15, 15), 
            marker='o', 
            linestyle='-',
        )
    ```
    """
    threads = load_active_threads_logs(log_prefix)
    saves = load_pending_save_logs(log_prefix)
    transfers = load_pending_transfer_logs(log_prefix)
    memory = load_memory_log(log_prefix)
    for log in [threads, saves, transfers, memory]:
        log['rounded_timestamp'] = log.index.round('S')
        log.drop_duplicates(
            ## If there are multiple entries for a second, 
            ## keep only the last one...
            subset=['rounded_timestamp'], keep='last',  inplace=True
        )
        log.set_index('rounded_timestamp', inplace=True)
        log.sort_index(inplace=True)
    log = pd.concat(
        (
            threads[['threads']],
            memory[['free_system_memory']],
            saves[['saves']],
            transfers[['transfers']],
        ),
        axis=1
    )
    return log.sort_index()

def load_memory_log(log_prefix):
    log = _load_logs(log_prefix, 'System Memory')
    log['free_system_memory'] = log['log_message'].str.extract(
        'Memory: ([0-9]+\.[0-9]+)GB of'
    ).astype(float)
    return log

def load_pending_save_logs(log_prefix):
    log = _load_logs(log_prefix, 'file saves in progress')
    log['saves'] = log['log_message'].str.extract(
        '([0-9]+) file'
    ).astype(int)
    return log

def load_pending_transfer_logs(log_prefix):
    log = _load_logs(log_prefix, 'file transfers in progress')
    log['transfers'] = log['log_message'].str.extract(
        '([0-9]+) file'
    ).astype(int)
    return log

def load_active_threads_logs(log_prefix):
    log = _load_logs(log_prefix, 'active threads')
    log['threads'] = log['log_message'].str.extract(
        '([0-9]+) active'
    ).astype(int)
    return log



def _get_log_paths(path_prefix):
    if not path_prefix.endswith('*'):
        path_prefix += '*'
    return glob.glob(path_prefix)

def _load_log(log_path, str_filter):
    s = StringIO()
    with open(log_path) as f:
        for line in f:
            if str_filter in line:
                s.write(line)
    s.seek(0)
    return pd.read_csv(s, header=None, names=['raw']) 

def _load_logs(log_prefix, str_filter):
    log = pd.concat(
        (
            _load_log(p, str_filter)
            for p in _get_log_paths(log_prefix)
        )
    )
    log = log.raw.str.extract(
        '(\S+\s\S+)\s(\S+)\s(.*$)',
        expand=True
    ).rename(
        columns={
            0:'timestamp',
            1: 'logging_level',
            2: 'log_message'
        }
    )
    log['timestamp'] = pd.to_datetime(log.timestamp)
    log = log.set_index('timestamp')
    log = log.sort_index()
    return log
